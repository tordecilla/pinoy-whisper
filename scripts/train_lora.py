"""Local CUDA LoRA training on frozen PLD draws. One optimizer boundary per checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import math
import random
import time
import shutil
import json
import importlib.metadata as md
from pathlib import Path
from pilot_data import BASE, BASE_SHA, ROOT, SEED, TAR, manifest, load, save, sha, update_bounds, restore_log
from benchmark_turbo import decode, Monitor
import torch
import torch.nn.functional as F
import numpy as np
from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file


def features(samples, filters, window):
    x=torch.from_numpy(samples).to("cuda")
    power=torch.stft(x,400,160,window=window,return_complex=True)[...,:-1].abs().square()
    m=(filters.T @ power).clamp_min(1e-10).log10()
    return (torch.maximum(m,m.amax(dim=(1,2),keepdim=True)-8)+4)/4


def load_batch(rows,labels):
    samples=np.zeros((len(rows),480000),dtype=np.float32)
    targets=[labels[r["id"]] for r in rows]
    tokens=np.full((len(rows),max(map(len,targets))),-100,dtype=np.int64)
    with TAR.open("rb") as f:
        for i,r in enumerate(rows):
            x=decode(f,r)
            samples[i,:len(x)]=x
            tokens[i,:len(targets[i])]=targets[i]
    return samples,tokens


def batches(rows,labels,micro):
    with ThreadPoolExecutor(2) as pool:
        pending=deque()
        for i in range(0,len(rows),micro):
            pending.append(pool.submit(load_batch,rows[i:i+micro],labels))
            if len(pending)>=5:
                yield pending.popleft().result()
        for f in pending:
            yield f.result()


def base_sentinel(model):
    return [p.detach().flatten()[:256].clone() for n,p in model.named_parameters()
            if "q_proj.base_layer.weight" in n]


def train(arm,until,micro,checkpointing,run_id=None):
    extended=arm.startswith(("full-","repeat-"))
    seed=SEED+int(arm.startswith("repeat-"))
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if not torch.cuda.is_bf16_supported() or 32%micro:
        raise ValueError("Require BF16 and microbatch dividing 32")
    accum=32//micro
    design=load(ROOT/"design.json")
    selection=ROOT/(arm+"-draw.json")
    draw_info=load(ROOT/(arm+"-plan.json")) if extended else design["draws"][arm]
    if sha(selection)!=draw_info["hash"] or sha(ROOT/"tokens.json")!=design["tokens_sha"]:
        raise ValueError("Data selection mismatch")
    if sha(BASE/"model.safetensors")!=BASE_SHA:
        raise ValueError("Base changed")
    pool={r["id"]:r for r in manifest("train")}
    manifest("dev")
    labels=load(ROOT/"tokens.json")
    rows=[pool[k] for k in load(selection)]
    if arm=="smoke":
        rows=rows*16
    passes=3 if arm.startswith("full-") else 1
    bounds=update_bounds(len(rows),passes,micro)
    total=len(bounds)
    end=until or total
    if not 1<=end<=total:
        raise ValueError("Invalid training budget")
    dest=ROOT/(run_id or arm)
    dest.mkdir(exist_ok=True)
    config=dict(arm=arm,design_sha=sha(ROOT/"design.json"),archive_sha256=design["split"]["archive_sha256"],
                catalog_matches=False,seed=seed,micro=micro,accum=accum,updates=total,
                checkpointing=checkpointing,lr=.0001,rank=16,alpha=32,dropout=.05,weight_decay=.01,
                packages={k:md.version(k) for k in ["torch","transformers","peft","torchaudio","numpy","scipy"]})
    if extended:
        config["draw_sha256"]=draw_info["hash"]
    if (dest/"settings.json").exists() and load(dest/"settings.json")!=config:
        raise ValueError("Run settings changed")
    save(dest/"settings.json",config)
    fe=WhisperFeatureExtractor.from_pretrained(str(BASE),local_files_only=True)
    filters=torch.tensor(fe.mel_filters,dtype=torch.float32,device="cuda")
    window=torch.hann_window(400,device="cuda")
    backbone=WhisperForConditionalGeneration.from_pretrained(str(BASE),local_files_only=True,
                     dtype=torch.float32,attn_implementation="sdpa")
    backbone.config.use_cache=False
    if checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    lora=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias="none",target_modules=["q_proj","v_proj"])
    model=get_peft_model(backbone,lora).to("cuda").train()
    params=[p for p in model.parameters() if p.requires_grad]
    assert all(("lora_" in n)==p.requires_grad for n,p in model.named_parameters())
    assert len(params)==160 and all(p.dtype==torch.float32 for p in params)
    model.print_trainable_parameters()
    sentinel=base_sentinel(model)
    opt=torch.optim.AdamW(params,lr=config["lr"],weight_decay=.01,fused=True)
    warm=max(1,math.ceil(total*.05))
    def factor(s):
        return min((s+1)/warm,(total-s)/max(1,total-warm))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,factor)
    cursor=0
    latest=dest/"latest.json"
    if latest.exists():
        cursor=load(latest)["update"]
        prev=dest/f"step-{cursor}"
        if not cursor<end: print("Already completed",cursor);return
        state=torch.load(prev/"state.pt",weights_only=True,map_location="cpu")
        assert state["next_id"]==rows[bounds[cursor][0]]["id"] and state["settings"]==sha(dest/"settings.json")
        adapter=load_file(prev/"adapter_model.safetensors")
        set_peft_model_state_dict(model,adapter)
        assert all(torch.equal(x.cpu(),adapter[k]) for k,x in get_peft_model_state_dict(model).items())
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        print("Resuming at",cursor,flush=True)
    restore_log(dest/"progress.jsonl",cursor)
    mon=Monitor()
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    initial=[p.detach().clone() for p in params]
    streams=batches(rows[bounds[cursor][0]:bounds[end-1][1]],labels,micro)
    hot_steps=0
    def telemetry():
        import ctypes as ct
        temp=ct.c_uint()
        if mon.api.nvmlDeviceGetTemperature(mon.gpu,0,ct.byref(temp)):
            raise RuntimeError("Cannot read GPU temperature")
        # NVML reports software and hardware thermal slowdown using bits 5 and 6.
        flags=ct.c_ulonglong()
        reasons=getattr(mon.api,"nvmlDeviceGetCurrentClocksThrottleReasons",None)
        thermal=None
        if reasons is not None and reasons(mon.gpu,ct.byref(flags))==0:
            thermal=bool(flags.value & 0x60)
        return temp.value,mon.sample()/2**30,thermal
    for step in range(cursor+1,end+1):
        lap=time.monotonic()
        opt.zero_grad(set_to_none=True)
        losses=[]
        waiting=0
        rate=opt.param_groups[0]["lr"]
        first,last=bounds[step-1]
        accum=(last-first)//micro
        for j in range(accum):
            tick=time.monotonic()
            wav,tokens=next(streams)
            waiting+=time.monotonic()-tick
            inputs=features(wav,filters,window)
            if j==0 and step==cursor+1:
                expected=fe(wav[0],sampling_rate=16000,device="cuda",return_tensors="pt").input_features
                torch.testing.assert_close(inputs[0].cpu(),expected[0],rtol=1e-4,atol=1e-4)
            y=torch.from_numpy(tokens).to("cuda")
            with torch.autocast("cuda",dtype=torch.bfloat16):
                output=model(input_features=inputs,labels=y,use_cache=False)
                loss=output.loss
            with torch.no_grad():
                language_loss=F.cross_entropy(output.logits[:,0,:].float(),y[:,0])
                pred=output.logits[:,3:,:].argmax(-1)
                actual=y[:,3:]
                errors=((pred!=actual)&(actual!=-100)).sum()
                losses.append(torch.stack([loss.detach(),language_loss,errors,(actual!=-100).sum()]))
            (loss/accum).backward()
            del output,loss
            if step==cursor+1 and j==0:
                print("First backward, peak GiB",torch.cuda.max_memory_allocated()/2**30,flush=True)
                if any(p.grad is None for p in params):
                    raise ValueError("Disconnected LoRA parameters")
        norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        loss,language,errors,tokens=torch.stack(losses).sum(dim=0).tolist()
        temp,used,thermal=telemetry()
        hot_steps=hot_steps+1 if thermal or temp>=85 else 0
        free=shutil.disk_usage(dest).free/2**30
        if not math.isfinite(loss) or temp>=89 or hot_steps>=8 or free<10:
            raise RuntimeError(f"Training paused at step {step}, loss={loss}, {temp}C, thermal={thermal}, {free:.1f} GiB free")
        average=(time.monotonic()-start)/(step-cursor)
        stats=dict(step=step,loss=loss/accum,language_loss=language/accum,token_error=errors/tokens,
                   lr=rate,grad_norm=norm.item(),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                   device_gib=used,temp=temp,thermal=thermal,free_gib=free,wait_s=waiting,
                   train_seconds_to_check=average*(end-step),seconds=time.monotonic()-lap)
        with (dest/"progress.jsonl").open("a") as f:
            f.write(json.dumps(stats)+"\n")
        if step<=3 or step%8==0 or step==end or arm in ("profile","smoke"):
            print(step,*(f"{k}={stats[k]:.4f}" for k in ("loss","token_error","peak_gib","seconds")),temp,flush=True)
        if step==end or step%64==0:
            assert all(torch.equal(a,b) for a,b in zip(sentinel,base_sentinel(model),strict=True))
            assert any(not torch.equal(a,b) for a,b in zip(initial,params))
            assert all(torch.isfinite(p).all() for p in params)
            ck=dest/f"step-{step}"
            model.save_pretrained(ck,safe_serialization=True,save_embedding_layers=False)
            torch.save(dict(optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                            settings=sha(dest/"settings.json"),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                            next_id=rows[bounds[step][0]]["id"] if step<total else None),ck/"state.pt")
            save(latest,dict(update=step,elapsed=time.monotonic()-start))
            print("Saved",ck,flush=True)
            if arm in ("a","b") and step%64==0:
                import gc
                from pilot_export import evaluate
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                with torch.random.fork_rng(devices=[0]):
                    evaluate(arm,step)
                gc.collect()
                torch.cuda.empty_cache()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm",choices=["smoke","profile","a","b","full-a","full-b","repeat-a","repeat-b"])
    cli.add_argument("--until",type=int)
    cli.add_argument("--micro",type=int,default=2)
    cli.add_argument("--no-checkpointing",action="store_true")
    a=cli.parse_args()
    tag=f"profile-{a.micro}" if a.arm=="profile" and a.micro!=2 else None
    train(a.arm,a.until,a.micro,not a.no_checkpointing,tag)
