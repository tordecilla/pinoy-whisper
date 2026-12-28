"""Validate a local FP16 export against its original unmerged adapter on dev only."""
import argparse
from pathlib import Path
import re

from pilot_data import BASE, BASE_SHA, REV, ROOT, TAR, balanced_slice, load, manifest, read_lines, save, sha
from score_asr import normalize


def checkpoint(name):
    match=re.fullmatch(r"ft-v1-(?:(full|repeat)-)?([ab])(?:-(\d+))?",name)
    if not match or bool(match[1])!=bool(match[3]):
        raise ValueError("Unknown candidate name")
    arm=(match[1]+"-" if match[1] else "")+match[2]
    step=int(match[3] or 256)
    return ROOT/arm/f"step-{step}"


def verify_files(name):
    ck=checkpoint(name)
    out=ck/"ct2"
    info=load(out/"export.json")
    config=load(ROOT.parent/f"{name}-dev-config.json")
    if not (info["base_revision"]==REV and sha(BASE/"model.safetensors")==BASE_SHA and
            info["adapter_sha256"]==sha(ck/"adapter_model.safetensors")==config["revision"] and
            info["model_sha256"]==sha(out/"model.bin")==config["sha256"] and
            ck==ROOT/info["arm"]/f"step-{info['step']}"):
        raise ValueError("Candidate identity mismatch")
    for file in ["tokenizer.json","preprocessor_config.json","vocabulary.json","config.json"]:
        if load(out/file)!=load(Path("models/turbo")/file):
            raise ValueError(f"Export changed {file}")
    return ck,info


def validate(name):
    import torch
    from benchmark_turbo import decode, infer, WhisperModel
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor
    ck,info=verify_files(name)
    saved={r["id"]:r for r in read_lines(ROOT.parent/f"{name}-dev.jsonl")}
    sample=balanced_slice(manifest("dev"),2)
    torch.set_num_threads(4)
    base=WhisperForConditionalGeneration.from_pretrained(
        str(BASE),local_files_only=True,dtype=torch.float32,attn_implementation="sdpa")
    original=PeftModel.from_pretrained(base,str(ck),local_files_only=True).to("cuda").eval()
    fe=WhisperFeatureExtractor.from_pretrained(str(BASE),local_files_only=True)
    ct2=WhisperModel(str(ck/"ct2"),device="cuda",compute_type="float16",local_files_only=True)
    config=base.generation_config
    lang_ids=list(config.lang_to_id.values())
    positions=agreements=language_agreements=reload_matches=0
    with TAR.open("rb") as src, torch.inference_mode():
        for r in sample:
            wave=decode(src,r)
            text,language,_=infer(ct2,wave)
            old=saved[r["id"]]
            reload_matches+=int(language==old["detected"] and normalize(text)==normalize(old["hypothesis"]))
            # Check next-token decisions at identical decoder prefixes. No reference tokens.
            inputs=fe(wave,sampling_rate=16000,return_tensors="pt").input_features
            prefix=[config.decoder_start_token_id,config.lang_to_id[f"<|{language}|>"],
                    config.task_to_id["transcribe"],config.no_timestamps_token_id]
            generation=ct2.model.generate(ct2.encode(inputs.numpy()),[prefix],beam_size=1,
                                          suppress_tokens=[],suppress_blank=False,max_length=128)
            seq=list(generation[0].sequences_ids[0])
            ids=torch.tensor([prefix+seq],device="cuda")
            logits=original(input_features=inputs.cuda(),decoder_input_ids=ids,use_cache=False).logits[0]
            language_agreements+=int(lang_ids[logits[0,lang_ids].argmax().item()]==prefix[1])
            agreements+=int((logits[len(prefix)-1:-1].argmax(-1)==ids[0,len(prefix):]).sum().item())
            positions+=len(seq)
    result=dict(name=name,export=info,clips=len(sample),reload_matches=reload_matches,
                language_agreements=language_agreements,token_agreements=agreements,positions=positions,
                passed=reload_matches==len(sample) and language_agreements>=len(sample)-1
                       and positions>0 and agreements/positions>=.98)
    save(ck/"conversion-check.json",result)
    print(name,result,flush=True)
    if not result["passed"]:
        raise ValueError("Investigate conversion on development before unlocking test")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    validate(p.parse_args().name)
