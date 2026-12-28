"""Merge a fresh copy of a local adapter, convert to FP16 and screen with Faster Whisper."""
import argparse
import gc
import shutil
import tempfile
from pathlib import Path
from pilot_data import BASE, BASE_SHA, REV, ROOT, load, manifest, save, sha, balanced_slice
import torch
from ctranslate2.converters import TransformersConverter
from transformers import WhisperForConditionalGeneration
from peft import PeftModel
from faster_whisper import WhisperModel
from pilot_audit import screen
from score_asr import score


def export(arm,step):
    ck=ROOT/arm/f"step-{step}"
    adapter_hash=sha(ck/"adapter_model.safetensors")
    out=ck/"ct2"
    if (out/"export.json").exists():
        card=load(out/"export.json")
        if card["adapter_sha256"]!=adapter_hash or sha(out/"model.bin")!=card["model_sha256"]:
            raise ValueError("Stale export")
        return out
    if sha(BASE/"model.safetensors")!=BASE_SHA:
        raise ValueError("Base checkpoint changed")
    torch.set_num_threads(4)
    model=WhisperForConditionalGeneration.from_pretrained(str(BASE),local_files_only=True,dtype=torch.float32)
    model=PeftModel.from_pretrained(model,str(ck),local_files_only=True).eval()
    merged=model.merge_and_unload(safe_merge=True).half()
    with tempfile.TemporaryDirectory(dir=ck) as tmp:
        merged.save_pretrained(tmp,safe_serialization=True)
        del merged,model
        gc.collect()
        for file in BASE.iterdir():
            if file.suffix in (".json",".txt") and file.name not in ("config.json","generation_config.json"):
                shutil.copyfile(file,Path(tmp)/file.name)
        converter=TransformersConverter(tmp,copy_files=["tokenizer.json","preprocessor_config.json"])
        converter.convert(str(out),quantization="float16")
    if sha(out/"model.bin")==sha(Path("models/turbo/model.bin")):
        raise ValueError("Adapter did not change the model")
    save(out/"export.json",dict(base="openai/whisper-large-v3-turbo",base_revision=REV,
             adapter_sha256=adapter_hash,model_sha256=sha(out/"model.bin"),arm=arm,step=step))
    return out


def evaluate(arm,step):
    out=export(arm,step)
    model=WhisperModel(str(out),device="cuda",compute_type="float16",local_files_only=True)
    if arm=="smoke":
        subset=set(load(ROOT/"smoke-draw.json"))
        rows=[r for r in manifest("train") if r["id"] in subset]
        baseline=[r for r in load(ROOT/"audit.json") if r["id"] in subset]
    else:
        rows=balanced_slice(manifest("dev"),10)
        baseline=load(ROOT/"roundtrip.json")
    assert {r["id"] for r in rows}=={r["id"] for r in baseline}
    result=screen(model,rows,out.parent/"screen.json")
    report=dict(before=score(baseline),after=score(result))
    save(out.parent/"screen-scores.json",report)
    print(arm,step,"WER",report["before"]["macro_wer"],"->",report["after"]["macro_wer"],flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=["smoke","a","b","full-a","full-b","repeat-a","repeat-b"])
    parser.add_argument("step",type=int)
    parser.add_argument("--export-only",action="store_true")
    args=parser.parse_args()
    (export if args.export_only else evaluate)(args.arm,args.step)
