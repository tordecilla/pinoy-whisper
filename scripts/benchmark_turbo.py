"""Local Faster Whisper, batch-one development benchmark. Never reads test rows."""
from collections import Counter
import argparse
import ctypes as ct
import hashlib
import importlib.metadata as md
import io
import json
from pathlib import Path
import platform
import threading
import time
import wave
from datetime import datetime

import numpy as np
import torch
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

from score_asr import score, normalize

RUN = Path("data/runs")
SPLITS = Path("data/splits")
MODELS = {
    "turbo": (
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
        "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
    ),
    "large-v3": (
        "Systran/faster-whisper-large-v3",
        "edaa852ec7e145841d8ffdb056a99866b5f0a478",
        "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1",
    ),
}
OPTIONS = dict(language=None,task="transcribe",beam_size=5,temperature=0.0,
               condition_on_previous_text=False,vad_filter=False,word_timestamps=False,
               without_timestamps=True,initial_prompt=None)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


class Memory(ct.Structure):
    _fields_ = [(k,ct.c_ulonglong) for k in ("total","free","used")]


class Monitor:
    def __init__(self):
        self.api=ct.WinDLL("nvml.dll")
        self.gpu=ct.c_void_p()
        if self.api.nvmlInit_v2() or self.api.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(self.gpu)):
            raise RuntimeError("Cannot read GPU memory")
        self.peak=0
        self.stop=threading.Event()

    def sample(self):
        mem=Memory()
        if self.api.nvmlDeviceGetMemoryInfo(self.gpu,ct.byref(mem)):
            raise RuntimeError("GPU memory read failed")
        self.peak=max(self.peak,mem.used)
        return mem.used

    def watch(self):
        while not self.stop.wait(0.1):
            self.sample()


def decode(src,row):
    src.seek(row["offset"])
    with wave.open(io.BytesIO(src.read(row["size"]))) as wav:
        raw=wav.readframes(wav.getnframes())
        rate=wav.getframerate()
    if hashlib.sha256(raw).hexdigest()!=row["pcm_sha256"]:
        raise ValueError("PCM mismatch")
    audio=np.frombuffer(raw,dtype="<i2").astype(np.float32)/32768
    return audio if rate==16000 else resample_poly(audio,16000,rate)


def infer(model, audio):
    segments,info=model.transcribe(audio,**OPTIONS)
    hyp="".join(s.text for s in segments).strip()
    return hyp, info.language, float(info.language_probability)


def main(name="turbo", candidate=None):
    if candidate is None:
        MODEL = Path("models") / name
        BASE, REV, MODEL_SHA = MODELS[name]
    else:
        import re
        if not re.fullmatch(r"ft-[a-z0-9-]+",name):
            raise ValueError("Use a separate ft-... run name")
        MODEL = Path(candidate)
        card = json.loads((MODEL/"export.json").read_text())
        BASE, REV, MODEL_SHA = card["base"],card["adapter_sha256"],card["model_sha256"]
    manifest=SPLITS/"dev.jsonl"
    frozen=json.loads((SPLITS/"freeze.json").read_text())
    if digest(manifest)!=frozen["hashes"]["dev"]:
        raise ValueError("Development manifest changed")
    rows=[json.loads(line) for line in manifest.read_text(encoding="utf-8").split("\n") if line]
    evaluate(RUN, name, "dev", MODEL, (BASE, REV, MODEL_SHA), rows, digest(manifest))


def evaluate(directory, name, split, MODEL, identifiers, rows, manifest_hash):
    """Shared timing boundary. Only the caller selects and authorizes the data."""
    from pilot_data import save
    BASE, REV, MODEL_SHA = identifiers
    if digest(MODEL/"model.bin")!=MODEL_SHA:
        raise ValueError("Model checksum mismatch")
    directory.mkdir(exist_ok=True,parents=True)
    prefix=directory/f"{name}-{split}"
    OUT=prefix.with_suffix(".jsonl")
    META=directory/f"{prefix.name}-config.json"
    runtime=directory/f"{prefix.name}-runtime.jsonl"
    if not rows or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Invalid manifest")
    config=dict(model=BASE, revision=REV,sha256=MODEL_SHA,device=torch.cuda.get_device_name(),
                compute_type="float16", options=OPTIONS, manifest=manifest_hash,
                packages={p:md.version(p) for p in ["ctranslate2","faster-whisper","torch","numpy","jiwer"]},
                python=platform.python_version())
    if name != "turbo":
        baseline=json.loads((directory/f"turbo-{split}-config.json").read_text())
        if any(config[k]!=baseline[k] for k in config if k not in {"model","revision","sha256"}):
            raise ValueError("Benchmark conditions differ from Turbo")
    if META.exists():
        old=json.loads(META.read_text())
        if old!=config: raise ValueError("Configuration changed. Use a separate run directory.")
    else:
        save(META,config)
    results=[]
    if OUT.exists():
        results=[json.loads(line) for line in OUT.read_text(encoding="utf-8").split("\n") if line]
        if [r["id"] for r in results]!=[r["id"] for r in rows[:len(results)]]:
            raise ValueError("Existing outputs do not match frozen order")
        if any(any(r[k]!=t[k] for k in ("reference","language","speaker","seconds"))
               for r,t in zip(results,rows)):
            raise ValueError("Existing reference data changed")
        if results:
            blocks=[json.loads(x) for x in runtime.read_text().splitlines()] if runtime.exists() else []
            covered=blocks[-1]["last"] if blocks else 0
            if covered!=len(results):
                raise ValueError("Timing record incomplete. Inspect interrupted benchmark before resuming.")
    if len(results)<len(rows):
        mon=Monitor()
        before=mon.sample()
        model=WhisperModel(str(MODEL),device="cuda",compute_type="float16",local_files_only=True)
        print("Model loaded",model.model.compute_type,len(rows),"clips",flush=True)
        with Path("data/derived/pld.tar").open("rb") as src, OUT.open("a",encoding="utf-8") as out:
            start=time.perf_counter()
            infer(model,decode(src,rows[0]))
            warm=time.perf_counter()-start
            print("Warm-up seconds",round(warm,2),flush=True)
            mon.peak=0
            mon.sample()
            watcher=threading.Thread(target=mon.watch,daemon=True)
            watcher.start()
            first=len(results)
            started=datetime.now().astimezone().isoformat()
            previous=runtime.read_bytes() if runtime.exists() else b""
            for row in rows[first:]:
                start=time.perf_counter()
                hyp,lang,prob=infer(model,decode(src,row))
                elapsed=time.perf_counter()-start
                data={k:row[k] for k in ("id","speaker","language","reference","seconds")}
                data.update(hypothesis=hyp,detected=lang,probability=prob,latency=elapsed)
                out.write(json.dumps(data,ensure_ascii=False)+"\n")
                out.flush()
                results.append(data)
                if len(results)%100==0 or len(results)==len(rows):
                    print(f"{len(results)}/{len(rows)}",flush=True)
                current=dict(started=started,warmup=warm,first=first,last=len(results),
                             gpu_bytes_before=before,gpu_bytes_peak=mon.peak)
                tmp=runtime.with_suffix(".tmp")
                tmp.write_bytes(previous+(json.dumps(current)+"\n").encode())
                tmp.replace(runtime)
            mon.stop.set()
            watcher.join()
    if len(results)!=len(rows):
        raise ValueError("Incomplete results")
    report=score(results)
    for k in [*report["languages"],"overall"]:
        group=[r for r in results if r["language"]==k or k=="overall"]
        seconds=sum(r["seconds"] for r in group)
        latency=[r["latency"] for r in group]
        part=report["languages"][k] if k!="overall" else report.setdefault("overall",{})
        part.update(speakers=len({r["speaker"] for r in group}),seconds=seconds,
                    detected=dict(Counter(r["detected"] for r in group)),
                    empty=sum(not normalize(r["hypothesis"]) for r in group),
                    rtf=sum(latency)/seconds,elapsed=sum(latency),
                    p50=float(np.median(latency)),p95=float(np.percentile(latency,95)))
    report["predictions_sha256"]=digest(OUT)
    save(directory/f"{prefix.name}-scores.json",report)
    print("Macro WER",report["macro_wer"],"RTF",report["overall"]["rtf"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="turbo")
    parser.add_argument("--candidate", type=Path)
    args=parser.parse_args()
    main(args.model, args.candidate)
