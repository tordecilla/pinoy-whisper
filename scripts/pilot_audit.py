"""Local conversion check and acoustic/text screening, independent of the test split."""
import time
from collections import Counter
import numpy as np
from pilot_data import BASE, ROOT, TAR, balanced_slice, load, manifest, read_lines, save, sha, text
from benchmark_turbo import WhisperModel, RUN, decode, infer
from score_asr import normalize, score
from rapidfuzz.distance import Levenshtein


def screen(model, rows, path):
    out = []
    with TAR.open("rb") as f:
        infer(model,decode(f,rows[0]))
        for r in rows:
            start = time.perf_counter()
            wave = decode(f,r)
            hyp, lang, _ = infer(model,wave)
            elapsed = time.perf_counter()-start
            ref = normalize(text(r))
            cer = Levenshtein.distance(ref,normalize(hyp))/len(ref)
            clipped = float(np.mean(np.abs(wave)>=.999))
            rms = float(np.sqrt(np.mean(wave**2)))
            out.append(dict(id=r["id"],language=r["language"],reference=r["reference"],hypothesis=hyp,
                            detected=lang,latency=elapsed,cer=cer,clipped=clipped,rms=rms))
            if len(out)%50==0:
                print(path.name,len(out),flush=True)
    save(path,out)
    return out


def main():
    base = RUN.parents[1]/"models"/"turbo-roundtrip"
    stock = base.parent/"turbo"
    for filename in ["model.bin","tokenizer.json","preprocessor_config.json","vocabulary.json","config.json"]:
        a,b = stock/filename,base/filename
        same = sha(a)==sha(b) or (filename.endswith(".json") and load(a)==load(b))
        print(filename,same,flush=True)
        if filename=="config.json" and not same:
            print("Config changes",[k for k in load(a).keys()|load(b).keys() if load(a).get(k)!=load(b).get(k)])
    model=WhisperModel(str(base),device="cuda",compute_type="float16",local_files_only=True)
    dev=balanced_slice(manifest("dev"),10)
    original={r["id"]:r for r in read_lines(RUN/"turbo-dev.jsonl")}
    check=screen(model,dev,ROOT/"roundtrip.json")
    diff=[r["id"] for r in check if normalize(r["hypothesis"])!=normalize(original[r["id"]]["hypothesis"])]
    info=dict(differences=diff,language_changes=sum(r["detected"]!=original[r["id"]]["detected"] for r in check),
              macro_wer=score(check)["macro_wer"],seconds=sum(r["latency"] for r in check),
              stock_seconds=sum(original[r["id"]]["latency"] for r in check))
    save(ROOT/"conversion.json",info)
    print("roundtrip",len(diff),info["language_changes"],info["macro_wer"],flush=True)
    sample=balanced_slice(manifest("train"),20)
    review=screen(model,sample,ROOT/"audit.json")
    flags={r["id"]:"acoustic/text anomaly" for r in review if
           r["rms"]<.001 or r["clipped"]>.01 or r["cer"]>=.65 or not normalize(r["hypothesis"])}
    print("Provisional exclusions",len(flags),"sample",Counter(r["language"] for r in review))
    save(ROOT/"exclusions.json",flags)


if __name__=="__main__":
    main()
