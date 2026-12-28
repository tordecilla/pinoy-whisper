"""Paired, speaker-clustered comparison on the frozen dev manifest."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein

from report_turbo import LABELS, N, interval, load, sha
from score_asr import REGIONAL, normalize, score

RUN = Path("data/runs")
SPLIT = Path("data/splits")
MODELS = ("turbo", "large-v3")


def read_rows(path):
    with path.open(encoding="utf-8") as reader:
        return [json.loads(line) for line in reader]


def verify(name, manifest, digest, directory=RUN, split="dev"):
    cfg = load(directory / f"{name}-{split}-config.json")
    stats = load(directory / f"{name}-{split}-scores.json")
    prediction_path = directory / f"{name}-{split}.jsonl"
    if cfg["manifest"] != digest or stats["predictions_sha256"] != sha(prediction_path):
        raise ValueError(f"Changed manifest or predictions for {name}")
    rows = read_rows(prediction_path)
    for truth, row in zip(manifest, rows, strict=True):
        if any(row[key] != truth[key] for key in ("id", "language", "speaker", "reference", "seconds")):
            raise ValueError(f"Misaligned row in {name}")
    recalc = score(rows)
    if recalc["macro_wer"] != stats["macro_wer"]:
        raise ValueError("Regional macro average changed")
    for lang in LABELS:
        for form in ("raw", "normalized"):
            if recalc["languages"][lang][form] != stats["languages"][lang][form]:
                raise ValueError(f"Score mismatch in {lang}")
    runs = read_rows(directory / f"{name}-{split}-runtime.jsonl")
    if [i for run in runs for i in range(run["first"], run["last"])] != list(range(len(rows))):
        raise ValueError("Incomplete timing information")
    perf = dict(stats["overall"])
    perf.update(peak_gib=max(r["gpu_bytes_peak"] for r in runs) / 2**30,
                before_gib=runs[0]["gpu_bytes_before"] / 2**30,
                speed=1 / perf["rtf"], warmup=sum(r["warmup"] for r in runs),
                started=runs[0]["started"])
    return cfg, rows, stats, perf


def paired(rows_a, rows_b):
    # Each speaker contributes reference lengths and both models' edits.
    counts = defaultdict(lambda: defaultdict(lambda: np.zeros(6, dtype=np.int64)))
    for a, b in zip(rows_a, rows_b, strict=True):
        if any(a[key] != b[key] for key in ("id", "speaker", "language", "reference")):
            raise ValueError("Unpaired clips")
        ref, x, y = normalize(a["reference"]), normalize(a["hypothesis"]), normalize(b["hypothesis"])
        counts[a["language"]][a["speaker"]] += [
            len(ref.split()), Levenshtein.distance(ref.split(), x.split()),
            Levenshtein.distance(ref.split(), y.split()), len(ref),
            Levenshtein.distance(ref, x), Levenshtein.distance(ref, y),
        ]
    rng = np.random.default_rng(20261227)
    draws = {}
    rates = {}
    for lang in LABELS:
        speakers = counts[lang]
        arr = np.stack([speakers[k] for k in sorted(speakers)])
        ids = rng.integers(len(arr), size=(N, len(arr)))
        resampled = arr[ids].sum(axis=1)
        # Original counts in row zero give the point estimate.
        w, a, b, c, p, q = np.vstack([arr.sum(axis=0), resampled]).T
        draws[lang] = np.stack([a / w, b / w, p / c, q / c])
    draws["macro"] = np.mean([draws[key] for key in REGIONAL], axis=0)
    for lang, (wa, wb, ca, cb) in draws.items():
        rates[lang] = dict(turbo_wer=wa[0], large_wer=wb[0], turbo_cer=ca[0], large_cer=cb[0],
                           wer_delta=wb[0]-wa[0], wer_interval=interval((wb-wa)[1:]),
                           cer_delta=cb[0]-ca[0], cer_interval=interval((cb-ca)[1:]))
    return rates


def compare(candidate="large-v3", baseline="turbo"):
    import re
    if any(not re.fullmatch("ft-[a-z0-9-]+",n) and n not in MODELS for n in [candidate,baseline]):
        raise ValueError("Invalid run name")
    names=(baseline,candidate)
    digest = sha(SPLIT / "dev.jsonl")
    if digest != load(SPLIT / "freeze.json")["hashes"]["dev"]:
        raise ValueError("Development manifest changed")
    manifest = read_rows(SPLIT / "dev.jsonl")
    summary = summarize(names, manifest, digest)
    output="paired-dev.json" if names==MODELS else f"{candidate}-vs-{baseline}.json"
    from pilot_data import save
    save(RUN / output, summary)
    print(json.dumps(summary, indent=2))


def summarize(names, manifest, digest, directory=RUN, split="dev"):
    baseline,candidate=names
    runs = [verify(name, manifest, digest, directory, split) for name in names]
    comparable = [{k:v for k,v in cfg.items() if k not in ("model","revision","sha256")}
                  for cfg, *_ in runs]
    if comparable[0] != comparable[1]:
        raise ValueError("Incompatible model settings")
    rates = paired(runs[0][1], runs[1][1])
    summary = {"manifest": digest, "large_minus_turbo": rates, "bootstrap_replicates": N}
    # Descriptive check only. Both models choose their own tokens on these clips.
    matched = [(a, b) for a, b in zip(runs[0][1], runs[1][1], strict=True)
               if a["language"] in REGIONAL]
    summary["regional_detection_agreement"] = sum(a["detected"] == b["detected"] for a,b in matched)
    summary["regional_identical_text"] = sum(normalize(a["hypothesis"]) == normalize(b["hypothesis"])
                                              for a,b in matched)
    for name, (cfg, rows, stats, perf) in zip(names, runs):
        key = "turbo" if name == baseline else "large"
        for lang in LABELS:
            metrics = stats["languages"][lang]["normalized"]
            for measure in ("wer", "cer"):
                if metrics[measure] != rates[lang][f"{key}_{measure}"]:
                    raise ValueError(f"Independent edit distance mismatch in {lang}")
        reg = [r for r in rows if r["language"] in REGIONAL]
        summary[name] = dict(runtime=perf, revision=cfg["revision"],
                             regional_tagalog=sum(r["detected"]=="tl" for r in reg),
                             regional_clips=len(reg))
    if names!=MODELS:
        summary["candidate_minus_baseline"]={
            lang:{k.replace("turbo_", "baseline_").replace("large_", "candidate_"):v
                  for k,v in row.items()} for lang,row in summary.pop("large_minus_turbo").items()}
        summary["models"]=list(names)
    return summary


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--candidate",default="large-v3")
    parser.add_argument("--baseline",default="turbo")
    args=parser.parse_args()
    compare(args.candidate,args.baseline)
