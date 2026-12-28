"""Summarize the local benchmark. Exports only aggregate metrics in Markdown."""
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

from score_asr import REGIONAL, measures, normalize, score

LABELS = {"bik":"Bikolano", "ceb":"Cebuano", "hil":"Hiligaynon", "ilo":"Ilokano",
          "pam":"Kapampangan", "pag":"Pangasinan", "tsg":"Tausug", "war":"Waray-Waray",
          "fil":"Filipino", "eng":"English"}
N=5000


def interval(x):
    return [float(v) for v in np.quantile(x, [0.025,0.975])]


def bootstrap(records):
    rng = np.random.default_rng(20261227)
    speakers={}
    samples={}
    for lang in LABELS:
        groups=collections.defaultdict(list)
        for row in records:
            if row["language"]==lang:
                groups[row["speaker"]].append(row)
        counts=[]
        speakers[lang]={}
        for key,group in sorted(groups.items()):
            s=measures([normalize(r["reference"]) for r in group],
                       [normalize(r["hypothesis"]) for r in group])
            errors=sum(s[k] for k in ("substitutions","insertions","deletions"))
            counts.append([errors,s["reference_words"]])
            speakers[lang][key]=dict(wer=s["wer"],words=s["reference_words"],clips=len(group))
        draws=rng.integers(len(counts),size=(N,len(counts)))
        totals=np.asarray(counts)[draws].sum(axis=1)
        samples[lang]=totals[:,0]/totals[:,1]
    samples["macro"]=np.mean([samples[k] for k in REGIONAL],axis=0)
    return speakers,{key:interval(x) for key,x in samples.items()}


def bounds(pair):
    return f"{pair[0]:.1%}–{pair[1]:.1%}"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize():
    path=Path("data/runs")
    split=Path("data/splits")
    frozen=load(split/"freeze.json")
    conf=load(path/"turbo-dev-config.json")
    metrics=load(path/"turbo-dev-scores.json")
    files=path/"turbo-dev.jsonl"
    if sha(files)!=metrics["predictions_sha256"] or sha(split/"dev.jsonl")!=conf["manifest"] or conf["manifest"]!=frozen["hashes"]["dev"]:
        raise ValueError("Artifact hash mismatch")
    records=lines(files)
    manifest=lines(split/"dev.jsonl")
    for expected,row in zip(manifest,records,strict=True):
        if any(row[field]!=expected[field] for field in ("id","language","speaker","seconds","reference")):
            raise ValueError("Prediction and reference misalignment")
    checked=score(records)
    assert checked["macro_wer"]==metrics["macro_wer"]
    for k,v in checked["languages"].items():
        assert v["normalized"]==metrics["languages"][k]["normalized"]
        pairs=[(normalize(r["reference"]),normalize(r["hypothesis"])) for r in records if r["language"]==k]
        words=sum(len(a.split()) for a,_ in pairs)
        chars=sum(len(a) for a,_ in pairs)
        assert sum(Levenshtein.distance(a.split(),b.split()) for a,b in pairs)/words==v["normalized"]["wer"]
        assert sum(Levenshtein.distance(a,b) for a,b in pairs)/chars==v["normalized"]["cer"]
    runtimes=lines(path/"turbo-dev-runtime.jsonl")
    assert [i for r in runtimes for i in range(r["first"],r["last"])]==list(range(len(records)))
    speakers,ci=bootstrap(records)
    (path/"turbo-dev-speakers.json").write_text(json.dumps({"speakers":speakers,"intervals":ci},indent=2))
    total=metrics["overall"]
    summary=metrics["languages"]
    raw=np.mean([summary[k]["raw"]["wer"] for k in REGIONAL])
    pooled=[r for r in records if r["language"] in REGIONAL]
    tl=sum(r["detected"]=="tl" for r in pooled)
    pooled_metrics=measures([normalize(r["reference"]) for r in pooled],
                            [normalize(r["hypothesis"]) for r in pooled])
    avg_cer=np.mean([summary[k]["normalized"]["cer"] for k in REGIONAL])
    text=[
        "# First development benchmark · Faster Whisper Turbo",
        "",
        f"**Regional macro WER {metrics['macro_wer']:.2%}** across {len(pooled):,} clips in eight languages. "
        f"The speaker bootstrap interval is {bounds(ci['macro'])}. Macro CER was {avg_cer:.2%}. "
        f"Pooling all regional reference words gave {pooled_metrics['wer']:.2%} WER. Raw macro WER was {raw:.2%}.",
        "",
        f"The complete run included {len(records):,} clips, {total['speakers']} speaker IDs and {total['seconds']/3600:.3f} hours of audio including controls. "
        "All scheduled predictions were scored. Lower error rates are better. Filipino and English are controls outside the regional mean.",
        "",
        f"Turbo selected Tagalog for {tl:,} of the {len(pooled):,} regional clips ({tl/len(pooled):.2%}). "
        "With identical decoding settings, forcing Tagalog can change the language token only on the remaining clips. "
        "Compare those clips separately when testing the effect of the language setting.",
        "",
        "**Interpret as a provisional baseline.** References are the corpus prompts after automated screening. "
        "They have not received a native-speaker audit against the audio. This run measures read sentences under automatic language detection. "
        "It does not measure continuous conversation, Taglish, or the best possible decoding strategy for each language.",
        "",
        "## Scores by language",
        "",
        "| Language | Speakers | Clips | Minutes | Words | WER | Speaker 95% interval | CER | Most frequent detected code |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for k,name in LABELS.items():
        m=summary[k]
        v=m["normalized"]
        code,n=collections.Counter(m["detected"]).most_common(1)[0]
        text.append(f"| {name} | {m['speakers']} | {m['clips']} | {m['seconds']/60:.1f} | {v['reference_words']:,} | {v['wer']:.2%} | {bounds(ci[k])} | {v['cer']:.2%} | {code} ({n/m['clips']:.0%}) |")
    text += [
        "",
        "The intervals resample whole speaker IDs within each language 5,000 times with replacement. "
        "Pangasinan, Tausug and English each have only two development speakers. Their intervals are especially sensitive to who was recorded. "
        "Detected codes reflect Whisper's available language tokens. A Tagalog code on another language is a decoding choice and does not establish that the speech was Tagalog.",
        "",
        "## Runtime and decoding",
        "",
        f"- {conf['device']}, CUDA FP16, one clip at a time. The run took {total['elapsed']/60:.2f} minutes of measured processing, "
        f"equivalent to {1/total['rtf']:.2f} audio seconds per second (RTF {total['rtf']:.4f}).",
        f"- Median clip latency {total['p50']*1000:.0f} ms, p95 {total['p95']*1000:.0f} ms. "
        f"Peak device memory {max(t['gpu_bytes_peak'] for t in runtimes)/2**30:.2f} GiB including other applications. "
        f"Before loading, the device used {runtimes[0]['gpu_bytes_before']/2**30:.2f} GiB. Memory was sampled every 100 ms.",
        f"- Timing includes local reads, PCM verification, resampling and complete decoding. It excludes loading, warm-up ({sum(t['warmup'] for t in runtimes):.2f} s), result serialization and scoring.",
        f"- Automatic language detection, transcription, beam 5, temperature 0, no text prompt, timestamps, VAD or carryover. Empty normalized hypotheses counted as errors ({total['empty']} clips).",
        "",
        "## Error counts and raw scores",
        "",
        "| Language | Substitutions | Deletions | Insertions | Empty | Raw WER | Raw CER | Speaker WER range |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k,name in LABELS.items():
        m=summary[k]
        v=m["normalized"]
        rates=[s["wer"] for s in speakers[k].values()]
        text.append(f"| {name} | {v['substitutions']} | {v['deletions']} | {v['insertions']} | {m['empty']} | {m['raw']['wer']:.2%} | {m['raw']['cer']:.2%} | {bounds((min(rates),max(rates)))} |")
    text += [
        "",
        "Counts and speaker ranges use normalized text. WER adds substitutions, deletions and insertions and divides by the reference word count. "
        "CER uses characters including spaces. Both may exceed 100% due to insertions. Normalization folds case, normalizes whitespace and Unicode, "
        "and removes nonlexical punctuation while preserving diacritics, internal apostrophes, hyphens and decimal separators.",
        "",
        "## Data and reproducibility",
        "",
        "- The [full inventory](data/inventory.json) includes 334,274 WAV files. The index omits three unreadable WAVs and three empty or incomplete WAVs. "
        "Language-specific read-sentence source filters exclude isolated words, random digits, spontaneous prompts and known cross-language prompt files. "
        "Require mono 16-bit audio, 0.5–30 seconds, at least 2 and at most 90 normalized words, 0.25–6 words per second and peak magnitude above 100. "
        "Remove exact duplicate PCM, nonunique keys and ambiguous speaker IDs. Resample to 16 kHz for inference.",
        f"- Seed `{frozen['seed']}`. Assign speakers and exact normalized prompt texts independently to train, development and test. "
        f"Of {frozen['eligible']:,} eligible rows, {frozen['conflicts']:,} had conflicting assignments and were set aside. "
        "This makes development and test smaller than 10% of the corpus. There was no overlap on clip ID, speaker ID, exact normalized prompt or PCM digest. "
        "Near-duplicates, shared identities across different IDs, translated families and possible overlap with Whisper pretraining remain unverified.",
        "- The [Mozilla release](https://mozilladatacollective.com/datasets/cmmxhw46c00tqnw07xyr94zjk) passed the storage ETag, length and gzip checks. "
        "The catalog checksum differs from the local SHA-256. The [frozen manifest record](data/splits/freeze.json) identifies the exact archive. "
        "All audio, reference text and model outputs remain local.",
        f"- Model [{conf['model']}](https://huggingface.co/{conf['model']}/tree/{conf['revision']}) at `{conf['revision']}`. "
        f"Faster Whisper {conf['packages']['faster-whisper']}, CTranslate2 {conf['packages']['ctranslate2']}, jiwer {conf['packages']['jiwer']}.",
        "- [Run settings](data/runs/turbo-dev-config.json) · [Scores and full detected-language counts](data/runs/turbo-dev-scores.json) · [Speaker-level results](data/runs/turbo-dev-speakers.json).",
        "",
        "To reproduce locally with the pinned weights in `models/turbo`, run the following in PowerShell. Existing matching predictions are reused. Archive the run folder before a fresh timed run.",
        "",
        "```powershell",
        *[f".\\.venv\\Scripts\\python.exe scripts\\{name}.py" for name in ("index_pld","prepare_dev","benchmark_turbo","report_turbo")],
        "```",
    ]
    Path("FIRST_BENCHMARK.md").write_text("\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":
    summarize()
