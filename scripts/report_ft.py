"""Write aggregate pilot and held-out reports. Keep examples and artifacts local."""
import argparse
from pathlib import Path
from statistics import mean
from collections import Counter

from pilot_data import ROOT, load, manifest, read_lines, sha
from report_turbo import LABELS, bootstrap
from final_eval import FINAL, LOCK, selected
from verify_export import checkpoint

RUN=ROOT.parent


def interval(values):
    return " to ".join(f"{100*x:+.2f}" for x in values)


def write(path, lines):
    tmp=path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines)+"\n",encoding="utf8")
    tmp.replace(path)


def caveats():
    split=load(ROOT/"design.json")["split"]
    return ["## Scope and provenance","",
        "These results cover automatically screened read prompts. Human review of audio and transcript agreement is pending. "
        "Exact normalized prompts, PCM, IDs and speakers are disjoint. Cross-language translations and near duplicates may remain. "
        "Results on groups with few speakers are exploratory. Taglish, conversational speech, long recordings and noise remain unmeasured.","",
        "The [Mozilla UP-DSP Philippine Languages Database](https://mozilladatacollective.com/datasets/cmmxhw46c00tqnw07xyr94zjk) "
        "archive passed byte count, storage ETag and gzip checks. Its SHA-256 differs from the catalog value. "
        f"The local copy is `{split['archive_sha256']}`. Keep the data and derived model files local for research."]


def pilots():
    design=load(ROOT/"design.json")
    mix=design["draws"]
    reports={k:load(RUN/f"ft-v1-{k}-vs-turbo.json") for k in ("a","b")
             if (RUN/f"ft-v1-{k}-vs-turbo.json").exists()}
    lines=["# Turbo LoRA pilots","","Both arms start from the same unmodified Turbo checkpoint. Each fits "
           "3,276,800 adapter parameters in 256 updates of 32 clips. The 8,192 clips in each arm are distinct within that arm. "
           "A uses a random sample of the available clips. B assigns draws in proportion to the square root of each language’s "
           "clip count and cycles through speakers. Both use automatic detection, no prompt and Faster Whisper FP16 on CUDA.","",
           "## Full development comparison","","The regional mean gives each of eight languages equal weight. The interval shows the "
           "candidate minus stock difference in percentage points from 5,000 paired speaker bootstrap samples. Lower WER is better.","",
           "| Model | Mean WER | Mean CER | WER reduction | 95% interval (points) | Filipino WER | English WER | Speed |",
           "|---|---:|---:|---:|---:|---:|---:|---:|",
           "| Stock Turbo | 57.04% | 14.95% | — | — | 12.84% | 10.28% | 18.11× |"]
    for arm,report in reports.items():
        delta=report["candidate_minus_baseline"]
        m=delta["macro"]
        speed=report["ft-v1-"+arm]["runtime"]["speed"]
        lines.append(f"| Pilot {arm.upper()} | {m['candidate_wer']:.2%} | {m['candidate_cer']:.2%} | "
                     f"{-m['wer_delta']/m['baseline_wer']:.2%} | {interval(m['wer_interval'])} | "
                     f"{delta['fil']['candidate_wer']:.2%} | {delta['eng']['candidate_wer']:.2%} | {speed:.2f}× |")
    if (RUN/"ft-v1-b-vs-ft-v1-a.json").exists():
        m=load(RUN/"ft-v1-b-vs-ft-v1-a.json")["candidate_minus_baseline"]["macro"]
        lines+=["",f"B minus A was {m['wer_delta']*100:+.2f} WER points. The paired 95% interval was {interval(m['wer_interval'])} points."]
    if (ROOT/"pilot-selection.json").exists():
        choice=load(ROOT/"pilot-selection.json")
        if choice["repeat"]:
            rep=choice["repeat"]
            lines+=["",f"The second seed for {rep['name']} scored {rep['wer']:.2%} regional WER."]
        lines+=["",f"The [selection rule](FINETUNING.md) chose **{choice['arm']}** for the full run."]
    lines+=["","## Language coverage","","| Language | A draws | B draws | Stock WER | A WER | B WER | A CER | B CER |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    stock=load(RUN/"turbo-dev-scores.json")
    for code,label in LABELS.items():
        cols=[f"{mix[k]['mix'][code]['clips']:,}" for k in ("a","b")]
        cols.append(f"{stock['languages'][code]['normalized']['wer']:.2%}")
        for kind in ("candidate_wer","candidate_cer"):
            for k in ("a","b"):
                cols.append(f"{reports[k]['candidate_minus_baseline'][code][kind]:.2%}" if k in reports else "—")
        lines.append("| "+" | ".join([label,*cols])+" |")
    lines+=["","## Training cost","","| Arm | Drawn hours | Mean seconds per update after first | Peak training GiB | Peak sampled °C |",
            "|---|---:|---:|---:|---:|"]
    for k in reports:
        stats=read_lines(ROOT/k/"progress.jsonl")
        hours=sum(v["seconds"] for v in mix[k]["mix"].values())/3600
        lines.append(f"| {k.upper()} | {hours:.2f} | {mean(s['seconds'] for s in stats[1:]):.2f} | "
                     f"{max(s['peak_gib'] for s in stats):.2f} | {max(s['temp'] for s in stats)} |")
    lines+=["","At this speed a pass of 93,870 draws takes roughly 6 hours of training plus 45 minutes for four exports and evaluations. "
            "Three passes would take around 20–21 hours. Early stopping follows three checks without a qualifying improvement.","",
            "The unmodified FP16 conversion matched stock normalized text and detection on all 100 development screen clips. "
            "A separate 200-pair automated training audit and a training-wide screen flagged eight pairs for exclusion. "
            "Disagreement with the stock model alone cannot prove a transcript is wrong.","",*caveats()]
    write(Path("PILOTS.md"),lines)


def final():
    name=selected()
    lock=load(LOCK)
    result=load(FINAL/"results.json")
    if lock["candidate"]!=name or result["models"]!=["turbo",name] or result["freeze_sha256"]!=sha(LOCK):
        raise ValueError("Wrong report inputs")
    ck=checkpoint(name)
    root=ck.as_posix()
    delta=result["candidate_minus_baseline"]
    m=delta["macro"]
    reduction=-m["wer_delta"]/m["baseline_wer"]
    targets=result["targets"]
    passed=all(v for k,v in targets.items() if k!="taglish")
    assessment=("The adapter met all measured targets. Use it for local read-speech research. "
                "Keep stock Turbo available for mixed conversation." if passed else
                "Keep stock Turbo as the default. The adapter missed at least one measured target.")
    names=["turbo",name]
    stats=[load(FINAL/(n+"-test-scores.json")) for n in names]
    if any(s["predictions_sha256"]!=sha(FINAL/(n+"-test.jsonl")) for s,n in zip(stats,names)):
        raise ValueError("Predictions changed")
    clips=sum(a["clips"] for a in stats[0]["languages"].values())
    speakers=result["turbo"]["runtime"]["speakers"]
    choice=load(ROOT/"pilot-selection.json")
    arm=choice["arm"]
    plan=load(ROOT/(arm+"-plan.json"))
    steps=read_lines(ROOT/arm/"progress.jsonl")
    if [r["step"] for r in steps]!=list(range(1,len(steps)+1)):
        raise ValueError("Missing training telemetry")
    draws=load(ROOT/(arm+"-draw.json"))
    if sha(ROOT/(arm+"-draw.json"))!=plan["hash"]:
        raise ValueError("Full training plan changed")
    count=plan["clips_per_pass"]
    end=len(steps)//plan["updates_per_pass"]*count+(len(steps)%plan["updates_per_pass"])*32
    used=set(draws[:end])
    pool=[row for row in manifest("train") if row["id"] in used]
    train_speakers=len({r["speaker"] for r in pool})
    hours=sum(r["seconds"] for r in pool)/3600
    log=[f"The full run used {len(steps):,} optimizer updates and {end:,} clip draws. "
         f"Those draws covered {len(used):,} distinct recordings ({hours:.2f} hours) from {train_speakers} speaker IDs. "
         "Square-root sampling increased the exposure of smaller languages. Each clip appeared at most four times per pass.","",
         f"Training on the local NVIDIA RTX 5060 Ti took {sum(s['seconds'] for s in steps)/3600:.2f} hours of optimizer updates, "
         "excluding startup, checkpointing, export and evaluations. "
         f"Peak allocated training memory was {max(s['peak_gib'] for s in steps):.2f} GiB. "
         f"The highest sampled GPU temperature was {max(s['temp'] for s in steps)} °C."]
    ranges=[bootstrap(read_lines(FINAL/(n+"-test.jsonl")))[0] for n in names]
    lines=["# Held-out Philippine read-speech results","",f"**{assessment}**","",
           f"On the same {clips:,} clips from {speakers} held-out speaker IDs, regional WER changed from {m['baseline_wer']:.2%} to "
           f"{m['candidate_wer']:.2%}. That is a {reduction:.2%} relative reduction. "
           f"The 95% interval for the change is {interval(m['wer_interval'])} points. "
           f"Regional CER changed from {m['baseline_cer']:.2%} to {m['candidate_cer']:.2%}.","",
           f"The [locked protocol]({LOCK.as_posix()}) selected `{name}` on development data. "
           "Both models used automatic language detection, no prompt, beam five, temperature zero, no VAD, "
           "no prior context and no timestamps. Normalization uses v1. Each language contributes equally to the regional mean. "
           "Intervals use 5,000 paired speaker bootstrap draws within language.","",
           "## Normalized error rates","","| Subset | Stock WER | Adapted WER | WER change (95% interval, points) | Stock CER | Adapted CER | CER change (95% interval, points) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for code,label in {**LABELS,"macro":"Eight-language mean"}.items():
        d=delta[code]
        lines.append(f"| {label} | {d['baseline_wer']:.2%} | {d['candidate_wer']:.2%} | {100*d['wer_delta']:+.2f} "
                     f"({interval(d['wer_interval'])}) | {d['baseline_cer']:.2%} | {d['candidate_cer']:.2%} | "
                     f"{100*d['cer_delta']:+.2f} ({interval(d['cer_interval'])}) |")
    lines+=["","## Frozen targets","","| Measure | Target | Observed | Result |","|---|---|---:|---|"]
    ratio=result[name]["runtime"]["speed"]/result["turbo"]["runtime"]["speed"]
    for key,label,limit,value in [("regional","Regional WER reduction","≥ 20%",f"{reduction:.2%}"),
             ("fil","Filipino WER change","≤ +1 point",f"{100*delta['fil']['wer_delta']:+.2f} points"),
             ("eng","English WER change","≤ +2 points",f"{100*delta['eng']['wer_delta']:+.2f} points"),
             ("speed","Throughput retained","≥ 90%",f"{ratio:.2%}")]:
        lines.append(f"| {label} | {limit} | {value} | {'Pass' if targets[key] else 'Miss'} |")
    lines+=["| Taglish WER change | ≤ +1 point | — | Unmeasured |","","## Coverage and speaker variation","",
            "| Language | Clips | Speakers | Prompts | Hours | Words | Characters | Stock speaker WER range | Adapted range |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    coverage=load(ROOT/"design.json")["split"]["coverage"]["test"]
    for code,label in LABELS.items():
        a=stats[0]["languages"][code]
        ref=a["normalized"]
        span=[]
        for by_language in ranges:
            w=[s["wer"] for s in by_language[code].values()]
            span.append(f"{min(w):.1%}–{max(w):.1%}")
        lines.append(f"| {label} | {a['clips']} | {a['speakers']} | {coverage[code]['prompts']} | "
                     f"{a['seconds']/3600:.3f} | {ref['reference_words']} | {ref['reference_characters']} | {span[0]} | {span[1]} |")
    lines+=["","## Speed and detection","","Batch one, local CUDA FP16. Latencies include audio reading, PCM verification, "
            "resampling and full decoding. Loading and warm-up are separate. Peak memory covers the entire GPU.","",
            "| System | Speed | RTF | p50 (s) | p95 (s) | Warm-up (s) | Peak GiB | Empty | Regional clips detected as tl |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in names:
        v=result[key]["runtime"]
        lines.append(f"| {key} | {v['speed']:.2f}× | {v['rtf']:.4f} | {v['p50']:.3f} | {v['p95']:.3f} | "
                     f"{v['warmup']:.2f} | {v['peak_gib']:.2f} | {v['empty']} | "
                     f"{result[key]['regional_tagalog']}/{result[key]['regional_clips']} |")
    lines+=["","## Detection by language and raw scores","","| Language | System | Detection counts and rates | Raw WER | Raw CER | Empty |",
            "|---|---|---|---:|---:|---:|"]
    for code,label in LABELS.items():
        for i,system in enumerate(["Stock","Adapted"]):
            a=stats[i]["languages"][code]
            detect=", ".join(f"{lang} {count} ({count/a['clips']:.1%})" for lang,count in Counter(a["detected"]).most_common())
            lines.append(f"| {label} | {system} | {detect} | {a['raw']['wer']:.2%} | {a['raw']['cer']:.2%} | {a['empty']} |")
    lines+=["","## Development history","",*log,"",
            "The two control columns show WER differences from stock Turbo. The selected checkpoint minimizes regional WER among qualifying models.","",
            "| Checkpoint | Regional WER | Filipino change | English change | Speed retained | Qualifies for selection |",
            "|---|---:|---:|---:|---:|---|"]
    for c in load(ROOT/choice["arm"]/"selection.json")["checks"]:
        lines.append(f"| {c['name']} | {c['wer']:.2%} | {c['fil_delta']*100:+.2f} points | {c['eng_delta']*100:+.2f} points | "
                     f"{c['speed_ratio']:.1%} | {'Yes' if c['qualifies'] else 'No'} |")
    lines+=["","## Development prompt diagnostics","","The same 100 development clips were used for each condition. "
            "The prompt was `Transkripsiyon.` for all clips. The primary comparison kept automatic detection without a prompt.","",
            "| System | Condition | Regional WER | Filipino WER | English WER |","|---|---|---:|---:|---:|"]
    for key in names:
        for condition,item in load(ROOT/"diagnostics"/(key+".json"))["scores"].items():
            lang=item["languages"]
            lines.append(f"| {key} | {condition} | {item['macro_wer']:.2%} | {lang['fil']['normalized']['wer']:.2%} | "
                         f"{lang['eng']['normalized']['wer']:.2%} |")
    lines+=["",*caveats()]
    write(Path("FINETUNING_RESULTS.md"),lines)
    check=load(ck/"conversion-check.json")
    card=["# Pinoy Whisper Turbo · local research checkpoint","",assessment,"",
          f"Selected **{name}**. See the [held-out scorecard](FINETUNING_RESULTS.md) and [pilot results](PILOTS.md).","",
          f"- [CTranslate2 FP16 model]({root}/ct2) for Faster Whisper",
          f"- [PEFT weights]({root}/adapter_model.safetensors) and [configuration]({root}/adapter_config.json)",
          f"- [Processor](models/turbo-hf) and [stock rollback model](models/turbo)","",
          f"Base revision `{lock['adapter']['base_revision']}` of OpenAI Whisper Large V3 Turbo. "
          "BF16 LoRA training adapted query and value projections with rank 16, alpha 32 and dropout 0.05. "
          "The export merges a copy into the base and uses FP16 without integer quantization.","",*log,"",
          "## Held-out evaluation","",
          f"On {clips:,} short read-speech recordings, regional WER fell from {m['baseline_wer']:.2%} to "
          f"{m['candidate_wer']:.2%}. Filipino WER was {delta['fil']['candidate_wer']:.2%} and English WER was "
          f"{delta['eng']['candidate_wer']:.2%}. The model transcribed at {result[name]['runtime']['speed']:.2f}× real time.","",
          "## Export verification","",
          f"Offline reload reproduced {check['reload_matches']}/{check['clips']} development transcripts after normalization and language detection. "
          f"Greedy CTranslate2 tokens agreed with the unmerged adapter on {check['token_agreements']}/{check['positions']} "
          "matched decoder positions. The check uses the same audio features and predicted prefixes.","",
          "## Offline use","","Run in the project environment from the repository root.","","\x60\x60\x60python",
          "import torch","from faster_whisper import WhisperModel","",f'model = WhisperModel("{root}/ct2", device="cuda", compute_type="float16", local_files_only=True)',
          'segments, info = model.transcribe("audio.wav", task="transcribe", language=None,',
          '                                  beam_size=5, temperature=0.0, vad_filter=False,',
          '                                  condition_on_previous_text=False, without_timestamps=True)',
          'print("".join(s.text for s in segments).strip())',"\x60\x60\x60","",
          "Use `language=\"tl\"` to force Tagalog for Taglish if desired. A detected Tagalog token can represent several regional languages under this training convention. "
          "It cannot identify the spoken Philippine language reliably. Keep human review for consequential transcripts.","",*caveats()]
    write(Path("MODEL_CARD.md"),card)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--final",action="store_true")
    args=parser.parse_args()
    pilots()
    if args.final:
        final()
