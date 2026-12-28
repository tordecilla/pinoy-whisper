"""Lock the selected artifact and protocol before scoring the one PLD holdout."""
import argparse
from pathlib import Path

from pilot_data import ROOT, FROZEN, load, save, sha, read_lines, manifest
from verify_export import verify_files
from compare_dev import summarize
from prepare_dev import stable
from scale_lora import metrics
from score_asr import normalize, REGIONAL

FINAL=ROOT/"final"
LOCK=FINAL/"frozen.json"
INDEX=Path("data/derived/index.parquet")
LIMITS=dict(relative_wer=.20,fil=.01,eng=.02,throughput_ratio=.90,taglish=.01)


def locked(path, value):
    if path.exists():
        if load(path)!=value:
            raise ValueError(f"Cannot replace frozen record {path}")
    else:
        save(path,value)


def selected():
    choice=load(ROOT/"pilot-selection.json")
    arm=choice["arm"]
    history=load(ROOT/arm/"selection.json")
    if not history["complete"] or not history["checks"]:
        raise ValueError("Full development selection is still in progress")
    info=load(ROOT/(arm+"-plan.json"))
    steps=info["checks"]
    checks=history["checks"]
    if [c["name"] for c in checks]!=[f"ft-v1-{arm}-{x}" for x in steps[:len(checks)]]:
        raise ValueError("Selection history is incomplete")
    if history["stale"]<3 and len(checks)!=len(steps):
        raise ValueError("Training has not reached a stopping point")
    best=history["best"]
    name=best["name"]
    if not best["qualifies"] or metrics(name)!=best:
        raise ValueError("Selection changed or failed guardrails")
    return name


def freeze_record():
    from benchmark_turbo import OPTIONS, MODELS
    name=selected()
    ck,card=verify_files(name)
    validation=load(ck/"conversion-check.json")
    if not validation["passed"] or validation["export"]!=card or validation["name"]!=name:
        raise ValueError("Offline conversion check required")
    design=load(ROOT/"design.json")
    if load(FROZEN)!=design["split"]:
        raise ValueError("Split definition changed")
    dev=summarize(("turbo",name),manifest("dev"),design["split"]["hashes"]["dev"])
    if metrics(name,dev)!=metrics(name):
        raise ValueError("Development score mismatch")
    base=Path("models/turbo")
    if sha(base/"model.bin")!=MODELS["turbo"][2]:
        raise ValueError("Stock checkpoint changed")
    config=load(ROOT.parent/f"{name}-dev-config.json")
    if config["options"]!=OPTIONS:
        raise ValueError("Decoding policy changed")
    scripts=Path("scripts")
    return dict(candidate=name,adapter=card,stock=list(MODELS["turbo"]),
                stock_config=sha(base/"config.json"),export_config=sha(ck/"ct2/config.json"),
                tokenizer=sha(ck/"ct2/tokenizer.json"),features=sha(ck/"ct2/preprocessor_config.json"),
                manifest=design["split"]["hashes"]["test"],index=sha(INDEX),
                archive=design["split"]["archive_sha256"],catalog_matches=False,
                scripts={p:sha(scripts/p) for p in ["score_asr.py","benchmark_turbo.py","compare_dev.py",
                         "report_turbo.py","final_eval.py","prepare_dev.py"]},
                settings=config,limits=LIMITS,regional=list(REGIONAL),taglish="unmeasured",
                references=design["split"]["references"],dev_wer=dev["candidate_minus_baseline"]["macro"])


def join_references(rows, index):
    if not rows or len(index)!=len(rows) or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Incomplete test index")
    result=[]
    for row in rows:
        src=index[row["id"]]
        ref=src["reference"]
        if (src["pcm_sha256"]!=row["pcm_sha256"] or not normalize(ref)
                or stable("prompt/"+normalize(ref))!=row["prompt_id"]):
            raise ValueError("Unmatched test reference")
        result.append(dict(row,reference=ref))
    return result


def test_rows(record):
    import pandas as pd
    path=FROZEN.parent/"test.jsonl"
    if load(LOCK)!=record or sha(path)!=record["manifest"]:
        raise ValueError("Test protocol mismatch")
    rows=read_lines(path)
    ids=[r["id"] for r in rows]
    df=pd.read_parquet(INDEX,columns=["id","pcm_sha256","reference"],filters=[("id","in",ids)])
    if not df["id"].is_unique:
        raise ValueError("Duplicate reference ID")
    return join_references(rows,df.set_index("id").to_dict("index"))


def acceptance(summary,name):
    changes=summary["candidate_minus_baseline"]
    m=changes["macro"]
    relative=-m["wer_delta"]/m["baseline_wer"]
    speed=summary[name]["runtime"]["speed"]/summary["turbo"]["runtime"]["speed"]
    return dict(regional=relative>=LIMITS["relative_wer"],fil=changes["fil"]["wer_delta"]<=LIMITS["fil"],
                eng=changes["eng"]["wer_delta"]<=LIMITS["eng"],speed=speed>=LIMITS["throughput_ratio"],
                taglish=None)


def score_locked():
    from benchmark_turbo import evaluate
    if not LOCK.is_file():
        raise ValueError("No frozen experiment")
    record=load(LOCK)
    if record!=freeze_record():
        raise ValueError("Candidate or protocol changed")
    name=record["candidate"]
    ck,card=verify_files(name)
    rows=test_rows(record)
    if (FINAL/"results.json").exists():
        print("Final result already recorded. Verifying saved predictions only.")
    else:
        evaluate(FINAL,"turbo","test",Path("models/turbo"),record["stock"],rows,record["manifest"])
        evaluate(FINAL,name,"test",ck/"ct2",(card["base"],card["adapter_sha256"],card["model_sha256"]),
                 rows,record["manifest"])
    report=summarize(("turbo",name),rows,record["manifest"],FINAL,"test")
    report["targets"]=acceptance(report,name)
    report["freeze_sha256"]=sha(LOCK)
    locked(FINAL/"results.json",report)
    print(report["candidate_minus_baseline"]["macro"],report["targets"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["freeze","score"])
    if parser.parse_args().action=="freeze":
        record=freeze_record()
        locked(LOCK,record)
        print("Frozen",record["candidate"],sha(LOCK))
    else:
        score_locked()
