"""Train from a fresh base with the selected sampler and evaluate in separate processes."""
import argparse
from collections import Counter
from pathlib import Path
from pilot_data import ROOT, SEED, load, save, manifest, sha, draws, full_pass
from run_pilots import call
from score_asr import REGIONAL

RUN=Path("data/runs")


def plan(arm):
    sampler=arm[-1]
    design=load(ROOT/"design.json")
    pool=[r for r in manifest("train") if r["id"] not in design["exclusions"]]
    tokens=load(ROOT/"tokens.json")
    if len(pool)!=design["eligible"] or sha(ROOT/"tokens.json")!=design["tokens_sha"]:
        raise ValueError("Pilot training pool changed")
    ids=[]
    exposure=[]
    repeat=arm.startswith("repeat-")
    for epoch in range(1 if repeat else 3):
        group=draws(pool,sampler,seed=SEED+1) if repeat else full_pass(pool,sampler,SEED+epoch)
        keys=[r["id"] for r in group]
        ids.extend(keys)
        targets=Counter()
        for r in group:
            targets[r["language"]]+=len(tokens[r["id"]])
        exposure.append(dict(seconds=sum(r["seconds"] for r in group),unique=len(set(keys)),target_tokens=targets,
                             max_repeats=max(Counter(keys).values()),mix=Counter(r["language"] for r in group),
                             speakers=Counter(r["speaker"] for r in group)))
    path=ROOT/(arm+"-draw.json")
    if path.exists() and load(path)!=ids:
        raise ValueError("Training selection changed")
    save(path,ids)
    n=len(group)
    steps=(n+31)//32
    checks=[steps] if repeat else [i*steps+round(j*steps/4) for i in range(3) for j in range(1,5)]
    details=dict(hash=sha(path),checks=checks,exposure=exposure,clips_per_pass=n,updates_per_pass=steps)
    save(ROOT/(arm+"-plan.json"),details)
    return details


def metrics(name, p=None):
    if p is None:
        p=load(RUN/(name+"-vs-turbo.json"))
    delta=p["candidate_minus_baseline"]
    scores=delta["macro"]
    ratio=p[name]["runtime"]["speed"]/p["turbo"]["runtime"]["speed"]
    good=(delta["fil"]["wer_delta"]<=.01 and delta["eng"]["wer_delta"]<=.02 and ratio>=.90
          and max(delta[lang]["wer_delta"] for lang in REGIONAL)<=.02)
    improvement=-scores["wer_delta"]/scores["baseline_wer"]
    return dict(name=name,wer=scores["candidate_wer"],improvement=improvement,
                speed_ratio=ratio,fil_delta=delta["fil"]["wer_delta"],eng_delta=delta["eng"]["wer_delta"],
                qualifies=good and scores["wer_delta"]<0,measured_targets_met=good and improvement>=.20)


def choose(pilots, interval, repeat=None):
    """Decide using development only. Require a second seed if both qualify and overlap."""
    eligible=[k for k in pilots if pilots[k]["qualifies"]]
    if not eligible:
        raise ValueError("No qualifying pilot")
    best=min(eligible,key=lambda k:pilots[k]["wer"])
    close=len(eligible)>1 and interval[0]<=0<=interval[1]
    if close:
        if repeat is None:
            return "repeat-"+best
        if repeat["name"]!=f"ft-v1-repeat-{best}-256":
            raise ValueError("Unexpected repeat")
        other=next(k for k in eligible if k!=best)
        if not repeat["qualifies"] or (repeat["wer"]+pilots[best]["wer"])/2 > pilots[other]["wer"]:
            best=other
    return "full-"+best


def supervise():
    pilots={arm:metrics("ft-v1-"+arm) for arm in ("a","b")}
    paired=load(RUN/"ft-v1-b-vs-ft-v1-a.json")
    comparison=paired["candidate_minus_baseline"]["macro"]
    if [comparison[k+"_wer"] for k in ("baseline","candidate")] != [p["wer"] for p in pilots.values()]:
        raise ValueError("Paired results disagree with stock comparisons")
    interval=comparison["wer_interval"]
    arm=choose(pilots,interval)
    repeat=None
    if arm.startswith("repeat-"):
        run(arm)
        repeat=metrics("ft-v1-"+arm+"-256")
        arm=choose(pilots,interval,repeat)
    choice=dict(pilots=pilots,interval=interval,repeat=repeat,arm=arm)
    path=ROOT/"pilot-selection.json"
    if path.exists() and load(path)!=choice:
        raise ValueError("Pilot selection has changed")
    save(path,choice)
    print("Selected",arm,flush=True)
    call("report_ft.py")
    run(arm)


def run(arm):
    info=plan(arm)
    print(arm,info["checks"],flush=True)
    prior=metrics("ft-v1-"+arm[-1])
    if not prior["qualifies"]:
        raise ValueError("Sampler pilot did not qualify")
    best=prior
    choice=ROOT/"pilot-selection.json"
    if arm.startswith("full-") and choice.exists():
        decision=load(choice)
        repeat=decision["repeat"]
        if decision["arm"]!=arm:
            raise ValueError("Wrong sampler")
        if (repeat and repeat["name"]==f"ft-v1-repeat-{arm[-1]}-256"
                and repeat["qualifies"] and repeat["wer"]<best["wer"]):
            best=repeat
    stale=0
    history=[]
    for step in info["checks"]:
        name=f"ft-v1-{arm}-{step}"
        ck=ROOT/arm/f"step-{step}"
        if not (RUN/(name+"-vs-turbo.json")).exists():
            call("train_lora.py",arm,"--until",str(step),"--no-checkpointing")
            call("pilot_export.py",arm,str(step),"--export-only")
            call("benchmark_turbo.py","--model",name,"--candidate",str(ck/"ct2"))
            call("compare_dev.py","--candidate",name)
        current=metrics(name)
        history.append(current)
        if current["qualifies"] and current["wer"]<best["wer"]:
            best=current
            stale=0
        else:
            stale+=1
        done=stale>=3 or step==info["checks"][-1]
        save(ROOT/arm/"selection.json",dict(best=best,checks=history,stale=stale,complete=done))
        print("CHECK",current,"BEST",best["name"],"STALE",stale,flush=True)
        if stale>=3:
            break


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["full-a","full-b","repeat-a","repeat-b","auto"])
    p.add_argument("--plan-only",action="store_true")
    args=p.parse_args()
    if args.arm=="auto":
        if args.plan_only:
            p.error("Choose a sampler to generate a plan")
        supervise()
    elif args.plan_only:
        data=plan(args.arm)
        print(data["checks"],[(e["unique"],e["max_repeats"]) for e in data["exposure"]])
    else:
        run(args.arm)
