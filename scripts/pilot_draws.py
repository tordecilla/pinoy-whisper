"""Freeze training-only selections and compute exposure statistics."""
from collections import Counter, defaultdict
from pilot_data import ROOT, FROZEN, SEED, BASE_SHA, REV, manifest, sha, load, save, draws, text
from score_asr import normalize


def main():
    tokens=load(ROOT/"tokens.json")
    flags={**load(ROOT/"screened.json"), **load(ROOT/"exclusions.json")}
    rows=[r for r in manifest("train") if r["id"] not in flags]
    assert all(r["id"] in tokens for r in rows)
    audit={r["id"]:r for r in load(ROOT/"audit.json")}
    sample=defaultdict(list)
    for r in rows:
        if r["id"] in audit:
            sample[r["language"]].append(r)
    smoke=[]
    for lang,pool in sorted(sample.items()):
        pool.sort(key=lambda r:abs(audit[r["id"]]["cer"]-.14)+abs(r["seconds"]-5)*.01)
        smoke+=pool[:3]
    smoke += sample["bik"][3:4]+sample["fil"][3:4]
    assert len(smoke)==32 and len({r["id"] for r in smoke})==32
    result=dict(seed=SEED,base_sha256=BASE_SHA,revision=REV,split=load(FROZEN),
                exclusions=flags,tokens_sha=sha(ROOT/"tokens.json"),eligible=len(rows),draws={})
    for name,group in [("smoke",smoke),("profile",draws(rows,"a",512)),("a",draws(rows,"a")),("b",draws(rows,"b"))]:
        ids=[r["id"] for r in group]
        assert len(ids)==len(set(ids))
        target=ROOT/(name+"-draw.json")
        if target.exists() and ids!=load(target):
            raise ValueError("Refusing to change draw list")
        save(target,ids)
        dist={}
        for lang in sorted(sample):
            sub=[r for r in group if r["language"]==lang]
            dist[lang]=dict(clips=len(sub),speakers=Counter(r["speaker"] for r in sub),
                            seconds=sum(r["seconds"] for r in sub),target_tokens=sum(len(tokens[r["id"]]) for r in sub))
        result["draws"][name]=dict(hash=sha(target),mix=dist)
        print(name,len(ids),sum(r["seconds"] for r in group)/3600,Counter(r["language"] for r in group))
    save(ROOT/"design.json",result)


if __name__=="__main__":
    main()
