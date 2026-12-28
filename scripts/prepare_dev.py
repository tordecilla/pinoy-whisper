"""Build the v1 prompt- and speaker-disjoint PLD read-sentence benchmark."""
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from score_asr import REGIONAL

SEED = "pld-read-v1"
DEST = Path("data/splits")
EXPECTED = set(REGIONAL) | {"fil", "eng"}
PREFIX = dict(bik="bcl|bik",ceb="ceb",eng="eng",fil="tgl|fil",hil="hil",
              ilo="ilo",pam="pam|kap",pag="pag|pan",tsg="tsg|tau",war="war")


def stable(value):
    return hashlib.sha256((SEED + "/" + value).encode()).hexdigest()


def prompt_split(digest):
    bucket = int(digest[:8], 16) % 10
    return {0: "dev", 1: "test"}.get(bucket, "train")


def read_sentence(lang, source):
    source=source.strip().casefold()
    return bool(re.match(f"^(?:{PREFIX[lang]})",source) and
                re.search(r"utt|educ|litera|medical|news|tour|_lit_|_med_|engsen",source)
                and not re.search(r"spo|_iso|random|questionnaire",source))


def prepare():
    df=pd.read_parquet("data/derived/index.parquet")
    df=df[df.language.isin(EXPECTED)].copy()
    filt=df[["language","source"]].drop_duplicates()
    sources={(lang,src) for lang,src in filt.itertuples(index=False,name=None) if read_sentence(lang,src)}
    df=df[[x in sources for x in zip(df.language,df.source)]].copy()
    words=df.prompt.str.split().str.len()
    df=df[(~df.duplicate_pcm)&(df.peak>100)&df.seconds.between(.5,30)&words.between(2,90)
          &(words/df.seconds).between(.25,6)&df.speaker.str.fullmatch(r"\d{4}")].copy()
    if set(df.language)!=EXPECTED:
        raise ValueError(f"Missing {EXPECTED-set(df.language)}")
    byspeaker=df.groupby("speaker").language.nunique()
    # Unknown ID scope across languages. Remove any collisions rather than split a speaker.
    df=df[df.speaker.isin(byspeaker[byspeaker==1].index)].copy()
    assignment={}
    for lang, group in df.groupby("language"):
        speakers=sorted(set(group.speaker),key=lambda s: stable("speaker/"+s))
        ndev=max(2,round(len(speakers)*.10))
        ntest=max(3,round(len(speakers)*.10))
        if len(speakers)<=ndev+ntest:
            raise ValueError(f"Too few speakers in {lang}")
        for i,s in enumerate(speakers):
            assignment[s]="dev" if i<ndev else "test" if i<ndev+ntest else "train"
    df["speaker_split"]=df.speaker.map(assignment)
    df["prompt_id"]=df.prompt.map(lambda s:stable("prompt/"+s))
    df["prompt_split"]=df.prompt_id.map(prompt_split)
    pieces={k:df[(df.speaker_split==k)&(df.prompt_split==k)].sort_values("id")
            for k in ("train","dev","test")}
    for k,part in pieces.items():
        if set(part.language)!=EXPECTED:
            raise ValueError(f"Incomplete split {k}")
        if not part.id.is_unique:
            raise ValueError(f"Duplicate IDs in {k}")
        for other in pieces:
            if k>=other: continue
            for col in ["id","speaker","pcm_sha256","prompt_id"]:
                if set(part[col]) & set(pieces[other][col]):
                    raise ValueError(f"Overlap on {col}")
    metadata=json.loads(next(Path("data/raw").glob("*.integrity.json")).read_text())
    freeze=dict(seed=SEED,archive_sha256=metadata["local_sha256"],
                catalog_sha256_match=metadata["catalog_matches_sha256"],
                uncompressed_tar_sha256=metadata["uncompressed_tar_sha256"],
                references="Corpus read prompts, automatically screened, not human-audited.",
                prompt_policy="Exact normalized text across all languages. No translation IDs available.",
                hashes={},coverage={},eligible=len(df),conflicts=int((df.speaker_split!=df.prompt_split).sum()))
    DEST.mkdir(exist_ok=True,parents=True)
    for k,part in pieces.items():
        columns=["id","language","speaker","source","offset","size","seconds","rate","pcm_sha256","prompt_id"]
        if k!="test":
            columns.append("reference")
        body=part[columns].to_json(orient="records",lines=True,force_ascii=False).encode("utf-8")
        path=DEST/(k+".jsonl")
        if path.exists() and path.read_bytes()!=body:
            raise ValueError(f"Refusing to replace existing {k} split")
        path.write_bytes(body)
        freeze["hashes"][k]=hashlib.sha256(body).hexdigest()
        stats=part.groupby("language").agg(clips=("id","size"),speakers=("speaker","nunique"),
                                           seconds=("seconds","sum"),prompts=("prompt_id","nunique"))
        freeze["coverage"][k]=json.loads(stats.to_json(orient="index"))
        print(k,len(part),"clips",len(part.speaker.unique()),"speakers")
        if k=="dev":print(stats)
    (DEST/"freeze.json").write_text(json.dumps(freeze,indent=2))


if __name__=="__main__":
    prepare()
