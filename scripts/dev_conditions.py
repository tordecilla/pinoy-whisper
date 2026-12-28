"""Development diagnostics only. No scored clip provides a prompt or language label."""
import argparse
from pathlib import Path
from pilot_data import ROOT, TAR, balanced_slice, manifest, read_lines, save, sha, load
from verify_export import verify_files
from score_asr import score

CONDITIONS={"auto":{},"tl":{"language":"tl"},"en":{"language":"en"},
            "prompt":{"initial_prompt":"Transkripsiyon."}}


def run(name):
    from benchmark_turbo import OPTIONS, MODELS, WhisperModel, decode
    out=ROOT/"diagnostics"/(name+".json")
    model_dir=Path("models/turbo") if name=="turbo" else verify_files(name)[0]/"ct2"
    config=load(ROOT.parent/(name+"-dev-config.json"))
    if sha(model_dir/"model.bin")!=config["sha256"] or config["options"]!=OPTIONS:
        raise ValueError("Development settings changed")
    if name=="turbo" and config["sha256"]!=MODELS[name][2]:
        raise ValueError("Stock model changed")
    if out.exists() and load(out)["config"]==config and load(out)["conditions"]==CONDITIONS:
        return
    dev=balanced_slice(manifest("dev"),10)
    previous={r["id"]:r for r in read_lines(ROOT.parent/(name+"-dev.jsonl"))}
    model=WhisperModel(str(model_dir),device="cuda",compute_type="float16",local_files_only=True)
    summaries={}
    for key,extra in CONDITIONS.items():
        rows=[]
        with TAR.open("rb") as src:
            for row in dev:
                if key=="auto":
                    rows.append(previous[row["id"]])
                    continue
                segments,info=model.transcribe(decode(src,row),**(OPTIONS|extra))
                rows.append(dict(id=row["id"],language=row["language"],reference=row["reference"],
                                 hypothesis="".join(s.text for s in segments).strip(),detected=info.language))
        save(out.parent/(name+"-"+key+".json"),rows)
        summaries[key]=score(rows)
        print(name,key,summaries[key]["macro_wer"],flush=True)
    save(out,dict(config=config,conditions=CONDITIONS,scores=summaries))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("model")
    run(cli.parse_args().model)
