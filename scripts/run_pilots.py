"""Run local Turbo pilots with checkpoints and a separate benchmark process per arm."""
import argparse
import subprocess
import sys
import time
from threading import Thread
from datetime import datetime
from pathlib import Path
from pilot_data import ROOT, load

RUN = Path("data/runs")


def call(script,*args):
    command=[sys.executable,"-B","-u",str(Path("scripts")/script),*args]
    # The trainer writes at least once per eight updates, inference every 100 clips.
    # Watch only the specific child launched here and preserve its last confirmed checkpoint.
    with (ROOT/"supervisor.log").open("a",encoding="utf8") as log:
        def event(line):
            print(line,flush=True)
            print(datetime.now().astimezone().isoformat(timespec="seconds"),line,file=log,flush=True)
        event("Starting "+" ".join(command[3:]))
        with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors="replace") as child:
            last=time.monotonic()
            def relay():
                nonlocal last
                for line in child.stdout:
                    last=time.monotonic()
                    event(line.rstrip())
            thread=Thread(target=relay,daemon=True)
            thread.start()
            try:
                while child.poll() is None:
                    if time.monotonic()-last>900:
                        event("Paused after 15 minutes without progress")
                        raise TimeoutError(script)
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if child.poll() is None:
                    child.terminate()
                thread.join(timeout=10)
            if child.returncode:
                event(f"{script} stopped with code {child.returncode}")
                raise subprocess.CalledProcessError(child.returncode,command)


def main(arms, micro, checkpointing):
    smoke=load(ROOT/"smoke/step-16/screen-scores.json")
    if smoke["after"]["macro_wer"]>=smoke["before"]["macro_wer"]:
        raise ValueError("Smoke test did not learn")
    if load(ROOT/"conversion.json")["differences"]:
        raise ValueError("Unmodified export needs full validation")
    for arm in arms:
        name=f"ft-v1-{arm}"
        opts=["--micro",str(micro)]
        if not checkpointing:
            opts.append("--no-checkpointing")
        call("train_lora.py",arm,*opts)
        ck=ROOT/arm/"step-256"
        for step in [64,128,192,256]:
            if not (ROOT/arm/f"step-{step}"/"screen-scores.json").exists():
                call("pilot_export.py",arm,str(step))
        call("benchmark_turbo.py","--model",name,"--candidate",str(ck/"ct2"))
        call("compare_dev.py","--candidate",name)
    if all((RUN/f"ft-v1-{k}-dev-scores.json").exists() for k in ("a","b")):
        call("compare_dev.py","--candidate","ft-v1-b","--baseline","ft-v1-a")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--arms", nargs="+", choices=("a","b"), default=["a","b"])
    cli.add_argument("--micro", type=int, default=2)
    cli.add_argument("--checkpointing",action="store_true")
    a=cli.parse_args()
    main(a.arms,a.micro,a.checkpointing)
