"""Local, single-instance supervisor for the post-pilot run. No network or publication."""
import argparse
from datetime import datetime
import os
import time

from pilot_data import ROOT, load, save
from run_pilots import call
from scale_lora import supervise
from final_eval import selected, LOCK, FINAL
from verify_export import checkpoint


def status(stage, **extra):
    stamp=datetime.now().astimezone().isoformat(timespec="seconds")
    print(stamp,stage,extra,flush=True)
    save(ROOT/"status.json",dict(stage=stage,at=stamp,pid=os.getpid(),**extra))


def after_pilots():
    files=[ROOT.parent/f"ft-v1-{key}-vs-turbo.json" for key in "ab"]
    files.append(ROOT.parent/"ft-v1-b-vs-ft-v1-a.json")
    if not all(p.is_file() for p in files):
        status("Waiting for the pilot comparisons")
        while not all(p.is_file() for p in files):
            progress=[ROOT/"b/progress.jsonl",ROOT.parent/"ft-v1-b-dev.jsonl",ROOT/"b/latest.json"]
            if time.time()-max(p.stat().st_mtime for p in progress if p.is_file())>900:
                raise TimeoutError("Pilot B has no progress in 15 minutes")
            time.sleep(15)
    for file in files:
        if load(file)["manifest"]!=load(ROOT/"design.json")["split"]["hashes"]["dev"]:
            raise ValueError("Unexpected pilot development split")


def run():
    after_pilots()
    if not LOCK.exists():
        status("Comparing pilots and training with development checks")
        call("report_ft.py")
        supervise()
        name=selected()
        status("Validating the selected export offline",candidate=name)
        call("verify_export.py",name)
        for model in ("turbo",name):
            status("Measuring development prompt diagnostics",model=model)
            call("dev_conditions.py",model)
        status("Freezing the candidate and protocol",candidate=name)
        call("final_eval.py","freeze")
    name=selected()
    if load(LOCK)["candidate"]!=name:
        raise ValueError("Final choice changed")
    status("Evaluating the locked comparison",candidate=name)
    call("final_eval.py","score")
    status("Writing the local reports",candidate=name)
    call("report_ft.py","--final")
    status("Complete",candidate=name,model=(checkpoint(name)/"ct2").as_posix(),
           targets=load(FINAL/"results.json")["targets"])


if __name__=="__main__":
    import msvcrt
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",action="store_true",required=True,
                     help="Run selection, training, offline validation and the one frozen comparison")
    cli.parse_args()
    with (ROOT/"supervisor.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run()
        except BaseException as exc:
            status("Paused",error=repr(exc))
            raise
