"""Immutable inputs for the initial local Turbo LoRA experiment."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import os
import random
import unicodedata

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true")
BASE = Path("models/turbo-hf")
BASE_SHA = "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1"
REV = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
ROOT = Path("data/runs/ft-v1")
TAR = Path("data/derived/pld.tar")
SEED = 20261227
FROZEN = Path("data/splits/freeze.json")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_scalar(value):
    # Bootstrap comparisons produce NumPy scalars, including numpy.bool_.
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported value {type(value).__name__}")


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=json_scalar), encoding="utf8")
    tmp.replace(p)


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def read_lines(p):
    with p.open(encoding="utf8") as f:
        return [json.loads(x) for x in f]


def manifest(split):
    if split not in ("train", "dev"):
        raise ValueError("Only train and dev are available to the pilot")
    p = FROZEN.parent / (split+".jsonl")
    if sha(p) != load(FROZEN)["hashes"][split]:
        raise ValueError("Manifest checksum mismatch")
    return read_lines(p)


def text(r):
    return " ".join(unicodedata.normalize("NFC", r["reference"]).split())


def balanced_slice(rows, count):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for r in rows:
        groups[r["language"]].append(r)
    selected = []
    for lang, pool in sorted(groups.items()):
        rng.shuffle(pool)
        speakers, sources, prompts = set(), set(), set()
        for _ in range(count):
            r = max(pool, key=lambda t: (t["prompt_id"] not in prompts,
                                        t["speaker"] not in speakers, t["source"] not in sources))
            selected.append(r)
            speakers.add(r["speaker"])
            sources.add(r["source"])
            prompts.add(r["prompt_id"])
            pool.remove(r)
    return selected


def quotas(counts, budget, max_repeats=1):
    weights = {k:n**0.5 for k,n in counts.items()}
    ideal = {k:budget*w/sum(weights.values()) for k,w in weights.items()}
    q = {k:int(t) for k,t in ideal.items()}
    for k in sorted(ideal, key=lambda k:q[k]-ideal[k])[:budget-sum(q.values())]:
        q[k] += 1
    if any(q[k]>counts[k]*max_repeats for k in q):
        raise ValueError("Not enough distinct examples")
    return q


def draws(rows, arm, budget=8192, seed=SEED):
    rng = random.Random(seed)
    if arm == "a":
        return rng.sample(rows, budget)
    if arm != "b":
        raise ValueError(arm)
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["language"]][r["speaker"]].append(r)
    counts = {k:sum(map(len,g.values())) for k,g in groups.items()}
    chosen = []
    for lang,n in quotas(counts,budget).items():
        g = groups[lang]
        for v in g.values():
            rng.shuffle(v)
        while n:
            keys = [k for k in g if g[k]]
            rng.shuffle(keys)
            for k in keys[:n]:
                chosen.append(g[k].pop())
                n -= 1
    rng.shuffle(chosen)
    return chosen


def full_pass(rows, arm, seed):
    """One shuffled pass or capped square-root allocation, cycling without replacement."""
    if arm=="a":
        return draws(rows,arm,len(rows),seed)
    if arm!="b":
        raise ValueError(arm)
    groups=defaultdict(list)
    for r in rows:
        groups[r["language"]].append(r)
    sizes={k:len(v) for k,v in groups.items()}
    rng=random.Random(seed)
    result=[]
    for lang,n in quotas(sizes,len(rows),max_repeats=4).items():
        while n:
            size=min(n,sizes[lang])
            result.extend(draws(groups[lang],"b",size,rng.getrandbits(32)))
            n-=size
    rng.shuffle(result)
    return result


def update_bounds(n, passes, micro):
    """Never fill a partial final update with data from the next pass."""
    if min(n, passes, micro) < 1 or n % passes or 32 % micro or (n // passes) % micro:
        raise ValueError("Training data and batch sizes do not align")
    size = n // passes
    return [(i, min(i + 32, stop)) for stop in range(size, n + 1, size)
            for i in range(stop - size, stop, 32)]


def restore_log(path, cursor):
    """Keep the confirmed prefix after a crash. Archive any unfinished tail."""
    if not path.exists():
        if cursor:
            raise ValueError("Resume log missing")
        return
    lines = path.read_bytes().splitlines(keepends=True)
    if [json.loads(line)["step"] for line in lines[:cursor]] != list(range(1, cursor+1)):
        raise ValueError("Resume log and checkpoint disagree")
    if len(lines) > cursor:
        with path.with_suffix(".interrupted.jsonl").open("ab") as f:
            f.writelines(lines[cursor:])
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(b"".join(lines[:cursor]))
        tmp.replace(path)
