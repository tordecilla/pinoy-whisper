"""Index the local uncompressed PLD tar without writing individual recordings."""
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import wave

import numpy as np
import pandas as pd

from download_pld import ARCHIVE
from inspect_pld import ENTRY
from score_asr import normalize


DIR = Path("data/derived")
TAR = DIR / "pld.tar"
META = json.loads(ARCHIVE.with_suffix(".gz.integrity.json").read_text())


def unpack():
    DIR.mkdir(parents=True, exist_ok=True)
    if not TAR.exists():
        tmp = TAR.with_suffix(".tar.part")
        digest = hashlib.sha256()
        with gzip.open(ARCHIVE) as src, tmp.open("xb") as dest:
            while block := src.read(4194304):
                digest.update(block)
                dest.write(block)
        if digest.hexdigest() != META["uncompressed_tar_sha256"]:
            raise ValueError("Tar digest changed")
        tmp.rename(TAR)
    if TAR.stat().st_size != META["uncompressed_tar_bytes"]:
        raise ValueError("Unexpected tar size")


def index():
    unpack()
    labels, audio, errors = [], [], Counter()
    with TAR.open("rb",buffering=8*1024**2) as fp, tarfile.open(fileobj=fp, mode="r:", stream=True) as archive:
        for item in archive:
            path = PurePosixPath(item.name)
            suffix = path.suffix.lower()
            if not item.isfile() or suffix not in (".log", ".wav"):
                continue
            if len(path.parts) != 4 or path.parts[0] != "PLD" or item.size > 100_000_000:
                errors["unexpected_layout_or_size"] += 1
                continue
            lang, speaker = path.parts[1:3]
            fp.seek(item.offset_data)
            raw = fp.read(item.size)
            if suffix == ".log":
                try:
                    lines = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").split("\n")
                except UnicodeDecodeError:
                    errors["bad_log_encoding"] += 1
                    continue
                for line in lines:
                    match = ENTRY.fullmatch(line.strip())
                    if not match:
                        if ".wav" in line.lower():
                            errors["unparsed_wav_line"] += 1
                        continue
                    name, category, ref = match.groups()
                    if name.lower()=="not_recorded":
                        continue
                    if not name.casefold().startswith(path.stem.casefold()+"."):
                        errors["session_mismatch"] += 1
                        continue
                    labels.append((str(path.parent / name).casefold(), category, ref.strip(), normalize(ref)))
            else:
                try:
                    with wave.open(io.BytesIO(raw)) as w:
                        rate = w.getframerate()
                        if w.getnchannels()!=1 or w.getsampwidth()!=2 or rate not in (16000,44000,44100):
                            errors["format"] += 1
                            continue
                        frames = w.getnframes()
                        pcm = w.readframes(frames)
                except (EOFError, wave.Error):
                    errors["bad_wav"] += 1
                    continue
                if not frames or len(pcm) != frames*2:
                    errors["incomplete_wav"] += 1
                    continue
                samples = np.frombuffer(pcm, dtype="<i2")
                peak = max(int(samples.max()), -int(samples.min()))
                audio.append((str(path).casefold(), lang.lower(), speaker, item.offset_data, item.size,
                              frames/rate, hashlib.sha256(pcm).hexdigest(), peak,rate))
                if len(audio) % 50000 == 0:
                    print(len(audio), lang, flush=True)
    wavs = pd.DataFrame(audio, columns="id language speaker offset size seconds pcm_sha256 peak rate".split())
    logs = pd.DataFrame(labels, columns="id source reference prompt".split())
    wavs["duplicate_pcm"] = wavs.pcm_sha256.duplicated(keep=False)
    wavs = wavs.drop_duplicates("id",keep=False)
    logs = logs.drop_duplicates("id",keep=False)
    df = wavs.merge(logs, on="id", how="inner", validate="1:1")
    df.to_parquet(DIR/"index.parquet",index=False)
    print("Index exclusions", dict(errors))
    print(df.groupby("language").agg(clips=("id","size"),speakers=("speaker","nunique"),seconds=("seconds","sum"),duplicated=("duplicate_pcm","sum")))
    print("Folder IDs in more than one language", int((df.groupby("speaker").language.nunique()>1).sum()))


if __name__ == "__main__":
    index()
