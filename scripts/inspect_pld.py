"""Read-only WAV/LOG inventory. A limited archive prefix is never a final audit."""

import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import wave


ENTRY = re.compile(r'(\S+\.wav|NOT_RECORDED)\s+"([^"]*)"\s+"(.*)"\s*', re.I)


def log_rows(raw):
    # splitlines() would break the U+2028 separators inside some quoted lists.
    for line in raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.strip()
        if not line or re.match(r"^\w+\s*=", line):
            continue
        match = ENTRY.fullmatch(line)
        if not match:
            yield "unparsed", None
            continue
        name, category, text = match.groups()
        if name.upper() == "NOT_RECORDED":
            yield "not_recorded", None
        elif not text.strip():
            yield "empty_label", name
        elif "spontaneous" in category.lower():
            yield "spontaneous", name
        else:
            yield "other_label", name


def inspect(path, limit=None):
    if path.suffix == ".part" and not limit:
        raise ValueError("Specify --logs for a provisional sample of an incomplete archive")
    counts = defaultdict(Counter)
    audio, labels = defaultdict(Counter), defaultdict(Counter)
    formats = defaultdict(Counter)
    speakers = defaultdict(set)
    unsafe_paths = non_regular = 0
    log_count = 0
    with tarfile.open(path, "r|gz", bufsize=1024 * 1024, stream=True) as archive:
        for member in archive:
            item = PurePosixPath(member.name)
            if item.is_absolute() or ".." in item.parts or "\\" in member.name or ":" in member.name:
                unsafe_paths += 1
            if not member.isfile():
                non_regular += int(not member.isdir())
                continue
            lang = item.parts[1] if len(item.parts) >= 4 else "unknown"
            stats = counts[lang]
            if item.suffix.lower() == ".wav":
                speakers[lang].add(item.parent.name)
                audio[lang][str(item).casefold()] += 1
                stats["wavs"] += 1
                # The WAV reader only needs the header. Leave audio bytes in the stream.
                prefix = archive.extractfile(member).read(65536)
                try:
                    with wave.open(io.BytesIO(prefix)) as data:
                        rate = data.getframerate()
                        key = f"{rate}Hz_{data.getsampwidth()*8}bit_{data.getnchannels()}ch"
                        formats[lang][key] += 1
                        duration = data.getnframes() / rate
                        stats["seconds"] += duration
                        stats["longer_than_30s"] += int(duration > 30)
                        stats["empty_audio"] += int(not data.getnframes())
                except (wave.Error, EOFError, ZeroDivisionError):
                    stats["unreadable_header"] += 1
            elif item.suffix.lower() == ".log":
                stats["logs"] += 1
                log_count += 1
                if log_count % 100 == 0:
                    print(f"Read {log_count} LOGs through {lang}", file=sys.stderr, flush=True)
                try:
                    for kind, name in log_rows(archive.extractfile(member).read()):
                        stats[kind] += 1
                        if name:
                            labels[lang][str(item.parent / name).casefold()] += 1
                except UnicodeDecodeError:
                    stats["encoding_error"] += 1
                if limit and log_count >= limit:
                    break
            else:
                stats["other_files"] += 1
    for lang, stats in counts.items():
        wav, log = audio[lang], labels[lang]
        stats["wav_parent_folders"] = len(speakers[lang])
        stats["matched_paths"] = len(wav.keys() & log.keys())
        stats["wav_without_log_entry"] = len(wav.keys() - log.keys())
        stats["log_entry_without_wav"] = len(log.keys() - wav.keys())
        stats["duplicate_wav_paths"] = wav.total() - len(wav)
        stats["duplicate_log_keys"] = log.total() - len(log)
        stats["seconds"] = round(stats["seconds"], 3)
    return {"provisional": bool(limit), "unsafe_paths": unsafe_paths, "non_regular": non_regular,
            "languages": dict(counts), "formats": dict(formats)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--logs", type=int, help="Stop after this many LOGs for a provisional sample")
    args = parser.parse_args()
    if args.logs is not None and args.logs <= 0:
        parser.error("--logs must be positive")
    print(json.dumps(inspect(args.archive, args.logs), indent=2))
