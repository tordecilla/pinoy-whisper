"""Score aligned, verified JSONL records from one ASR run and one split."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import unicodedata

from jiwer import process_characters, process_words


REGIONAL = ("bik", "ceb", "hil", "ilo", "pam", "pag", "tsg", "war")
CONTROLS = ("fil", "eng", "taglish")


def normalize(text):
    """Provisional v1. Keep internal apostrophes and hyphens, and decimal separators."""
    text = unicodedata.normalize("NFC", text).casefold().translate(
        str.maketrans({"’": "'", "‘": "'", "‐": "-", "‑": "-"})
    )
    result = []
    for i, char in enumerate(text):
        if unicodedata.category(char).startswith("P"):
            left, right = text[max(0, i-1):i], text[i+1:i+2]
            lexical = char in "'-" and left.isalnum() and right.isalnum()
            numeric = char in ".," and left.isdigit() and right.isdigit()
            if not (lexical or numeric):
                char = " "
        result.append(char)
    return " ".join("".join(result).split())


def measures(refs, hyps):
    words = process_words(refs, hyps)
    chars = process_characters(refs, hyps)
    return {
        "wer": words.wer,
        "cer": chars.cer,
        "reference_words": words.hits + words.substitutions + words.deletions,
        "reference_characters": chars.hits + chars.substitutions + chars.deletions,
        "substitutions": words.substitutions,
        "deletions": words.deletions,
        "insertions": words.insertions,
    }


def score(rows):
    groups = defaultdict(list)
    seen = set()
    for n, row in enumerate(rows, 1):
        fields = ("id", "language", "reference", "hypothesis")
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) for k in fields):
            raise ValueError(f"Row {n} requires string fields {fields}")
        uid = row["id"].strip()
        if not uid or uid in seen:
            raise ValueError(f"Empty or duplicate clip ID at row {n}")
        seen.add(uid)
        lang = row["language"].strip().lower()
        if lang not in REGIONAL + CONTROLS:
            raise ValueError(f"Unknown language at row {n}")
        ref, hyp = row["reference"], row["hypothesis"]
        if not normalize(ref):
            raise ValueError(f"No reference words at row {n}")
        groups[lang].append((ref, hyp))
    if not groups:
        raise ValueError("No records")
    results = {}
    for lang, pairs in sorted(groups.items()):
        refs, hyps = zip(*pairs)
        results[lang] = {
            "clips": len(pairs),
            "raw": measures(list(refs), list(hyps)),
            "normalized": measures(list(map(normalize, refs)), list(map(normalize, hyps))),
        }
    missing = [lang for lang in REGIONAL if lang not in results]
    macro = None if missing else statistics.mean(results[k]["normalized"]["wer"] for k in REGIONAL)
    return {"normalizer": "v1", "languages": results, "missing_regional": missing, "macro_wer": macro}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    with args.records.open(encoding="utf-8-sig") as stream:
        print(json.dumps(score(json.loads(line) for line in stream), indent=2))
