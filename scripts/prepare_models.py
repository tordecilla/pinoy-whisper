"""Fetch only the pinned public model files or convert the unmodified Turbo base offline."""
import argparse
from pathlib import Path

CT2_FILES = ["model.bin", "config.json", "tokenizer.json", "preprocessor_config.json", "vocabulary.json"]


def download():
    # Import the client before offline-only training helpers.
    from huggingface_hub import snapshot_download
    from huggingface_hub import constants
    if constants.HF_HUB_OFFLINE:
        raise RuntimeError("Use a connected session for download, then work offline.")
    from benchmark_turbo import MODELS, digest
    from pilot_data import BASE, BASE_SHA, REV
    for name, (repo, rev, expected) in MODELS.items():
        folder = Path("models") / name
        snapshot_download(repo, revision=rev, local_dir=folder, allow_patterns=CT2_FILES, token=False)
        if digest(folder / "model.bin") != expected:
            raise ValueError(f"Unexpected weights for {name}")
    snapshot_download("openai/whisper-large-v3-turbo", revision=REV, local_dir=BASE, token=False,
                      allow_patterns=["*.json", "merges.txt", "model.safetensors"],
                      ignore_patterns=["*/*"])
    if digest(BASE / "model.safetensors") != BASE_SHA:
        raise ValueError("Unexpected Turbo base")


def roundtrip():
    from pilot_data import BASE, BASE_SHA, sha
    import torch
    from ctranslate2.converters import TransformersConverter
    if sha(BASE / "model.safetensors") != BASE_SHA:
        raise ValueError("Unexpected Turbo base")
    torch.set_num_threads(4)
    converter = TransformersConverter(str(BASE), copy_files=["tokenizer.json", "preprocessor_config.json"])
    converter.convert("models/turbo-roundtrip", quantization="float16")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("download", "roundtrip"))
    args = cli.parse_args()
    (download if args.action == "download" else roundtrip)()
