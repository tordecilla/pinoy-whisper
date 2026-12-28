"""Transcribe audio with Pinoy Whisper Turbo on CPU or an NVIDIA GPU."""
import argparse
from importlib.util import find_spec
from pathlib import Path
import sys

MODEL_ID = "jaemark/pinoy-whisper-turbo"
REQUIRED = {"model.bin", "config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"}


def load_model(folder, device):
    if device == "cuda" and sys.platform == "win32" and find_spec("torch") is not None:
        import torch  # Preload the CUDA DLLs if supplied by a Windows PyTorch installation.
    from faster_whisper import WhisperModel

    return WhisperModel(
        MODEL_ID if folder is None else str(folder.resolve()),
        device=device,
        compute_type="float16" if device == "cuda" else "int8",
        local_files_only=folder is not None,
    )


def transcribe(model, audio, language):
    segments, _ = model.transcribe(
        str(audio), task="transcribe", language=None if language == "auto" else language,
        beam_size=5, temperature=0.0, vad_filter=False, condition_on_previous_text=False,
        word_timestamps=False, without_timestamps=True, initial_prompt=None,
    )
    return "".join(s.text for s in segments).strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", type=Path,
                        help=f"Use a local folder containing model.bin. Defaults to {MODEL_ID} on Hugging Face.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                        help="Use CPU (default) or an NVIDIA GPU with CUDA.")
    parser.add_argument("--language", choices=["auto", "tl", "en"], default="auto")
    parser.add_argument("--output", type=Path, required=True, help="New UTF-8 text file")
    args = parser.parse_args(argv)
    if not args.audio.is_file():
        parser.error("Audio file does not exist.")
    if args.model is not None and not all((args.model / name).is_file() for name in REQUIRED):
        parser.error("Point --model at the Faster Whisper folder with model.bin and its four JSON files.")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new filename in an existing folder.")

    try:
        model = load_model(args.model, args.device)
        text = transcribe(model, args.audio, args.language)
    except (OSError, RuntimeError, ValueError) as error:
        hint = " Try --device cpu if CUDA libraries are unavailable." if args.device == "cuda" else ""
        raise SystemExit(f"Transcription failed. {error}.{hint}") from error
    if not text:
        raise SystemExit("No words returned. Listen to the clip and check the selected language.")
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
