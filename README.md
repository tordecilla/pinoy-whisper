# Pinoy Whisper Turbo

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tordecilla/pinoy-whisper-workshop/blob/main/pinoy_whisper.ipynb)

**[Try Pinoy Whisper in your browser](https://colab.research.google.com/github/tordecilla/pinoy-whisper-workshop/blob/main/pinoy_whisper.ipynb).** Upload a recording and download a text transcript and timed subtitles. No local setup required. [Workshop guide](https://github.com/tordecilla/pinoy-whisper-workshop)

[**Get the model on Hugging Face**](https://huggingface.co/jaemark/pinoy-whisper-turbo) · [Model files](https://huggingface.co/jaemark/pinoy-whisper-turbo/tree/main) · [Accuracy by language](#accuracy-by-language)

Pinoy Whisper Turbo transcribes **Bikolano, Cebuano, Hiligaynon, Ilokano, Kapampangan, Pangasinan, Tausug, Waray-Waray, Filipino and English**. It’s a version of OpenAI’s Whisper Large V3 Turbo fine-tuned on Philippine speech.

**Already using Faster Whisper?** Replace `"turbo"` in your `WhisperModel` call with `"jaemark/pinoy-whisper-turbo"`. Keep your existing device and transcription settings.

## Transcribe your first recording

Install [Faster Whisper](https://github.com/SYSTRAN/faster-whisper) in your Python environment. Start with the CPU example on Windows, macOS or Linux. If your system uses `python3`, substitute it for `python` in the commands below.

```sh
python -m pip install faster-whisper==1.2.1
```

Save the following as `transcribe.py` next to your recording. Change `recording.wav` to your filename. WAV, MP3 and M4A are all fine.

```python
from pathlib import Path
from faster_whisper import WhisperModel

model = WhisperModel("jaemark/pinoy-whisper-turbo", device="cpu", compute_type="int8")
segments, info = model.transcribe(
    "recording.wav", language=None, task="transcribe", beam_size=5,
    temperature=0.0, condition_on_previous_text=False, without_timestamps=True,
)

text = "".join(segment.text for segment in segments).strip()
print(text)
Path("transcript.txt").write_text(text + "\n", encoding="utf-8")
```

Run `python transcribe.py`. The first run downloads about 1.6 GB of model files from Hugging Face. Later runs reuse the cached files. Your audio stays on your computer. The script prints the transcript and writes it to `transcript.txt`, replacing any previous file with that name.

## Use an NVIDIA GPU

If you already have a working CUDA setup, replace the `model =` line above with this one.

```python
model = WhisperModel("jaemark/pinoy-whisper-turbo", device="cuda", compute_type="float16")
```

For a new GPU setup on Windows or Linux, follow [Faster Whisper’s NVIDIA library instructions](https://github.com/SYSTRAN/faster-whisper#gpu). The GPU example uses CUDA 12, cuBLAS and cuDNN 9. On a Mac, use the CPU example.

## Use the command line

If you’ve downloaded this GitHub repository, you can skip writing a Python script. Install Faster Whisper as shown above and run one of these commands from the repository folder. Choose a new output filename each time.

```sh
python scripts/transcribe.py recording.wav --output transcript.txt
```

To use an NVIDIA GPU and the shared Philippine language setting, run the following command.

```sh
python scripts/transcribe.py interview.mp3 --device cuda --language tl --output interview.txt
```

## Choose the language

| Audio | Python | Command line |
|---|---|---|
| Let Whisper decide | `language=None` | `--language auto` (default) |
| Filipino or any of the eight regional languages | `language="tl"` | `--language tl` |
| English | `language="en"` | `--language en` |

Start with automatic detection. If it picks the wrong language, try `tl` on the same recording. We used this setting for all nine Philippine languages during training. A Cebuano recording can produce a Cebuano transcript even when Whisper reports `tl`. The setting doesn’t translate the speech into Tagalog.

## Get timestamps

To see where each passage starts and ends, use this in place of the transcription and output lines in the first example. Times are in seconds. Iterating over `segments` runs transcription and consumes the results once.

```python
segments, info = model.transcribe("recording.wav", language=None, without_timestamps=False)
for segment in segments:
    print(f"[{segment.start:.2f}–{segment.end:.2f}] {segment.text.strip()}")
```

Listen at each speaker change, especially when a short answer follows a long question. We’ve seen transcripts skip an entire reply and pick up the next speaker. If a passage is missing, transcribe that part separately. Check names, numbers and quotes against the recording.

## Work offline

Run this once while online to save the Faster Whisper model in `./pinoy-whisper-turbo`.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="jaemark/pinoy-whisper-turbo",
    local_dir="./pinoy-whisper-turbo",
    allow_patterns=["model.bin", "config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"],
)
```

When offline, replace `"jaemark/pinoy-whisper-turbo"` in your `WhisperModel` call with `"./pinoy-whisper-turbo"`.

## Accuracy by language

On short recordings of people reading aloud, Pinoy Whisper averaged **25 word errors per 100 words** across eight regional languages, down from **56** for the original Whisper Turbo. Kapampangan saw the biggest drop, from about 70 errors to 28 per 100 words.

We tested both models on the same 1,457 recordings from 100 people. We kept those speakers and sentences out of training and model selection. Both models used automatic language detection and CUDA FP16.

**Word error rate (WER)** counts words the model changed, missed or added per 100 words in the reference text. **Character error rate (CER)** counts the same mistakes one character at a time. Lower scores are better.

| Language | Clips | Speakers | Turbo WER | Pinoy WER | Turbo CER | Pinoy CER |
|---|---:|---:|---:|---:|---:|---:|
| Bikolano | 325 | 20 | 42.09% | 19.04% | 10.31% | 4.52% |
| Cebuano | 167 | 13 | 55.54% | 33.63% | 15.30% | 9.25% |
| Hiligaynon | 107 | 9 | 46.84% | 14.01% | 11.85% | 3.06% |
| Ilokano | 161 | 12 | 58.72% | 23.33% | 13.11% | 4.98% |
| Kapampangan | 243 | 17 | 70.49% | 27.51% | 19.36% | 6.96% |
| Pangasinan | 42 | 3 | 62.25% | 32.12% | 17.99% | 9.51% |
| Tausug | 42 | 3 | 60.86% | 31.80% | 15.89% | 6.26% |
| Waray-Waray | 95 | 7 | 54.85% | 19.70% | 12.82% | 5.28% |
| **Regional average** | **1,182** | **84** | **56.45%** | **25.14%** | **14.58%** | **6.23%** |
| Filipino | 217 | 13 | 12.75% | 8.63% | 5.28% | 2.50% |
| English | 58 | 3 | 6.22% | 4.91% | 3.04% | 2.16% |

The regional average gives each of the first eight languages equal weight. We scored Filipino and English separately. Only three speakers each contributed to the Pangasinan, Tausug and English tests, so their scores could change substantially with a different group of speakers.

See the [model card](https://huggingface.co/jaemark/pinoy-whisper-turbo) for how we scored the recordings and what happened on regional news. You can also [download the full results](https://huggingface.co/jaemark/pinoy-whisper-turbo/resolve/7bf3d32e3ff84a7df03855d3f4a961996e7db35c/evaluation.json) or read [how we trained and evaluated the model](TRAINING.md).

## Credits

We thank the speakers who contributed to the [Philippine Languages Database](https://mozilladatacollective.com/datasets/cmmxhw46c00tqnw07xyr94zjk) and the Digital Signal Processing Laboratory of the Electrical and Electronics Engineering Institute at UP Diliman. The team built the database under the ISIP program. [Rhandley D. Cajote, Rowena Cristina L. Guevara, Michael Gringo Angelo R. Bayona and Crisron Rudolf G. Lucas](https://aclanthology.org/2024.sigul-1.32.pdf) describe the collection. See the [bibliography](references.bib) for the database paper, related IEEE publications, Whisper and LoRA.

We used OpenAI Codex to coordinate data checks, script development, training supervision, evaluation, export verification and documentation. Training and inference ran on a local GPU.
