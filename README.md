# Pinoy Whisper Turbo

[**Get the model on Hugging Face**](https://huggingface.co/jaemark/pinoy-whisper-turbo) · [Model files](https://huggingface.co/jaemark/pinoy-whisper-turbo/tree/main) · [Accuracy by language](https://huggingface.co/jaemark/pinoy-whisper-turbo#how-well-did-pinoy-whisper-transcribe-each-language)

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

Download these five files from [Hugging Face](https://huggingface.co/jaemark/pinoy-whisper-turbo/tree/main) and put them together in a folder called `pinoy-whisper-turbo`.

- `model.bin`
- `config.json`
- `tokenizer.json`
- `preprocessor_config.json`
- `vocabulary.json`

Pass that folder to Faster Whisper in place of the Hugging Face model ID.

```python
model = WhisperModel("./pinoy-whisper-turbo", device="cpu", compute_type="int8", local_files_only=True)
```

Or use the command line with `--model`. This reads the files directly without contacting Hugging Face.

```sh
python scripts/transcribe.py recording.wav --model ./pinoy-whisper-turbo --output offline.txt
```

## How accurate is it?

On short recordings of people reading aloud, Pinoy Whisper averaged **25 word errors per 100 words** across eight regional languages, down from **56** for the original Turbo. Both models used automatic language detection and CUDA FP16. The test used different speakers and sentences from those used for training.

See the [model card](https://huggingface.co/jaemark/pinoy-whisper-turbo) for per-language results, test settings and examples from regional news. For the experiment scripts and Windows CUDA training setup, see [how we trained and evaluated the model](TRAINING.md).

## Credits

We thank the speakers who contributed to the [Philippine Languages Database](https://mozilladatacollective.com/datasets/cmmxhw46c00tqnw07xyr94zjk) and the Digital Signal Processing Laboratory of the Electrical and Electronics Engineering Institute at UP Diliman. The team built the database under the ISIP program. [Rhandley D. Cajote, Rowena Cristina L. Guevara, Michael Gringo Angelo R. Bayona and Crisron Rudolf G. Lucas](https://aclanthology.org/2024.sigul-1.32.pdf) describe the collection. See the [bibliography](references.bib) for the database paper, related IEEE publications, Whisper and LoRA.

We used OpenAI Codex to coordinate data checks, script development, training supervision, evaluation, export verification and documentation. Training and inference ran on a local GPU.
