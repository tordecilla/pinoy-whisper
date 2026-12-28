# Fine-tuning Whisper Turbo on one Windows GPU

We used a GeForce RTX 5060 Ti with 16 GB of video memory, a Ryzen 7 5700X and 32 GB of RAM. Adding up 8,802 training steps gives **17 h 51 min**. The full run took **20 h 20 min** from launch to the final test report, including checkpoint saves, model conversions and evaluations. Data preparation, stock benchmarks and pilot runs came earlier. Peak PyTorch allocation was 8.57 GiB. With other desktop applications, total GPU memory in use reached 13.18 GiB.

These scripts document one experiment on the March 2026 Philippine Languages Database (PLD). They expect that release, the pinned model revisions and Windows GPU monitoring through NVML. The original training, evaluation and scoring scripts are accompanied by new setup helpers for archive checks and model preparation. Results on other hardware or library versions can differ. Some report templates include descriptions of the original run. Recheck their prose against your own metrics before quoting them.

## 1. Prepare an isolated environment

Start at the repository root. Use a clean working directory for each experiment. The archive and uncompressed tar alone occupy about 115 GB. Plan for additional disk space for models, indexes, checkpoints and conversions. Our trainer requires a BF16-capable NVIDIA GPU. Run these PowerShell commands one at a time and resolve any error before continuing.

```powershell
py -3.13 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements-training.txt
& $py -m pip check
& $py -m unittest discover -s tests
& $py -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())"
```

The last line should print the card name and `True`. The [command-line transcription example](README.md) only needs the inference setup.

## 2. Check the data source

Obtain your own authorized access through [Mozilla Data Collective](https://mozilladatacollective.com/datasets/cmmxhw46c00tqnw07xyr94zjk). Review the research, attribution, sharing and privacy terms there. Keep all data, manifests, audio, transcripts, speaker IDs and local outputs outside version control. Never put your API key in a notebook or an issue. The download tool reads `MDC_API_KEY` or a local ignored `.mdc-key` file.

```powershell
& $py scripts\download_pld.py
```

**The catalog checksum and the SHA-256 of the archive used here differ.** The downloader stops to flag this. Review the integrity report and confirm the file you are authorized to use before continuing. Matching the reference copy does not establish publisher authenticity.

| Check | SHA-256 or catalog value |
|---|---|
| Archive measured locally | `e8332eda8918fc5fed2b99dfa2e61c3a780263b08a78f2fd199df9b96ccd4181` |
| Catalog | `c49023b34d2b371b7c877132667121e0a8a9bdafedfb2e47cef6817e4af60e4d` |
| Tar after decompression | `7924f64dbd7b556f029c07d1862dbf7ea9f7bbe2bc321d3684fc1b8badfaaf5c` |

After independent review, the helper reads the archive again, validates the storage identity and gzip stream and records the tar digest required by the indexer. It accepts only the copy used for this experiment. If your source differs, prepare a separately documented experiment.

```powershell
$archive = "data\raw\up-dsp-philippine-languages-database-up-d2a7dbb0.tar.gz"
$reviewed = Read-Host "Enter the SHA-256 of the archive you reviewed"
& $py scripts\check_archive.py --reviewed-sha256 $reviewed
& $py scripts\inspect_pld.py $archive
& $py scripts\index_pld.py
& $py scripts\prepare_dev.py
```

We paired readings with the supplied sentences. Some spontaneous answers were labeled with the interviewer’s questions, so we excluded them. We removed duplicate audio and recordings outside the duration, reading rate and quality limits. We assigned speakers and normalized prompts separately to training, development and test. We discarded clips whose assignments disagreed. The manifests contained 93,878 training candidates, 1,500 development clips and 1,457 test clips. Preserve `data/splits/freeze.json` and leave the test set closed while selecting models.

## 3. Compare original models on development recordings

```powershell
& $py scripts\prepare_models.py download
& $py scripts\benchmark_turbo.py --model turbo
& $py scripts\benchmark_turbo.py --model large-v3
& $py scripts\compare_dev.py
& $py scripts\prepare_models.py roundtrip
& $py scripts\pilot_audit.py
```

The download helper fetches the public weights pinned in [benchmark_turbo.py](scripts/benchmark_turbo.py) and [pilot_data.py](scripts/pilot_data.py). The round-trip conversion starts with OpenAI’s unmodified Turbo and creates a separate FP16 CTranslate2 model. Confirm that the conversion reproduces the stock baseline on the development sample before interpreting fine-tuning effects. We saw zero normalized transcript differences and zero changes in language choice across 100 clips.

Turbo achieved 57.04% regional word error rate in 9 min 20 s. Large V3 achieved 57.69% in 19 min 33 s. We chose Turbo for its speed at similar accuracy.

## 4. Screen the training pool and compare sampling strategies

```powershell
& $py scripts\pilot_screen.py
& $py scripts\pilot_draws.py
& $py scripts\train_lora.py smoke
& $py scripts\pilot_export.py smoke 16
& $py scripts\run_pilots.py
```

We excluded eight more clips, leaving 93,870. The smoke test fits a small repeated sample. Each subsequent trial trains on 8,192 clips. Trial A sampled uniformly from the pool and scored 41.95% regional WER. Trial B increased the share of less represented languages and scored 40.15%. We used B’s strategy for full training. Sampling was proportional to the square root of the language count with a cap of four plays per clip per pass. The full run used 92,715 distinct clips across three passes.

## 5. Train, select and test

The command below goes all the way through final testing. Run it only when you have settled on the training and evaluation rules. If you are still experimenting, stay with development comparisons.

```powershell
& $py scripts\supervise_lora.py --run
```

- The trainer freezes the base. LoRA updates 3,276,800 parameters in the query and value projections of the encoder and decoder. It uses rank 16, alpha 32, dropout 0.05, BF16 autocast and fused AdamW with a peak learning rate of 0.0001.
- Each update usually combines 16 batches of two clips. Each of three passes has 2,934 updates. We saved progress every 64 steps and at evaluation boundaries. Inspect `data/runs/ft-v1/status.json` and `supervisor.log` in that folder if the process pauses. Rerun the same command after diagnosing the cause.
- We compared 12 checkpoints on development audio. Step 8,802 had the lowest regional WER among the versions that met our other criteria. We verified the merged export and froze the model choice and comparison settings in `data/runs/ft-v1/final/frozen.json`.
- The final comparison uses one pass per model on each test recording. Both systems use automatic language detection, FP16, beam size 5 and temperature zero. We disabled prompts, voice activity detection, timestamps and text from previous clips.
- [The scorer](scripts/score_asr.py) normalizes case, spacing and most punctuation while retaining distinctions such as accents. It counts substitutions, insertions and deletions within each language. The regional average gives each of eight languages the same weight. Filipino and English are reported separately. The comparison resamples speakers within each language 5,000 times with the same draw for both models.

Find aggregate results in `data/runs/ft-v1/final/results.json`. The [export script](scripts/pilot_export.py) writes Faster Whisper files under the selected checkpoint’s `ct2/` folder. The [verification script](scripts/verify_export.py) checks the conversion against the unmerged adapter on development recordings. Keep run directories and generated reports local. A new run should document its own settings, results and limitations.
