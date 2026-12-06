# Improving Automatic Transcription of Egyptian Arabic University Lectures (DSAI 456)

End-to-end Automatic Speech Recognition (ASR) pipeline for Egyptian Arabic university lectures with English code-switching, based on `DSAI 456 Project Proposal.pdf` and `DSAI 456 Project Proposal_code.ipynb`.

## Project Structure

```text
.
├── app.py                              # Gradio demo: upload lecture audio, transcribe & search keywords
├── configs/
│   └── config.yaml                     # Dataset, model, LoRA fine-tuning, evaluation & demo settings
├── notebooks/
│   └── DSAI_456_Complete_Pipeline.ipynb # Reproducible Colab/local notebook implementing full pipeline
├── src/
│   ├── config_utils.py                 # YAML config & path helpers
│   ├── normalization.py                # Arabic/English normalization & technical-term scoring
│   ├── dataset_utils.py                # HF dataset loading, audio decoding & source-aware splits
│   ├── data_audit.py                   # Dataset audit, quality samples & fixed test term annotations
│   ├── transcriber.py                  # Whisper inference, long-form chunking & search highlighting
│   ├── baseline_eval.py                # Unmodified openai/whisper-small baseline evaluation
│   ├── train_whisper.py                # Fine-tuning openai/whisper-small (LoRA or full) with val WER
│   └── evaluate.py                     # WER, CER, S/D/I, tech-term accuracy, error analysis & plots
├── tests/
│   └── test_project.py                 # Unit tests for normalization, term scoring, and search
└── requirements.txt
```

## Setup

1. Create and activate virtual environment (or use Colab GPU):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu124
   pip install --no-cache-dir -r requirements.txt
   ```

2. Run unit tests:
   ```powershell
   pytest tests/test_project.py -v
   ```

## Reproducible Experiment Pipeline

1. **Dataset Audit & Splits (`Student 1`)**
   Audits `ismaeeelxd/Egyptian-Arabic-Lectures`, verifies audio durations/SNR/subjects, builds a deterministic source-aware train/validation split from `train` (preserving `test` untouched), and creates `outputs/data/test_technical_terms.json`.
   ```powershell
   python -m src.data_audit
   ```

2. **Baseline Evaluation (`Student 2`)**
   Runs unmodified `openai/whisper-small` directly via `model.generate` (fixing the notebook pilot's `chunk_length_s` pipeline warning) on the held-out `test` split.
   ```powershell
   python -m src.baseline_eval
   ```

3. **Fine-Tuning (`Student 2`)**
   Fine-tunes `openai/whisper-small` using LoRA/PEFT (`fp16` + gradient checkpointing, fitting in 4 GB VRAM on RTX 3050 or Colab T4). Pass `--no-lora` for full fine-tuning on larger GPUs.
   ```powershell
   python -m src.train_whisper
   ```

4. **Quantitative Evaluation, Error Analysis & Plots (`Student 3`)**
   Computes WER (`(S+D+I)/N * 100%`), CER, English technical-term recall, inference time, relative WER reduction (vs. the 5% proposal target), subgroup analysis, and comparison figures in `outputs/figures/`.
   ```powershell
   python -m src.evaluate --run-finetuned
   ```

5. **Interactive Demo (`Student 3`)**
   Launches the Gradio web app to transcribe lecture audio (including long lectures), compare Baseline vs. Fine-Tuned outputs, extract English technical terms, and search keywords in the transcript.
   ```powershell
   python app.py
   ```

## Docker Submission (Self-Contained, Zero Runtime Downloads)

The `Dockerfile` bundles all Python/system dependencies (`torch`, `transformers`, `peft`, `gradio`, `ffmpeg`, `libsndfile1`), pre-caches `openai/whisper-small`, copies the fine-tuned LoRA adapter (`outputs/models/whisper-small-egyptian-lectures/`), evaluation reports/plots, and sample lecture clips (`samples/`), and runs `pytest` during the build.

### Build & Run Locally
```bash
docker build -t dsai456-egyptian-lecture-asr:latest .
docker run --rm -p 7860:7860 dsai456-egyptian-lecture-asr:latest
```
Then open `http://localhost:7860` in your browser (or use `docker compose up`).

### Share with Instructor / Doctor
Option A — **Push to Docker Hub** (so the doctor pulls one pre-built image):
```bash
docker tag dsai456-egyptian-lecture-asr:latest <your-dockerhub-user>/dsai456-egyptian-lecture-asr:latest
docker push <your-dockerhub-user>/dsai456-egyptian-lecture-asr:latest
# Doctor runs:
docker run --rm -p 7860:7860 <your-dockerhub-user>/dsai456-egyptian-lecture-asr:latest
```
Option B — **Export offline `.tar` archive**:
```bash
docker save -o dsai456-asr-image.tar dsai456-egyptian-lecture-asr:latest
# Doctor loads and runs:
docker load -i dsai456-asr-image.tar
docker run --rm -p 7860:7860 dsai456-egyptian-lecture-asr:latest
```

## Documented Text Normalization Rules (`src/normalization.py`)

- **Light Normalization:** Unicode NFKC, strip Arabic diacritics (tashkeel) and tatweel (`ـ`), separate attached Arabic-Latin boundaries (e.g., `الbasic` -> `ال basic`), lowercase English words, strip punctuation, collapse whitespace.
- **Standard Arabic Normalization (Primary ASR Eval):** Applies light normalization + Alef unification (`أ`, `إ`, `آ`, `ٱ` -> `ا`), Teh Marbuta (`ة` -> `ه`), and Alef Maksura (`ى` -> `ي`).
