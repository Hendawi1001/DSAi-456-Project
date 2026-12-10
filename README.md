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

1. **Dataset Audit & Splits (`reem`)**
   Audits `ismaeeelxd/Egyptian-Arabic-Lectures`, verifies audio durations/SNR/subjects, builds a deterministic source-aware train/validation split from `train` (preserving `test` untouched), and creates `outputs/data/test_technical_terms.json`.
   ```powershell
   python -m src.data_audit
   ```

2. **Baseline Evaluation (`tasneem`)**
   Runs unmodified `openai/whisper-small` directly via `model.generate` (fixing the notebook pilot's `chunk_length_s` pipeline warning) on the held-out `test` split.
   ```powershell
   python -m src.baseline_eval
   ```

3. **Fine-Tuning (`Abdalrahman`)**
   Fine-tunes `openai/whisper-small` using LoRA/PEFT (`fp16` + gradient checkpointing, fitting in 4 GB VRAM on RTX 3050 or Colab T4). Pass `--no-lora` for full fine-tuning on larger GPUs.
   ```powershell
   python -m src.train_whisper
   ```

4. **Quantitative Evaluation, Error Analysis & Plots (`Abdalrahman`)**
   Computes WER (`(S+D+I)/N * 100%`), CER, English technical-term recall, inference time, relative WER reduction (vs. the 5% proposal target), subgroup analysis, and comparison figures in `outputs/figures/`.
   ```powershell
   python -m src.evaluate --run-finetuned
   ```

5. **Interactive Demo (`tasneem&reem`)**
   Launches the Gradio web app to transcribe lecture audio (including long lectures), compare Baseline vs. Fine-Tuned outputs, extract English technical terms, and search keywords in the transcript.
   ```powershell
   python app.py
   ```

### Run the Prebuilt Image (Docker Hub)

The submitted image is published on Docker Hub as a **private** repository:

- Repository: `<your-dockerhub-user>/dsai456-2627-asr-vocal-vectors`
- Tag: `final`

```bash
docker pull <your-dockerhub-user>/dsai456-2627-asr-vocal-vectors:final
docker run --rm -p 7860:7860 <your-dockerhub-user>/dsai456-2627-asr-vocal-vectors:final
```

Then open `http://localhost:7860` in your browser.

On startup the container re-runs the held-out test-set evaluation from the saved
model predictions (offline, deterministic, a few seconds — no training, no GPU),
then launches the Gradio demo. The **Evaluation Results & Error Analysis** tab shows
the WER/CER comparison, technical-term recall, inference time, training curves,
error breakdown, and sample predictions.

### Build Locally (optional)

```bash
docker build -t dsai456-2627-asr-vocal-vectors:final .
docker run --rm -p 7860:7860 dsai456-2627-asr-vocal-vectors:final
```

## Documented Text Normalization Rules (`src/normalization.py`)

- **Light Normalization:** Unicode NFKC, strip Arabic diacritics (tashkeel) and tatweel (`ـ`), separate attached Arabic-Latin boundaries (e.g., `الbasic` -> `ال basic`), lowercase English words, strip punctuation, collapse whitespace.
- **Standard Arabic Normalization (Primary ASR Eval):** Applies light normalization + Alef unification (`أ`, `إ`, `آ`, `ٱ` -> `ا`), Teh Marbuta (`ة` -> `ه`), and Alef Maksura (`ى` -> `ي`).
