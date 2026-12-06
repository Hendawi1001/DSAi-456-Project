# Evaluation Report — Egyptian Arabic Lecture ASR

Evaluated on **305** held-out test samples.

## Quantitative Comparison (Arabic-Normalized)

| Model | WER (%) | CER (%) | S / D / I / N | Tech-Term Recall (%) | Inference Time (s) |
|---|---:|---:|---|---:|---:|
| Baseline (`openai/whisper-small`) | 105.06 | 89.34 | 7740 / 13700 / 1764 / 22086 | 0.16 | 108.18 |
| Fine-Tuned (`whisper-small`) | 55.96 | 33.87 | 8725 / 1632 / 2003 / 22086 | 57.21 | 92.84 |

## Success Criterion Check
- **Relative WER reduction:** 46.74% (Target: >= 5.0%)
- **Target met:** YES
- **Technical-term recall gain:** +57.05 percentage points