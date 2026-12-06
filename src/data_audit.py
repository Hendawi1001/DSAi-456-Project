"""Dataset audit, split verification, and fixed test technical-term annotation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config_utils import load_config, resolve_path
from src.dataset_utils import get_or_create_splits, load_lecture_dataset
from src.normalization import extract_english_terms, normalize_arabic_standard


def _summarize_split(df: pd.DataFrame, name: str) -> Dict[str, Any]:
    durations = df["duration"].dropna() if "duration" in df.columns else pd.Series([], dtype=float)
    snrs = df["snr"].dropna() if "snr" in df.columns else pd.Series([], dtype=float)
    speech_ratios = df["speech_ratio"].dropna() if "speech_ratio" in df.columns else pd.Series([], dtype=float)
    empty_transcripts = int((df["transcription"].fillna("").str.strip() == "").sum())
    over_30s = int((durations > 30.0).sum()) if len(durations) else 0

    return {
        "split": name,
        "num_examples": int(len(df)),
        "total_hours": round(float(durations.sum()) / 3600.0, 2) if len(durations) else 0.0,
        "duration_min_sec": round(float(durations.min()), 2) if len(durations) else 0.0,
        "duration_median_sec": round(float(durations.median()), 2) if len(durations) else 0.0,
        "duration_max_sec": round(float(durations.max()), 2) if len(durations) else 0.0,
        "over_30s_count": over_30s,
        "empty_transcripts": empty_transcripts,
        "snr_mean_db": round(float(snrs.mean()), 2) if len(snrs) else None,
        "snr_median_db": round(float(snrs.median()), 2) if len(snrs) else None,
        "speech_ratio_mean": round(float(speech_ratios.mean()), 3) if len(speech_ratios) else None,
        "unique_subjects": int(df["subject_id"].nunique()) if "subject_id" in df.columns else None,
        "gender_counts": df["gender"].value_counts().to_dict() if "gender" in df.columns else {},
    }


def _metadata_frame(split_ds) -> pd.DataFrame:
    cols = [c for c in split_ds.column_names if c != "audio"]
    return split_ds.select_columns(cols).to_pandas()


def run_audit(config_path: str | None = None, force_splits: bool = False) -> Dict[str, Any]:
    cfg = load_config(config_path)
    out_dir = resolve_path(cfg["project"]["output_dir"])
    data_dir = out_dir / "data"
    fig_dir = resolve_path(cfg["evaluation"]["figures_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {cfg['dataset']['id']} ...")
    ds = load_lecture_dataset(cfg)
    train_ds, val_ds, test_ds, split_meta = get_or_create_splits(ds, cfg, force_recreate=force_splits)

    train_df = _metadata_frame(train_ds)
    val_df = _metadata_frame(val_ds)
    test_df = _metadata_frame(test_ds)

    # Extract fixed English technical-term annotations for test set
    test_term_records: List[Dict[str, Any]] = []
    term_counter: Counter = Counter()
    utterances_with_terms = 0
    for idx, row in test_df.iterrows():
        ref = str(row["transcription"])
        terms = extract_english_terms(ref, include_phrases=False)
        if terms:
            utterances_with_terms += 1
        term_counter.update(terms)
        test_term_records.append(
            {
                "test_index": int(idx),
                "subject_id": str(row.get("subject_id", "")),
                "gender": str(row.get("gender", "")),
                "duration": float(row.get("duration", 0.0)),
                "snr": float(row.get("snr", 0.0)) if pd.notna(row.get("snr")) else None,
                "transcription": ref,
                "normalized_transcription": normalize_arabic_standard(ref),
                "english_terms": terms,
            }
        )

    tech_terms_path = resolve_path(cfg["evaluation"]["tech_terms_path"])
    tech_terms_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tech_terms_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_id": cfg["dataset"]["id"],
                "num_test_examples": len(test_term_records),
                "utterances_with_english_terms": utterances_with_terms,
                "total_english_term_occurrences": int(sum(term_counter.values())),
                "unique_english_terms": len(term_counter),
                "top_30_terms": term_counter.most_common(30),
                "test_samples": test_term_records,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Save transcript quality inspection CSV (first 30 test + 20 train samples)
    inspection_rows = []
    for split_name, df in [("train", train_df.head(20)), ("val", val_df.head(15)), ("test", test_df.head(30))]:
        for idx, row in df.iterrows():
            raw_text = str(row["transcription"])
            inspection_rows.append(
                {
                    "split": split_name,
                    "index": int(idx),
                    "subject_id": row.get("subject_id", ""),
                    "gender": row.get("gender", ""),
                    "duration": row.get("duration", ""),
                    "snr": row.get("snr", ""),
                    "raw_transcription": raw_text,
                    "normalized_transcription": normalize_arabic_standard(raw_text),
                    "english_terms": ", ".join(extract_english_terms(raw_text)),
                }
            )
    pd.DataFrame(inspection_rows).to_csv(
        data_dir / "transcript_quality_samples.csv", index=False, encoding="utf-8-sig"
    )

    summary = {
        "dataset_id": cfg["dataset"]["id"],
        "split_metadata": {k: v for k, v in split_meta.items() if k not in ("train_indices", "val_indices")},
        "splits": [
            _summarize_split(train_df, "train"),
            _summarize_split(val_df, "validation"),
            _summarize_split(test_df, "test"),
        ],
        "test_technical_terms_summary": {
            "utterances_with_english_terms": utterances_with_terms,
            "pct_utterances_with_english_terms": round(100.0 * utterances_with_terms / max(1, len(test_df)), 2),
            "total_occurrences": int(sum(term_counter.values())),
            "unique_terms": len(term_counter),
            "top_20_terms": term_counter.most_common(20),
        },
    }

    with open(data_dir / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Generate EDA figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    if "duration" in train_df.columns:
        axes[0].hist(train_df["duration"].dropna(), bins=30, alpha=0.7, label="Train", density=True)
        axes[0].hist(test_df["duration"].dropna(), bins=30, alpha=0.6, label="Test", density=True)
        axes[0].set_title("Clip Duration Distribution (s)")
        axes[0].set_xlabel("Duration (seconds)")
        axes[0].legend()

    if "snr" in train_df.columns:
        axes[1].hist(train_df["snr"].dropna(), bins=30, alpha=0.7, label="Train", density=True)
        axes[1].hist(test_df["snr"].dropna(), bins=30, alpha=0.6, label="Test", density=True)
        axes[1].set_title("Audio SNR Distribution (dB)")
        axes[1].set_xlabel("SNR (dB)")
        axes[1].legend()

    top_terms = term_counter.most_common(12)
    if top_terms:
        labels = [t[0] for t in reversed(top_terms)]
        counts = [t[1] for t in reversed(top_terms)]
        axes[2].barh(labels, counts, color="#2b6cb0")
        axes[2].set_title("Top English Technical Terms (Test)")
        axes[2].set_xlabel("Occurrences")

    plt.tight_layout()
    fig.savefig(fig_dir / "data_audit_distributions.png", dpi=160)
    plt.close(fig)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit Egyptian Arabic Lectures dataset.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--force-splits", action="store_true")
    args = parser.parse_args()
    run_audit(config_path=args.config, force_splits=args.force_splits)
