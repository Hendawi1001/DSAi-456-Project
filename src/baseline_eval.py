"""Run baseline evaluation using unmodified openai/whisper-small on the held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.config_utils import load_config, resolve_path
from src.dataset_utils import extract_audio_array, get_or_create_splits, load_lecture_dataset
from src.transcriber import load_whisper_model, transcribe_batch


def run_inference_on_split(
    model_path_or_id: str,
    output_csv: Path,
    timing_json: Path,
    cfg: Dict[str, Any],
    limit: int | None = None,
    batch_size: int = 8,
    split_name: str = "test",
) -> pd.DataFrame:
    """Run Whisper inference on a split and save predictions + timing metadata."""
    ds = load_lecture_dataset(cfg)
    _, val_ds, test_ds, _ = get_or_create_splits(ds, cfg)
    target_ds = test_ds if split_name == "test" else val_ds

    if limit is not None and limit > 0:
        target_ds = target_ds.select(range(min(limit, len(target_ds))))

    model_cfg = cfg["model"]
    processor, model, device = load_whisper_model(
        model_path_or_id=model_path_or_id,
        base_model_id=model_cfg["baseline_id"],
    )

    audio_arrays: List[Any] = []
    references: List[str] = []
    durations: List[float] = []
    subjects: List[str] = []
    genders: List[str] = []
    snrs: List[Any] = []

    transcript_field = cfg["dataset"]["transcript_field"]
    audio_field = cfg["dataset"]["audio_field"]

    print(f"Preparing {len(target_ds)} {split_name} samples on device={device} ...")
    for item in target_ds:
        arr, _ = extract_audio_array(item[audio_field])
        audio_arrays.append(arr)
        references.append(str(item[transcript_field]).strip())
        durations.append(float(item.get("duration", len(arr) / 16000.0)))
        subjects.append(str(item.get("subject_id", "")))
        genders.append(str(item.get("gender", "")))
        snrs.append(item.get("snr", None))

    print(f"Transcribing with {model_path_or_id} (batch_size={batch_size}) ...")
    predictions, elapsed = transcribe_batch(
        audio_arrays=audio_arrays,
        processor=processor,
        model=model,
        device=device,
        sampling_rate=int(cfg["dataset"]["sampling_rate"]),
        language=model_cfg["language"],
        task=model_cfg["task"],
        num_beams=int(model_cfg["num_beams"]),
        max_new_tokens=int(model_cfg["max_new_tokens"]),
        batch_size=batch_size,
    )

    df = pd.DataFrame(
        {
            "index": list(range(len(references))),
            "subject_id": subjects,
            "gender": genders,
            "duration": durations,
            "snr": snrs,
            "reference": references,
            "prediction": predictions,
        }
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    total_audio_sec = float(sum(durations))
    timing = {
        "model": model_path_or_id,
        "split": split_name,
        "device": device,
        "num_samples": len(df),
        "total_audio_sec": round(total_audio_sec, 2),
        "inference_time_sec": round(elapsed, 2),
        "avg_sec_per_sample": round(elapsed / max(1, len(df)), 4),
        "real_time_factor": round(elapsed / max(1e-6, total_audio_sec), 4),
    }
    timing_json.parent.mkdir(parents=True, exist_ok=True)
    with open(timing_json, "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)

    print(f"Saved predictions to {output_csv}")
    print("Timing:", json.dumps(timing, indent=2))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Whisper-small baseline inference on test split.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit for quick pilot.")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    cfg = load_config(args.config)
    eval_dir = resolve_path(cfg["evaluation"]["results_dir"])
    run_inference_on_split(
        model_path_or_id=cfg["model"]["baseline_id"],
        output_csv=eval_dir / "baseline_predictions.csv",
        timing_json=eval_dir / "baseline_timing.json",
        cfg=cfg,
        limit=args.limit,
        batch_size=args.batch_size,
        split_name="test",
    )


if __name__ == "__main__":
    main()
