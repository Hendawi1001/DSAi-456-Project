"""Dataset loading, audio decoding, and reproducible splitting utilities."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, Dataset, DatasetDict, load_dataset
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from src.config_utils import resolve_path


def extract_audio_array(audio_obj: Any, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Extract a 1D float32 numpy waveform and sampling rate from HF Audio outputs."""
    arr: np.ndarray | None = None
    sr: int | None = None

    if isinstance(audio_obj, dict):
        if "array" in audio_obj and audio_obj["array"] is not None:
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj["sampling_rate"])
        elif audio_obj.get("bytes") is not None:
            try:
                arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
            except Exception:
                arr, sr = librosa.load(io.BytesIO(audio_obj["bytes"]), sr=target_sr, mono=True)
        elif audio_obj.get("path"):
            try:
                arr, sr = sf.read(audio_obj["path"], dtype="float32")
            except Exception:
                arr, sr = librosa.load(audio_obj["path"], sr=target_sr, mono=True)
    elif hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        arr = samples.data.squeeze(0).cpu().numpy().astype(np.float32)
        sr = int(samples.sample_rate)
    elif hasattr(audio_obj, "array") and hasattr(audio_obj, "sampling_rate"):
        arr = np.asarray(audio_obj.array, dtype=np.float32)
        sr = int(audio_obj.sampling_rate)

    if arr is None or sr is None:
        raise TypeError(f"Unsupported audio object type or empty audio: {type(audio_obj)}")

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1)
    if sr != target_sr:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return arr, int(sr)


def load_lecture_dataset(cfg: Dict[str, Any]) -> DatasetDict:
    """Load the Egyptian Arabic Lectures dataset with safe soundfile-based decoding."""
    ds_cfg = cfg["dataset"]
    ds = load_dataset(ds_cfg["id"])
    ds = ds.cast_column(
        ds_cfg["audio_field"],
        Audio(sampling_rate=int(ds_cfg["sampling_rate"]), decode=False),
    )
    return ds


def get_or_create_splits(
    ds: DatasetDict,
    cfg: Dict[str, Any],
    force_recreate: bool = False,
) -> Tuple[Dataset, Dataset, Dataset, Dict[str, Any]]:
    """Split official `train` into reproducible `train` + `validation`, keeping `test` untouched.

    Preserves source-level (`subject_id`) separation when enough distinct subjects exist
    in `train` so validation better measures generalization across lecture topics/speakers.
    """
    ds_cfg = cfg["dataset"]
    seed = int(cfg["project"]["seed"])
    splits_path = resolve_path(Path(cfg["project"]["output_dir"]) / "data" / "splits.json")
    splits_path.parent.mkdir(parents=True, exist_ok=True)

    full_train = ds["train"]
    test_ds = ds["test"]

    if splits_path.exists() and not force_recreate:
        with open(splits_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("num_full_train") == len(full_train):
            train_idx = meta["train_indices"]
            val_idx = meta["val_indices"]
            return full_train.select(train_idx), full_train.select(val_idx), test_ds, meta

    val_ratio = float(ds_cfg["val_ratio"])
    use_group = bool(ds_cfg.get("group_by_subject", True)) and "subject_id" in full_train.column_names

    split_method = "random_shuffle"
    if use_group:
        subjects = list(full_train["subject_id"])
        unique_subjects = sorted(set(subjects))
        test_subjects_set = set(test_ds["subject_id"]) if "subject_id" in test_ds.column_names else set()
        # Select a clean subject-disjoint validation subset closest to target val_ratio,
        # preferring zero overlap with test subjects and multi-gender coverage.
        if len(unique_subjects) >= 5:
            from itertools import combinations

            subj_counts = {s: subjects.count(s) for s in unique_subjects}
            subj_genders = {}
            if "gender" in full_train.column_names:
                genders = list(full_train["gender"])
                for s in unique_subjects:
                    subj_genders[s] = {g for sub, g in zip(subjects, genders) if sub == s}

            target_val_n = int(round(len(full_train) * val_ratio))
            best_combo = None
            best_score = (999, 999, 10**9)

            eligible = [s for s in unique_subjects if s not in test_subjects_set]
            pool = eligible if len(eligible) >= 3 else unique_subjects
            for r in (1, 2, 3):
                for combo in combinations(pool, r):
                    n_val = sum(subj_counts[s] for s in combo)
                    if n_val == 0 or n_val >= len(full_train) * 0.35:
                        continue
                    genders_cov = set().union(*(subj_genders.get(s, set()) for s in combo)) if subj_genders else {0}
                    overlap_penalty = sum(1 for s in combo if s in test_subjects_set)
                    gender_penalty = 0 if len(genders_cov) >= 2 else 1
                    size_diff = abs(n_val - target_val_n)
                    score = (overlap_penalty, gender_penalty, size_diff)
                    if score < best_score:
                        best_score = score
                        best_combo = set(combo)

            if best_combo:
                train_idx = [i for i, s in enumerate(subjects) if s not in best_combo]
                val_idx = [i for i, s in enumerate(subjects) if s in best_combo]
                split_method = "balanced_group_split_by_subject_id"
            else:
                gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
                train_idx_arr, val_idx_arr = next(gss.split(range(len(full_train)), groups=subjects))
                train_idx = train_idx_arr.tolist()
                val_idx = val_idx_arr.tolist()
                split_method = "group_shuffle_by_subject_id"
        else:
            ss = ShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
            train_idx_arr, val_idx_arr = next(ss.split(range(len(full_train))))
            train_idx = train_idx_arr.tolist()
            val_idx = val_idx_arr.tolist()
    else:
        ss = ShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        train_idx_arr, val_idx_arr = next(ss.split(range(len(full_train))))
        train_idx = train_idx_arr.tolist()
        val_idx = val_idx_arr.tolist()

    train_subjects = sorted(set(full_train.select(train_idx)["subject_id"])) if "subject_id" in full_train.column_names else []
    val_subjects = sorted(set(full_train.select(val_idx)["subject_id"])) if "subject_id" in full_train.column_names else []
    test_subjects = sorted(set(test_ds["subject_id"])) if "subject_id" in test_ds.column_names else []

    meta = {
        "dataset_id": ds_cfg["id"],
        "seed": seed,
        "split_method": split_method,
        "num_full_train": len(full_train),
        "num_train": len(train_idx),
        "num_val": len(val_idx),
        "num_test": len(test_ds),
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "test_subjects": test_subjects,
        "train_val_subject_overlap": sorted(set(train_subjects) & set(val_subjects)),
        "train_test_subject_overlap": sorted(set(train_subjects) & set(test_subjects)),
        "val_test_subject_overlap": sorted(set(val_subjects) & set(test_subjects)),
        "train_indices": train_idx,
        "val_indices": val_idx,
    }

    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return full_train.select(train_idx), full_train.select(val_idx), test_ds, meta
