"""Unified Whisper ASR inference, long-form chunking, and transcript search utilities."""

from __future__ import annotations

import html
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import torch
from peft import PeftConfig, PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.normalization import extract_english_terms, normalize_arabic_standard


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total_sec = max(0, int(round(seconds)))
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def load_whisper_model(
    model_path_or_id: str,
    base_model_id: str = "openai/whisper-small",
    device: Optional[str] = None,
) -> Tuple[WhisperProcessor, WhisperForConditionalGeneration, str]:
    """Load either a standard Whisper model or a PEFT/LoRA fine-tuned adapter."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dtype = torch.float16 if device == "cuda" else torch.float32
    path_obj = Path(model_path_or_id)
    is_peft_dir = path_obj.exists() and (path_obj / "adapter_config.json").exists()

    if is_peft_dir:
        peft_cfg = PeftConfig.from_pretrained(str(path_obj))
        base_id = peft_cfg.base_model_name_or_path or base_model_id
        processor_source = str(path_obj) if (path_obj / "preprocessor_config.json").exists() else base_id
        try:
            processor = WhisperProcessor.from_pretrained(processor_source)
            base_model = WhisperForConditionalGeneration.from_pretrained(base_id, dtype=dtype)
        except Exception:
            processor = WhisperProcessor.from_pretrained(processor_source, local_files_only=True)
            base_model = WhisperForConditionalGeneration.from_pretrained(
                base_id, dtype=dtype, local_files_only=True
            )
        model = PeftModel.from_pretrained(base_model, str(path_obj))
        model = model.merge_and_unload()
    else:
        try:
            processor = WhisperProcessor.from_pretrained(model_path_or_id)
            model = WhisperForConditionalGeneration.from_pretrained(model_path_or_id, dtype=dtype)
        except Exception:
            processor = WhisperProcessor.from_pretrained(model_path_or_id, local_files_only=True)
            model = WhisperForConditionalGeneration.from_pretrained(
                model_path_or_id, dtype=dtype, local_files_only=True
            )

    model.to(device)
    model.eval()
    return processor, model, device


def transcribe_batch(
    audio_arrays: List[np.ndarray],
    processor: WhisperProcessor,
    model: WhisperForConditionalGeneration,
    device: str,
    sampling_rate: int = 16000,
    language: str = "arabic",
    task: str = "transcribe",
    num_beams: int = 1,
    max_new_tokens: int = 225,
    batch_size: int = 8,
) -> Tuple[List[str], float]:
    """Transcribe a list of <=30s 16kHz audio arrays directly with `model.generate`."""
    predictions: List[str] = []
    dtype = next(model.parameters()).dtype

    forced_decoder_ids = processor.get_decoder_prompt_ids(language=language, task=task)

    start_t = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(audio_arrays), batch_size):
            batch_audio = audio_arrays[i : i + batch_size]
            inputs = processor.feature_extractor(
                batch_audio,
                sampling_rate=sampling_rate,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(device=device, dtype=dtype)
            attention_mask = torch.ones(
                input_features.shape[0],
                input_features.shape[-1],
                dtype=torch.long,
                device=device,
            )
            generated_ids = model.generate(
                input_features=input_features,
                attention_mask=attention_mask,
                forced_decoder_ids=forced_decoder_ids,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
            )
            texts = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            predictions.extend([t.strip() for t in texts])

    elapsed = time.perf_counter() - start_t
    return predictions, elapsed


def transcribe_long_audio(
    audio_path_or_array: str | Path | Tuple[np.ndarray, int],
    processor: WhisperProcessor,
    model: WhisperForConditionalGeneration,
    device: str,
    chunk_length_sec: float = 28.0,
    overlap_sec: float = 2.0,
    language: str = "arabic",
    task: str = "transcribe",
    num_beams: int = 1,
    max_new_tokens: int = 225,
) -> Dict[str, Any]:
    """Transcribe a lecture recording of arbitrary length into timestamped searchable segments."""
    target_sr = 16000
    if isinstance(audio_path_or_array, tuple):
        arr, sr = audio_path_or_array
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=-1)
        if sr != target_sr:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
    else:
        arr, _ = librosa.load(str(audio_path_or_array), sr=target_sr, mono=True)

    total_duration = len(arr) / target_sr
    if len(arr) == 0:
        return {
            "full_text": "",
            "segments": [],
            "duration_sec": 0.0,
            "inference_time_sec": 0.0,
            "english_terms": [],
        }

    chunk_samples = int(chunk_length_sec * target_sr)
    overlap_samples = int(overlap_sec * target_sr)
    step_samples = max(target_sr, chunk_samples - overlap_samples)

    chunks: List[np.ndarray] = []
    spans: List[Tuple[float, float]] = []
    pos = 0
    while pos < len(arr):
        end = min(len(arr), pos + chunk_samples)
        chunks.append(arr[pos:end])
        spans.append((pos / target_sr, end / target_sr))
        if end >= len(arr):
            break
        pos += step_samples

    texts, elapsed = transcribe_batch(
        chunks,
        processor=processor,
        model=model,
        device=device,
        sampling_rate=target_sr,
        language=language,
        task=task,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        batch_size=4,
    )

    segments = []
    for idx, ((start_s, end_s), text) in enumerate(zip(spans, texts)):
        segments.append(
            {
                "segment_id": idx,
                "start_sec": round(start_s, 2),
                "end_sec": round(end_s, 2),
                "start_str": format_timestamp(start_s),
                "end_str": format_timestamp(end_s),
                "text": text,
            }
        )

    full_text = " ".join(seg["text"] for seg in segments if seg["text"]).strip()
    terms = sorted(set(extract_english_terms(full_text)))

    return {
        "full_text": full_text,
        "segments": segments,
        "duration_sec": round(total_duration, 2),
        "inference_time_sec": round(elapsed, 2),
        "english_terms": terms,
    }


def render_searchable_html(segments: List[Dict[str, Any]], query: str = "") -> str:
    """Render lecture transcript segments as clean HTML with keyword search highlighting."""
    if not segments:
        return "<p style='color:#6b7280;'>No transcript segments yet.</p>"

    q_clean = (query or "").strip()
    q_norm = normalize_arabic_standard(q_clean)
    matched_count = 0
    cards: List[str] = []

    for seg in segments:
        raw_text = str(seg.get("text", ""))
        escaped = html.escape(raw_text)
        is_match = False

        if q_clean:
            pattern = re.compile(re.escape(html.escape(q_clean)), flags=re.IGNORECASE)
            if pattern.search(escaped):
                is_match = True
                escaped = pattern.sub(
                    lambda m: f"<mark style='background:#fde047;padding:1px 4px;border-radius:3px;font-weight:600;'>{m.group(0)}</mark>",
                    escaped,
                )
            elif q_norm and q_norm in normalize_arabic_standard(raw_text):
                is_match = True

        if is_match:
            matched_count += 1

        border = "#2563eb" if is_match else "#e5e7eb"
        bg = "#eff6ff" if is_match else "#ffffff"
        badge = (
            "<span style='background:#2563eb;color:#fff;padding:2px 6px;border-radius:4px;font-size:11px;margin-left:8px;'>MATCH</span>"
            if is_match
            else ""
        )
        cards.append(
            f"""
            <div style="border:1px solid {border};background:{bg};border-radius:8px;padding:10px 14px;margin-bottom:8px;">
              <div style="font-size:12px;color:#4b5563;margin-bottom:4px;">
                <strong>[{seg.get('start_str', '00:00')} – {seg.get('end_str', '00:00')}]</strong>{badge}
              </div>
              <div style="font-size:15px;line-height:1.6;direction:auto;color:#111827;">{escaped}</div>
            </div>
            """
        )

    header = ""
    if q_clean:
        header = (
            f"<div style='margin-bottom:10px;padding:8px 12px;border-radius:6px;"
            f"background:#f3f4f6;font-size:13px;color:#1f2937;'>"
            f"Search query: <strong>{html.escape(q_clean)}</strong> — "
            f"Found in <strong>{matched_count}</strong> of {len(segments)} segment(s).</div>"
        )
    return header + "".join(cards)
