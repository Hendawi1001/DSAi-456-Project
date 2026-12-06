"""Fine-tune openai/whisper-small on Egyptian Arabic University Lectures."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from jiwer import wer as compute_wer
from peft import LoraConfig, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from src.config_utils import load_config, resolve_path
from src.dataset_utils import extract_audio_array, get_or_create_splits, load_lecture_dataset
from src.normalization import normalize_arabic_standard


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Pad Whisper log-Mel input features and token labels, masking padding with -100."""

    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def prepare_dataset_split(split_ds, processor: WhisperProcessor, cfg: Dict[str, Any]):
    """Extract Whisper log-Mel features and tokenized labels for a dataset split."""
    audio_field = cfg["dataset"]["audio_field"]
    text_field = cfg["dataset"]["transcript_field"]
    sr = int(cfg["dataset"]["sampling_rate"])
    max_label_len = int(processor.tokenizer.model_max_length)

    def _prepare_batch(batch):
        arr, sample_sr = extract_audio_array(batch[audio_field])
        feats = processor.feature_extractor(arr, sampling_rate=sample_sr or sr).input_features[0]
        labels = processor.tokenizer(
            str(batch[text_field]).strip(),
            truncation=True,
            max_length=max_label_len,
        ).input_ids
        return {"input_features": feats, "labels": labels}

    return split_ds.map(
        _prepare_batch,
        remove_columns=split_ds.column_names,
        desc="Extracting Whisper features & labels",
    )


def _plot_training_curves(log_history: List[Dict[str, Any]], fig_path: Path) -> None:
    train_steps, train_losses = [], []
    eval_steps, eval_losses, eval_wers = [], [], []
    for entry in log_history:
        if "loss" in entry and "step" in entry:
            train_steps.append(entry["step"])
            train_losses.append(entry["loss"])
        if "eval_loss" in entry and "step" in entry:
            eval_steps.append(entry["step"])
            eval_losses.append(entry["eval_loss"])
        if "eval_wer" in entry and "step" in entry:
            eval_wers.append(entry["eval_wer"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if train_steps:
        axes[0].plot(train_steps, train_losses, label="Train Loss", color="#1d4ed8")
    if eval_steps:
        axes[0].plot(eval_steps, eval_losses, label="Val Loss", marker="o", color="#dc2626")
    axes[0].set_title("Whisper Fine-Tuning Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    if eval_steps and eval_wers:
        axes[1].plot(eval_steps[: len(eval_wers)], eval_wers, marker="s", color="#059669")
        axes[1].set_title("Validation WER (%)")
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("WER (%)")

    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


def train(
    config_path: str | None = None,
    use_lora_override: bool | None = None,
    max_steps_override: int | None = None,
    epochs_override: float | None = None,
    train_limit: int | None = None,
    val_limit: int | None = None,
) -> Path:
    cfg = load_config(config_path)
    tr_cfg = cfg["training"]
    model_cfg = cfg["model"]

    use_lora = tr_cfg["use_lora"] if use_lora_override is None else use_lora_override
    max_steps = int(tr_cfg["max_steps"]) if max_steps_override is None else int(max_steps_override)
    num_epochs = float(tr_cfg["num_train_epochs"]) if epochs_override is None else float(epochs_override)

    output_model_dir = resolve_path(tr_cfg["output_model_dir"])
    output_model_dir.mkdir(parents=True, exist_ok=True)

    has_cuda = torch.cuda.is_available()
    use_fp16 = bool(tr_cfg["fp16"]) and has_cuda
    print(f"Device: {'CUDA (' + torch.cuda.get_device_name(0) + ')' if has_cuda else 'CPU'} | fp16={use_fp16} | LoRA={use_lora}")

    ds = load_lecture_dataset(cfg)
    train_ds, val_ds, _, split_meta = get_or_create_splits(ds, cfg)
    if train_limit is not None and train_limit > 0:
        train_ds = train_ds.select(range(min(train_limit, len(train_ds))))
    if val_limit is not None and val_limit > 0:
        val_ds = val_ds.select(range(min(val_limit, len(val_ds))))

    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)} | Split method: {split_meta['split_method']}")

    processor = WhisperProcessor.from_pretrained(
        model_cfg["baseline_id"],
        language=model_cfg["language"],
        task=model_cfg["task"],
    )
    model = WhisperForConditionalGeneration.from_pretrained(model_cfg["baseline_id"])

    model.generation_config.language = model_cfg["language"]
    model.generation_config.task = model_cfg["task"]
    model.generation_config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=model_cfg["language"], task=model_cfg["task"]
    )
    model.config.forced_decoder_ids = model.generation_config.forced_decoder_ids
    model.config.suppress_tokens = []
    model.config.use_cache = False

    if bool(tr_cfg.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    if use_lora:
        if bool(tr_cfg.get("gradient_checkpointing", True)):
            model.enable_input_require_grads()
        lora_cfg = LoraConfig(
            r=int(tr_cfg["lora_r"]),
            lora_alpha=int(tr_cfg["lora_alpha"]),
            target_modules=list(tr_cfg["lora_target_modules"]),
            lora_dropout=float(tr_cfg["lora_dropout"]),
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        if bool(tr_cfg.get("gradient_checkpointing", True)):
            # Whisper's encoder starts with frozen conv1/conv2 before transformer blocks;
            # ensure conv2 output requires_grad so gradient checkpointing backprops into encoder LoRA layers.
            model.base_model.model.model.encoder.conv2.register_forward_hook(
                lambda _mod, _inp, out: out.requires_grad_(True)
            )
        model.print_trainable_parameters()

    print("Preparing tokenized datasets...")
    train_proc = prepare_dataset_split(train_ds, processor, cfg)
    val_proc = prepare_dataset_split(val_ds, processor, cfg)

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]
        label_ids = np.where(label_ids != -100, label_ids, processor.tokenizer.pad_token_id)

        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        pred_norm = [normalize_arabic_standard(p) for p in pred_str]
        label_norm = [normalize_arabic_standard(l) for l in label_str]
        # Avoid empty reference crash in jiwer
        pairs = [(l, p) for l, p in zip(label_norm, pred_norm) if l.strip()]
        if not pairs:
            return {"wer": 100.0}
        val_wer = 100.0 * compute_wer([p[0] for p in pairs], [p[1] for p in pairs])
        return {"wer": round(float(val_wer), 2)}

    eval_steps = int(tr_cfg["eval_steps"])
    save_steps = int(tr_cfg["save_steps"])
    if max_steps > 0 and max_steps < eval_steps:
        eval_steps = max_steps
        save_steps = max_steps

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_model_dir / "checkpoints"),
        per_device_train_batch_size=int(tr_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(tr_cfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(tr_cfg["gradient_accumulation_steps"]),
        learning_rate=float(tr_cfg["learning_rate"]) if use_lora else 1e-5,
        warmup_steps=int(tr_cfg["warmup_steps"]),
        num_train_epochs=num_epochs,
        max_steps=max_steps,
        gradient_checkpointing=bool(tr_cfg.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=use_fp16,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        logging_steps=int(tr_cfg["logging_steps"]),
        save_total_limit=int(tr_cfg["save_total_limit"]),
        predict_with_generate=True,
        generation_max_length=int(model_cfg["max_new_tokens"]),
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to=["none"],
        seed=int(cfg["project"]["seed"]),
    )

    class CacheAwareSeq2SeqTrainer(Seq2SeqTrainer):
        """Enable KV cache during evaluation generation while keeping it disabled for training."""

        def evaluate(self, *args, **kwargs):
            prev_cache = self.model.config.use_cache
            self.model.config.use_cache = True
            try:
                return super().evaluate(*args, **kwargs)
            finally:
                self.model.config.use_cache = prev_cache

    trainer = CacheAwareSeq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_proc,
        eval_dataset=val_proc,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    trainer.train()

    # Save best model / LoRA adapter and processor
    model.save_pretrained(str(output_model_dir))
    processor.save_pretrained(str(output_model_dir))

    history_path = output_model_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    fig_dir = resolve_path(cfg["evaluation"]["figures_dir"])
    _plot_training_curves(trainer.state.log_history, fig_dir / "training_curves.png")
    print(f"Fine-tuned model saved to: {output_model_dir}")
    return output_model_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Whisper-small on Egyptian Arabic Lectures.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--no-lora", action="store_true", help="Run full fine-tuning instead of LoRA.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    args = parser.parse_args()

    train(
        config_path=args.config,
        use_lora_override=False if args.no_lora else None,
        max_steps_override=args.max_steps,
        epochs_override=args.epochs,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
    )
