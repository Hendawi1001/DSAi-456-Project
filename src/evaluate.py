"""Comprehensive ASR evaluation: WER, CER, S/D/I breakdown, technical-term accuracy, error analysis, and plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from jiwer import cer as jiwer_cer
from jiwer import process_words

from src.baseline_eval import run_inference_on_split
from src.config_utils import load_config, resolve_path
from src.normalization import (
    normalize_arabic_standard,
    normalize_light,
    score_technical_terms,
)


def _compute_text_metrics(
    references: List[str],
    hypotheses: List[str],
    norm_fn,
) -> Dict[str, Any]:
    refs_n = [norm_fn(r) for r in references]
    hyps_n = [norm_fn(h) for h in hypotheses]

    valid_pairs = [(r, h) for r, h in zip(refs_n, hyps_n) if r.strip()]
    if not valid_pairs:
        return {"wer_pct": 0.0, "cer_pct": 0.0, "S": 0, "D": 0, "I": 0, "N": 0, "hits": 0}

    v_refs = [p[0] for p in valid_pairs]
    v_hyps = [p[1] for p in valid_pairs]

    word_out = process_words(v_refs, v_hyps)
    c_val = jiwer_cer(v_refs, v_hyps)

    n_words = word_out.hits + word_out.substitutions + word_out.deletions
    wer_pct = 100.0 * word_out.wer
    return {
        "wer_pct": round(float(wer_pct), 2),
        "cer_pct": round(float(100.0 * c_val), 2),
        "S": int(word_out.substitutions),
        "D": int(word_out.deletions),
        "I": int(word_out.insertions),
        "H": int(word_out.hits),
        "N": int(n_words),
    }


def _load_fixed_test_terms(tech_terms_path: Path, num_rows: int) -> Optional[List[List[str]]]:
    if not tech_terms_path.exists():
        return None
    with open(tech_terms_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data.get("test_samples", [])
    if len(samples) < num_rows:
        return None
    return [samples[i].get("english_terms", []) for i in range(num_rows)]


def evaluate_predictions_df(
    df: pd.DataFrame,
    fixed_terms: Optional[List[List[str]]] = None,
    timing: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    refs = df["reference"].fillna("").astype(str).tolist()
    hyps = df["prediction"].fillna("").astype(str).tolist()

    std_metrics = _compute_text_metrics(refs, hyps, normalize_arabic_standard)
    light_metrics = _compute_text_metrics(refs, hyps, normalize_light)
    tech_metrics = score_technical_terms(refs, hyps, reference_term_lists=fixed_terms)

    # Per-utterance WER for error analysis
    utt_wers = []
    for r, h in zip(refs, hyps):
        rn = normalize_arabic_standard(r)
        hn = normalize_arabic_standard(h)
        if rn.strip():
            utt_wers.append(round(100.0 * process_words([rn], [hn]).wer, 2))
        else:
            utt_wers.append(0.0)

    return {
        "num_samples": len(df),
        "standard_normalized": std_metrics,
        "light_normalized": light_metrics,
        "technical_terms": tech_metrics,
        "timing": timing or {},
        "per_utterance_wer_pct": utt_wers,
    }


def _subgroup_wer(df: pd.DataFrame, col: str, pred_col: str) -> List[Dict[str, Any]]:
    rows = []
    if col not in df.columns:
        return rows
    for val, grp in df.groupby(col, dropna=True):
        m = _compute_text_metrics(
            grp["reference"].fillna("").astype(str).tolist(),
            grp[pred_col].fillna("").astype(str).tolist(),
            normalize_arabic_standard,
        )
        rows.append({"group": str(val), "count": len(grp), **m})
    return rows


def _plot_comparison_figures(
    baseline_res: Dict[str, Any],
    finetuned_res: Optional[Dict[str, Any]],
    merged_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Main comparison chart
    models = ["Baseline (Whisper-small)"]
    wers = [baseline_res["standard_normalized"]["wer_pct"]]
    cers = [baseline_res["standard_normalized"]["cer_pct"]]
    tech_rec = [baseline_res["technical_terms"]["tech_term_recall_pct"]]
    inf_times = [baseline_res["timing"].get("inference_time_sec", 0.0)]

    if finetuned_res is not None:
        models.append("Fine-Tuned (Whisper-small)")
        wers.append(finetuned_res["standard_normalized"]["wer_pct"])
        cers.append(finetuned_res["standard_normalized"]["cer_pct"])
        tech_rec.append(finetuned_res["technical_terms"]["tech_term_recall_pct"])
        inf_times.append(finetuned_res["timing"].get("inference_time_sec", 0.0))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    colors = ["#64748b", "#2563eb"][: len(models)]

    # WER & CER
    x = np.arange(len(models))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, wers, width=w, label="WER (%)", color="#ef4444")
    b2 = axes[0].bar(x + w / 2, cers, width=w, label="CER (%)", color="#f59e0b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=10)
    axes[0].set_ylabel("Error Rate (%) — Lower is Better")
    axes[0].set_title("WER & CER (Arabic-Normalized)")
    axes[0].legend()
    for bar in list(b1) + list(b2):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{bar.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Technical Term Recall
    b3 = axes[1].bar(models, tech_rec, color=colors, width=0.5)
    axes[1].set_ylim(0, max(100, max(tech_rec) + 12))
    axes[1].set_ylabel("Accuracy / Recall (%) — Higher is Better")
    axes[1].set_title("English Technical-Term Recall")
    for bar in b3:
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{bar.get_height():.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Inference Time
    b4 = axes[2].bar(models, inf_times, color=colors, width=0.5)
    axes[2].set_ylabel("Total Test Inference Time (s)")
    axes[2].set_title("Test Inference Speed")
    for bar in b4:
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f"{bar.get_height():.1f}s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    fig.savefig(fig_dir / "model_comparison.png", dpi=160)
    plt.close(fig)

    # 2. S/D/I error breakdown + subject/SNR breakdown
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    err_cats = ["Substitutions (S)", "Deletions (D)", "Insertions (I)"]
    base_sdi = [
        baseline_res["standard_normalized"]["S"],
        baseline_res["standard_normalized"]["D"],
        baseline_res["standard_normalized"]["I"],
    ]
    x_err = np.arange(len(err_cats))
    if finetuned_res is not None:
        ft_sdi = [
            finetuned_res["standard_normalized"]["S"],
            finetuned_res["standard_normalized"]["D"],
            finetuned_res["standard_normalized"]["I"],
        ]
        axes[0].bar(x_err - 0.18, base_sdi, width=0.35, label="Baseline", color="#94a3b8")
        axes[0].bar(x_err + 0.18, ft_sdi, width=0.35, label="Fine-Tuned", color="#2563eb")
        axes[0].legend()
    else:
        axes[0].bar(x_err, base_sdi, width=0.45, label="Baseline", color="#94a3b8")
    axes[0].set_xticks(x_err)
    axes[0].set_xticklabels(err_cats)
    axes[0].set_ylabel("Word Error Count")
    axes[0].set_title("Error Type Breakdown (S / D / I)")

    # Subgroup WER by SNR bucket if available
    if "snr" in merged_df.columns and merged_df["snr"].notna().any():
        tmp = merged_df.copy()
        tmp["snr_bucket"] = pd.cut(
            pd.to_numeric(tmp["snr"], errors="coerce"),
            bins=[-100, 10, 20, 100],
            labels=["Low (<10 dB)", "Medium (10-20 dB)", "High (>20 dB)"],
        )
        base_grp = {r["group"]: r["wer_pct"] for r in _subgroup_wer(tmp, "snr_bucket", "prediction_baseline")}
        labels = list(base_grp.keys())
        x_g = np.arange(len(labels))
        if "prediction_finetuned" in tmp.columns:
            ft_grp = {r["group"]: r["wer_pct"] for r in _subgroup_wer(tmp, "snr_bucket", "prediction_finetuned")}
            axes[1].bar(x_g - 0.18, [base_grp[k] for k in labels], width=0.35, label="Baseline", color="#94a3b8")
            axes[1].bar(x_g + 0.18, [ft_grp.get(k, 0.0) for k in labels], width=0.35, label="Fine-Tuned", color="#2563eb")
            axes[1].legend()
        else:
            axes[1].bar(x_g, [base_grp[k] for k in labels], width=0.45, color="#94a3b8")
        axes[1].set_xticks(x_g)
        axes[1].set_xticklabels(labels)
        axes[1].set_ylabel("WER (%)")
        axes[1].set_title("WER by Audio SNR Bucket")

    plt.tight_layout()
    fig.savefig(fig_dir / "error_breakdown.png", dpi=160)
    plt.close(fig)


def run_evaluation(
    config_path: str | None = None,
    run_finetuned: bool = False,
    limit: int | None = None,
    batch_size: int = 8,
) -> Dict[str, Any]:
    cfg = load_config(config_path)
    eval_dir = resolve_path(cfg["evaluation"]["results_dir"])
    fig_dir = resolve_path(cfg["evaluation"]["figures_dir"])
    tech_terms_path = resolve_path(cfg["evaluation"]["tech_terms_path"])
    model_dir = resolve_path(cfg["training"]["output_model_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)

    base_csv = eval_dir / "baseline_predictions.csv"
    base_timing_path = eval_dir / "baseline_timing.json"
    if not base_csv.exists():
        run_inference_on_split(
            model_path_or_id=cfg["model"]["baseline_id"],
            output_csv=base_csv,
            timing_json=base_timing_path,
            cfg=cfg,
            limit=limit,
            batch_size=batch_size,
        )

    base_df = pd.read_csv(base_csv)
    base_timing = json.loads(base_timing_path.read_text(encoding="utf-8")) if base_timing_path.exists() else {}
    fixed_terms = _load_fixed_test_terms(tech_terms_path, len(base_df))

    baseline_res = evaluate_predictions_df(base_df, fixed_terms=fixed_terms, timing=base_timing)

    ft_csv = eval_dir / "finetuned_predictions.csv"
    ft_timing_path = eval_dir / "finetuned_timing.json"
    if run_finetuned and model_dir.exists():
        run_inference_on_split(
            model_path_or_id=str(model_dir),
            output_csv=ft_csv,
            timing_json=ft_timing_path,
            cfg=cfg,
            limit=limit,
            batch_size=batch_size,
        )

    finetuned_res: Optional[Dict[str, Any]] = None
    merged = base_df.rename(columns={"prediction": "prediction_baseline"}).copy()
    merged["baseline_wer_pct"] = baseline_res["per_utterance_wer_pct"]

    if ft_csv.exists():
        ft_df = pd.read_csv(ft_csv)
        if len(ft_df) == len(base_df):
            ft_timing = json.loads(ft_timing_path.read_text(encoding="utf-8")) if ft_timing_path.exists() else {}
            finetuned_res = evaluate_predictions_df(ft_df, fixed_terms=fixed_terms, timing=ft_timing)
            merged["prediction_finetuned"] = ft_df["prediction"].fillna("").astype(str)
            merged["finetuned_wer_pct"] = finetuned_res["per_utterance_wer_pct"]
            merged["wer_improvement_pct"] = merged["baseline_wer_pct"] - merged["finetuned_wer_pct"]

    # Relative WER reduction check vs proposal 5% target
    target_rel = float(cfg["evaluation"]["target_relative_wer_reduction_pct"])
    comparison: Dict[str, Any] = {"target_relative_wer_reduction_pct": target_rel}
    if finetuned_res is not None:
        b_wer = baseline_res["standard_normalized"]["wer_pct"]
        f_wer = finetuned_res["standard_normalized"]["wer_pct"]
        rel_red = ((b_wer - f_wer) / b_wer * 100.0) if b_wer > 0 else 0.0
        b_cer = baseline_res["standard_normalized"]["cer_pct"]
        f_cer = finetuned_res["standard_normalized"]["cer_pct"]
        b_tech = baseline_res["technical_terms"]["tech_term_recall_pct"]
        f_tech = finetuned_res["technical_terms"]["tech_term_recall_pct"]
        comparison.update(
            {
                "absolute_wer_reduction_pct": round(b_wer - f_wer, 2),
                "relative_wer_reduction_pct": round(rel_red, 2),
                "meets_5pct_target": bool(rel_red >= target_rel),
                "absolute_cer_reduction_pct": round(b_cer - f_cer, 2),
                "tech_term_recall_gain_pct": round(f_tech - b_tech, 2),
            }
        )

    # Save qualitative error analysis examples
    sort_col = "wer_improvement_pct" if "wer_improvement_pct" in merged.columns else "baseline_wer_pct"
    merged.sort_values(sort_col, ascending=False).to_csv(
        eval_dir / "error_analysis_examples.csv", index=False, encoding="utf-8-sig"
    )

    _plot_comparison_figures(baseline_res, finetuned_res, merged, fig_dir)

    report = {
        "baseline": {k: v for k, v in baseline_res.items() if k != "per_utterance_wer_pct"},
        "finetuned": {k: v for k, v in finetuned_res.items() if k != "per_utterance_wer_pct"} if finetuned_res else None,
        "comparison": comparison,
        "subgroup_baseline_by_gender": _subgroup_wer(merged, "gender", "prediction_baseline"),
        "subgroup_finetuned_by_gender": (
            _subgroup_wer(merged, "gender", "prediction_finetuned")
            if "prediction_finetuned" in merged.columns
            else []
        ),
        "subgroup_baseline_by_subject": _subgroup_wer(merged, "subject_id", "prediction_baseline"),
        "subgroup_finetuned_by_subject": (
            _subgroup_wer(merged, "subject_id", "prediction_finetuned")
            if "prediction_finetuned" in merged.columns
            else []
        ),
    }

    with open(eval_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Write concise markdown evaluation summary
    md_lines = [
        "# Evaluation Report — Egyptian Arabic Lecture ASR",
        "",
        f"Evaluated on **{baseline_res['num_samples']}** held-out test samples.",
        "",
        "## Quantitative Comparison (Arabic-Normalized)",
        "",
        "| Model | WER (%) | CER (%) | S / D / I / N | Tech-Term Recall (%) | Inference Time (s) |",
        "|---|---:|---:|---|---:|---:|",
    ]
    bs = baseline_res["standard_normalized"]
    bt = baseline_res["technical_terms"]
    md_lines.append(
        f"| Baseline (`openai/whisper-small`) | {bs['wer_pct']} | {bs['cer_pct']} | "
        f"{bs['S']} / {bs['D']} / {bs['I']} / {bs['N']} | {bt['tech_term_recall_pct']} | "
        f"{baseline_res['timing'].get('inference_time_sec', 'N/A')} |"
    )
    if finetuned_res:
        fs = finetuned_res["standard_normalized"]
        ft = finetuned_res["technical_terms"]
        md_lines.append(
            f"| Fine-Tuned (`whisper-small`) | {fs['wer_pct']} | {fs['cer_pct']} | "
            f"{fs['S']} / {fs['D']} / {fs['I']} / {fs['N']} | {ft['tech_term_recall_pct']} | "
            f"{finetuned_res['timing'].get('inference_time_sec', 'N/A')} |"
        )
        md_lines.extend(
            [
                "",
                "## Success Criterion Check",
                f"- **Relative WER reduction:** {comparison['relative_wer_reduction_pct']}% (Target: >= {target_rel}%)",
                f"- **Target met:** {'YES' if comparison['meets_5pct_target'] else 'NO'}",
                f"- **Technical-term recall gain:** {comparison['tech_term_recall_gain_pct']:+.2f} percentage points",
            ]
        )

    (eval_dir / "evaluation_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("\n".join(md_lines))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate baseline and fine-tuned Whisper models.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--run-finetuned", action="store_true", help="Run inference with fine-tuned model first.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    run_evaluation(
        config_path=args.config,
        run_finetuned=args.run_finetuned,
        limit=args.limit,
        batch_size=args.batch_size,
    )
