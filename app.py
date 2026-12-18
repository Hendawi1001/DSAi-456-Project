"""Gradio demonstration app: Searchable Egyptian Arabic Lecture Transcription."""

from __future__ import annotations

import os
import json
from uuid import uuid4
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import pandas as pd

from src.config_utils import load_config, resolve_path
from src.transcriber import (
    load_whisper_model,
    render_searchable_html,
    transcribe_long_audio,
)

CFG = load_config()
_MODEL_CACHE: Dict[str, Tuple[Any, Any, str]] = {}


def _get_model(which: str):
    if which in _MODEL_CACHE:
        return _MODEL_CACHE[which]

    base_id = CFG["model"]["baseline_id"]
    ft_dir = resolve_path(CFG["training"]["output_model_dir"])
    if which == "finetuned" and ft_dir.exists():
        loaded = load_whisper_model(str(ft_dir), base_model_id=base_id)
    else:
        loaded = load_whisper_model(base_id, base_model_id=base_id)
    _MODEL_CACHE[which] = loaded
    return loaded


def _finetuned_available() -> bool:
    ft_dir = resolve_path(CFG["training"]["output_model_dir"])
    return ft_dir.exists() and (
        (ft_dir / "adapter_config.json").exists() or (ft_dir / "config.json").exists()
    )


def transcribe_lecture_ui(
    audio_path: Optional[str],
    model_choice: str,
    search_query: str,
):
    if not audio_path:
        empty_html = "<p style='color:#6b7280;'>Please upload a lecture audio file (MP3, WAV, M4A) to transcribe.</p>"
        return empty_html, "", "", "", []

    demo_cfg = CFG["demo"]
    model_cfg = CFG["model"]

    def _run_one(tag: str) -> Dict[str, Any]:
        proc, mdl, dev = _get_model(tag)
        result = transcribe_long_audio(
            audio_path,
            processor=proc,
            model=mdl,
            device=dev,
            chunk_length_sec=float(demo_cfg["chunk_length_sec"]),
            overlap_sec=float(demo_cfg["chunk_overlap_sec"]),
            language=model_cfg["language"],
            task=model_cfg["task"],
            num_beams=int(model_cfg["num_beams"]),
            max_new_tokens=int(model_cfg["max_new_tokens"]),
        )

        out_dir = Path("/out")
        if out_dir.is_dir():
            name = f"{Path(audio_path).stem}_{tag}_{uuid4().hex[:8]}"
            (out_dir / f"{name}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            (out_dir / f"{name}.txt").write_text(
                result["full_text"], encoding="utf-8"
            )
        return result

    if model_choice == "Compare Both (Baseline vs Fine-Tuned)":
        base_res = _run_one("baseline")
        if _finetuned_available():
            ft_res = _run_one("finetuned")
            ft_html = render_searchable_html(ft_res["segments"], search_query)
            base_html = render_searchable_html(base_res["segments"], search_query)
            combined_html = (
                "<h3>Fine-Tuned Whisper-small</h3>"
                + ft_html
                + "<hr style='margin:16px 0;'/><h3>Baseline Pretrained Whisper-small</h3>"
                + base_html
            )
            stats = (
                f"Duration: {ft_res['duration_sec']}s | "
                f"Fine-tuned time: {ft_res['inference_time_sec']}s | "
                f"Baseline time: {base_res['inference_time_sec']}s"
            )
            terms = ", ".join(ft_res["english_terms"]) or "None detected"
            return combined_html, ft_res["full_text"], terms, stats, ft_res["segments"]
        else:
            html_out = (
                "<p style='color:#b45309;'><em>Fine-tuned model not found yet; showing Baseline only.</em></p>"
                + render_searchable_html(base_res["segments"], search_query)
            )
            stats = f"Duration: {base_res['duration_sec']}s | Baseline time: {base_res['inference_time_sec']}s"
            terms = ", ".join(base_res["english_terms"]) or "None detected"
            return html_out, base_res["full_text"], terms, stats, base_res["segments"]

    tag = "finetuned" if (model_choice.startswith("Fine-Tuned") and _finetuned_available()) else "baseline"
    res = _run_one(tag)
    html_out = render_searchable_html(res["segments"], search_query)
    stats = f"Model: {tag} | Audio duration: {res['duration_sec']}s | Inference time: {res['inference_time_sec']}s"
    terms = ", ".join(res["english_terms"]) or "None detected"
    return html_out, res["full_text"], terms, stats, res["segments"]


def filter_existing_segments(segments: List[Dict[str, Any]], query: str) -> str:
    return render_searchable_html(segments or [], query)


def load_eval_summary() -> Tuple[str, Optional[pd.DataFrame], Optional[str], Optional[str], Optional[str]]:
    eval_dir = resolve_path(CFG["evaluation"]["results_dir"])
    fig_dir = resolve_path(CFG["evaluation"]["figures_dir"])

    md_path = eval_dir / "evaluation_report.md"
    md_text = md_path.read_text(encoding="utf-8") if md_path.exists() else "Run `python -m src.evaluate` to generate evaluation metrics."

    ex_path = eval_dir / "error_analysis_examples.csv"
    ex_df = pd.read_csv(ex_path).head(25) if ex_path.exists() else None

    comp_fig = str(fig_dir / "model_comparison.png") if (fig_dir / "model_comparison.png").exists() else None
    err_fig = str(fig_dir / "error_breakdown.png") if (fig_dir / "error_breakdown.png").exists() else None
    train_fig = str(fig_dir / "training_curves.png") if (fig_dir / "training_curves.png").exists() else None
    return md_text, ex_df, comp_fig, err_fig, train_fig


def build_demo() -> gr.Blocks:
    default_choice = (
        "Fine-Tuned Whisper-small" if _finetuned_available() else "Baseline (openai/whisper-small)"
    )

    with gr.Blocks(title="Egyptian Arabic Lecture ASR — DSAI 456") as demo:
        gr.Markdown(
            "# Egyptian Arabic Lecture Transcription & Search\n"
            "Upload a university lecture recording (Egyptian Arabic + English technical terms) "
            "to transcribe it and search keywords across timestamped segments."
        )

        segments_state = gr.State([])

        with gr.Tab("Transcribe & Search Lecture"):
            with gr.Row():
                with gr.Column(scale=1):
                    audio_input = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Lecture Audio (MP3 / WAV / M4A)",
                    )
                    samples_dir = resolve_path("samples")
                    sample_files = sorted(
                        [str(p) for p in samples_dir.glob("*.*") if p.suffix.lower() in {".wav", ".mp3", ".m4a", ".ogg"}]
                    ) if samples_dir.exists() else []
                    data_dir = Path("/data")
                    if data_dir.is_dir():
                        sample_files += sorted(
                            str(p) for p in data_dir.rglob("*")
                            if p.is_file() and p.suffix.lower()
                            in {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
                        )
                    if sample_files:
                        gr.Examples(
                            examples=[[p] for p in sample_files],
                            inputs=[audio_input],
                            label="Sample Lecture Clips (Click to Load)",
                        )
                    model_choice = gr.Radio(
                        choices=[
                            "Fine-Tuned Whisper-small",
                            "Baseline (openai/whisper-small)",
                            "Compare Both (Baseline vs Fine-Tuned)",
                        ],
                        value=default_choice,
                        label="ASR Model",
                    )
                    transcribe_btn = gr.Button("Transcribe Lecture", variant="primary")
                    stats_box = gr.Textbox(label="Run Summary", interactive=False)
                    terms_box = gr.Textbox(label="Detected English Technical Terms", interactive=False)

                with gr.Column(scale=2):
                    search_box = gr.Textbox(
                        label="Search Inside Lecture Transcript",
                        placeholder="Type an Arabic word or English technical term (e.g., preprocessing, resolution, معالجة)...",
                    )
                    searchable_html = gr.HTML(label="Searchable Timestamped Transcript")
                    raw_transcript = gr.Textbox(label="Full Plain Text Transcript", lines=6)

            transcribe_btn.click(
                fn=transcribe_lecture_ui,
                inputs=[audio_input, model_choice, search_box],
                outputs=[searchable_html, raw_transcript, terms_box, stats_box, segments_state],
            )
            search_box.change(
                fn=filter_existing_segments,
                inputs=[segments_state, search_box],
                outputs=[searchable_html],
            )

        with gr.Tab("Evaluation Results & Error Analysis"):
            refresh_btn = gr.Button("Refresh Evaluation Artifacts")
            eval_md = gr.Markdown()
            with gr.Row():
                comp_img = gr.Image(label="Model Comparison")
                err_img = gr.Image(label="Error Breakdown")
            train_img = gr.Image(label="Fine-Tuning Training Curves")
            examples_table = gr.Dataframe(label="Sample Test Predictions & WER")

            refresh_btn.click(
                fn=load_eval_summary,
                outputs=[eval_md, examples_table, comp_img, err_img, train_img],
            )
            demo.load(
                fn=load_eval_summary,
                outputs=[eval_md, examples_table, comp_img, err_img, train_img],
            )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", CFG["demo"]["server_name"]),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", CFG["demo"]["server_port"])),
    )
