"""Unit tests for normalization, technical-term evaluation, and transcript search."""

from src.normalization import (
    extract_english_terms,
    normalize_arabic_standard,
    normalize_light,
    score_technical_terms,
    search_transcript_segments,
)
from src.transcriber import format_timestamp, render_searchable_html


def test_arabic_normalization_rules():
    raw = "الـ pre-processing أو الbasic؟ إزاي نعمل مُعَالَجَة للكلام ده!"
    light = normalize_light(raw)
    std = normalize_arabic_standard(raw)
    assert "pre-processing" in light
    assert "ال basic" in light
    assert "معالجه" in std
    assert "ازاي" in std


def test_extract_english_terms_handles_attached_arabic_prefix():
    text = "خدنا شوية pre-processing أو اللي بنسميهم الbasic text processing زي stemming و lemmatization"
    terms = extract_english_terms(text)
    assert "pre processing" in terms
    assert "basic" in terms
    assert "stemming" in terms
    assert "lemmatization" in terms
    # English stopwords should not appear as standalone technical terms
    assert "the" not in terms


def test_score_technical_terms_exact_and_missed():
    refs = ["الـ resolution و sampling details مهمين", "نستخدم stemming"]
    hyps = ["ال resolution و details", "نستخدم streaming"]
    res = score_technical_terms(refs, hyps)
    # ref terms: resolution, sampling, details, stemming (4 total); matched: resolution, details (2)
    assert res["total_ref_terms"] == 4
    assert res["total_matched_terms"] == 2
    assert res["tech_term_recall_pct"] == 50.0


def test_search_transcript_segments_and_html():
    segments = [
        {"segment_id": 0, "start_str": "00:00", "end_str": "00:28", "text": "النهارده هنتكلم عن الـ preprocessing"},
        {"segment_id": 1, "start_str": "00:26", "end_str": "00:54", "text": "وبعدين ندخل في stemming و lemmatization"},
    ]
    matches = search_transcript_segments(segments, "stemming")
    assert len(matches) == 1
    assert matches[0]["segment_id"] == 1

    html_out = render_searchable_html(segments, "stemming")
    assert "<mark" in html_out
    assert "Found in <strong>1</strong> of 2 segment(s)" in html_out


def test_format_timestamp():
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(75) == "01:15"
    assert format_timestamp(3665) == "01:01:05"
