"""Text normalization and English technical-term extraction for Egyptian Arabic lectures."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

# Arabic diacritics (harakat / tashkeel) + superscript alef
ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL_RE = re.compile(r"\u0640+")

# Punctuation & symbols (keep Arabic letters, Latin letters, digits, whitespace, hyphens inside words)
PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06FF-]", flags=re.UNICODE)
MULTI_SPACE_RE = re.compile(r"\s+")

# Split attached Arabic single-letter / 'ال' prefixes before Latin characters (e.g., "الbasic" -> "ال basic")
AR_LATIN_BOUNDARY_RE = re.compile(r"([\u0600-\u06FF])([A-Za-z])")
LATIN_AR_BOUNDARY_RE = re.compile(r"([A-Za-z])([\u0600-\u06FF])")

# English token / phrase patterns
ENGLISH_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-'+/][A-Za-z0-9]+)*")
ENGLISH_PHRASE_RE = re.compile(
    r"\b[A-Za-z][A-Za-z0-9-]*(?:\s+[A-Za-z][A-Za-z0-9-]*)*\b"
)

# Common English conversational stopwords that are NOT technical terms when standing alone
ENGLISH_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "by", "with", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "can",
    "could", "should", "may", "might", "must", "this", "that", "these", "those",
    "it", "its", "we", "you", "they", "he", "she", "i", "me", "my", "our",
    "your", "their", "so", "not", "no", "yes", "ok", "okay", "uh", "um", "ah",
    "oh", "well", "just", "very", "more", "most", "some", "any", "all", "one",
    "two", "three", "four", "five", "first", "second", "next", "last", "here",
    "there", "now", "then", "than", "what", "which", "who", "how", "when", "where",
    "why", "up", "down", "out", "off", "over", "under", "into", "about",
}

# Common Arabic filler words observed in lecture transcripts (e.g., "ااا")
ARABIC_FILLER_RE = re.compile(r"\b[اآأإ]{2,}\b")


def normalize_light(text: str) -> str:
    """Light normalization: lowercase Latin, remove diacritics/tatweel/punctuation, collapse spaces."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = ARABIC_DIACRITICS_RE.sub("", s)
    s = TATWEEL_RE.sub("", s)
    s = AR_LATIN_BOUNDARY_RE.sub(r"\1 \2", s)
    s = LATIN_AR_BOUNDARY_RE.sub(r"\1 \2", s)
    s = s.lower()
    s = PUNCT_RE.sub(" ", s)
    # Remove standalone hyphens not inside words
    s = re.sub(r"(?<!\w)-|-(?!\w)", " ", s)
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def normalize_arabic_standard(text: str, normalize_fillers: bool = False) -> str:
    """Standard Egyptian-Arabic + English normalization for ASR evaluation.

    Rules documented in README / audit report:
    1. Apply light normalization (NFKC, strip tashkeel/tatweel, separate mixed Arabic-Latin boundaries, lowercase English, strip punctuation).
    2. Normalize Alef variants (أ، إ، آ، ٱ -> ا).
    3. Normalize Teh Marbuta (ة -> ه) and Alef Maksura (ى -> ي).
    4. Optionally remove hesitation fillers like 'ااا'.
    """
    s = normalize_light(text)
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ة", "ه").replace("ى", "ي")
    if normalize_fillers:
        s = ARABIC_FILLER_RE.sub(" ", s)
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def normalize_english_term(term: str) -> str:
    """Normalize an English technical term for robust matching."""
    t = unicodedata.normalize("NFKC", str(term)).lower().strip()
    t = t.replace("-", " ")
    t = re.sub(r"[^\w\s]", " ", t)
    t = MULTI_SPACE_RE.sub(" ", t).strip()
    return t


def extract_english_terms(text: str, include_phrases: bool = False) -> List[str]:
    """Extract English technical tokens (or phrases) from code-switched lecture text.

    Splits attached Arabic prefixes (e.g., 'الbasic' -> 'basic') before matching.
    Excludes pure stopwords and single-character tokens unless length >= 2.
    """
    if not text:
        return []
    separated = AR_LATIN_BOUNDARY_RE.sub(r"\1 \2", str(text))
    separated = LATIN_AR_BOUNDARY_RE.sub(r"\1 \2", separated)

    if include_phrases:
        candidates = ENGLISH_PHRASE_RE.findall(separated)
    else:
        candidates = ENGLISH_TOKEN_RE.findall(separated)

    terms: List[str] = []
    for cand in candidates:
        norm = normalize_english_term(cand)
        if not norm or len(norm) < 2:
            continue
        if norm in ENGLISH_STOPWORDS:
            continue
        # For phrases, skip if every word is a stopword
        words = norm.split()
        if all(w in ENGLISH_STOPWORDS for w in words):
            continue
        terms.append(norm)
    return terms


def score_technical_terms(
    references: Sequence[str],
    hypotheses: Sequence[str],
    reference_term_lists: Sequence[Sequence[str]] | None = None,
) -> Dict[str, object]:
    """Evaluate English technical-term accuracy between reference and predicted transcripts.

    Uses either pre-annotated `reference_term_lists` (from the fixed test annotation file)
    or extracts English technical terms from each reference transcript.
    """
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length")

    total_ref_terms = 0
    total_matched_terms = 0
    total_hyp_terms = 0
    utterance_accuracies: List[float] = []
    missed_counter: Counter = Counter()
    matched_counter: Counter = Counter()
    ref_counter: Counter = Counter()

    for idx, (ref, hyp) in enumerate(zip(references, hypotheses)):
        if reference_term_lists is not None:
            ref_terms = [normalize_english_term(t) for t in reference_term_lists[idx] if normalize_english_term(t)]
        else:
            ref_terms = extract_english_terms(ref, include_phrases=False)

        hyp_norm = normalize_english_term(AR_LATIN_BOUNDARY_RE.sub(r"\1 \2", str(hyp)))
        hyp_tokens = extract_english_terms(hyp, include_phrases=False)
        hyp_token_counts = Counter(hyp_tokens)

        total_hyp_terms += len(hyp_tokens)

        if not ref_terms:
            continue

        matched_in_utt = 0
        # Track token multiset consumption for single tokens; substring match for multi-word terms
        remaining_hyp_counts = Counter(hyp_token_counts)
        for term in ref_terms:
            ref_counter[term] += 1
            total_ref_terms += 1
            is_match = False
            if " " in term:
                # Phrase match on normalized hypothesis string
                if f" {term} " in f" {hyp_norm} ":
                    is_match = True
            else:
                if remaining_hyp_counts[term] > 0:
                    remaining_hyp_counts[term] -= 1
                    is_match = True
            if is_match:
                matched_in_utt += 1
                total_matched_terms += 1
                matched_counter[term] += 1
            else:
                missed_counter[term] += 1

        utterance_accuracies.append(matched_in_utt / len(ref_terms))

    micro_recall = (total_matched_terms / total_ref_terms) if total_ref_terms > 0 else 0.0
    macro_accuracy = (
        sum(utterance_accuracies) / len(utterance_accuracies)
        if utterance_accuracies
        else 0.0
    )

    return {
        "total_ref_terms": total_ref_terms,
        "total_matched_terms": total_matched_terms,
        "total_hyp_english_tokens": total_hyp_terms,
        "utterances_with_terms": len(utterance_accuracies),
        "tech_term_recall_pct": round(100.0 * micro_recall, 2),
        "tech_term_macro_accuracy_pct": round(100.0 * macro_accuracy, 2),
        "top_missed_terms": missed_counter.most_common(20),
        "top_matched_terms": matched_counter.most_common(20),
        "top_reference_terms": ref_counter.most_common(20),
    }


def search_transcript_segments(
    segments: Sequence[Dict[str, object]],
    query: str,
) -> List[Dict[str, object]]:
    """Search transcribed lecture segments for a keyword or phrase (Arabic or English).

    Matches both raw lowercase and standard Arabic-normalized forms so searches like
    'معالجه' or 'معالجة' or 'pre-processing' work seamlessly.
    """
    q_raw = (query or "").strip().lower()
    q_norm = normalize_arabic_standard(query or "")
    if not q_raw and not q_norm:
        return []

    matches: List[Dict[str, object]] = []
    for seg in segments:
        text = str(seg.get("text", ""))
        text_norm = normalize_arabic_standard(text)
        if (q_raw and q_raw in text.lower()) or (q_norm and q_norm in text_norm):
            matches.append(dict(seg))
    return matches
