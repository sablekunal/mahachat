"""Stage 2 & Stage 4: Marathi Text Preprocessing, Normalization, Dialect Preservation & Annotation."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

from .config import DIALECT_MARKERS

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
ALPHA_RE = re.compile(r"[A-Za-z\u0900-\u097F]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#(\S+)")
MULTI_SPACE_RE = re.compile(r"\s+")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:।])")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")

# Lightweight spam/boilerplate and offensive filter patterns
SPAM_PATTERNS = [
    re.compile(r"\b(buy now|click here|free money|subscribe now|lottery)\b", re.IGNORECASE),
    re.compile(r"(.)\1{6,}"),  # 7+ repeated identical characters
]
OFFENSIVE_KEYWORDS = {
    "भडवा", "मादरचोद", "बहनचोद", "रांड", "झवाड्या",
}


@dataclass
class PreprocessingStats:
    total_raw: int = 0
    filtered_empty: int = 0
    filtered_spam: int = 0
    filtered_non_marathi: int = 0
    filtered_offensive: int = 0
    filtered_exact_dup: int = 0
    filtered_near_dup: int = 0
    dialect_preserved_count: int = 0
    valid_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        total_dups = self.filtered_exact_dup + self.filtered_near_dup
        dup_rate = round((total_dups / self.total_raw) * 100, 2) if self.total_raw else 0.0
        clean_pct = round((self.valid_count / self.total_raw) * 100, 2) if self.total_raw else 0.0
        return {
            "total_raw": self.total_raw,
            "filtered_empty": self.filtered_empty,
            "filtered_spam": self.filtered_spam,
            "filtered_non_marathi": self.filtered_non_marathi,
            "filtered_offensive": self.filtered_offensive,
            "filtered_exact_dup": self.filtered_exact_dup,
            "filtered_near_dup": self.filtered_near_dup,
            "duplicate_reduction_rate_pct": dup_rate,
            "dialect_preserved_count": self.dialect_preserved_count,
            "valid_count": self.valid_count,
            "clean_data_percentage": clean_pct,
        }


def devanagari_ratio(text: str) -> float:
    """Return the fraction of alphabetic characters that are Devanagari."""
    alpha_chars = ALPHA_RE.findall(text)
    if not alpha_chars:
        return 0.0
    deva_chars = DEVANAGARI_RE.findall(text)
    return len(deva_chars) / len(alpha_chars)


def detect_dialect_and_region(
    text: str,
    hint_region: Optional[str] = None,
    hint_dialect: Optional[str] = None,
) -> Tuple[str, str, bool]:
    """Detect regional Marathi dialect markers; return (region, dialect, dialect_preserved)."""
    if hint_dialect and hint_dialect.lower() not in ("", "standard", "unknown"):
        region = hint_region or "Maharashtra"
        return region, hint_dialect, True

    for dialect_name, info in DIALECT_MARKERS.items():
        for marker in info["markers"]:
            if marker in text:
                return info["region"], dialect_name, True

    return hint_region or "Standard / Pan-Maharashtra", "Standard Marathi", False


def normalize_unicode_and_whitespace(text: str, preserve_dialect: bool = False) -> str:
    """Apply Unicode NFC, remove zero-width chars, and standardize punctuation/whitespace."""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = URL_RE.sub("", cleaned)
    cleaned = MENTION_RE.sub("", cleaned)
    cleaned = HASHTAG_RE.sub(r"\1", cleaned)
    cleaned = cleaned.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    cleaned = SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = MULTI_SPACE_RE.sub(" ", cleaned).strip()

    if not preserve_dialect:
        # Standardize repeated punctuation (e.g., '!!!' -> '!')
        cleaned = re.sub(r"([!?।.])\1+", r"\1", cleaned)

    return cleaned


def classify_sentence_type(text: str, default_type: str = "declarative") -> str:
    """Infer sentence_type from punctuation and structure."""
    if "?" in text or text.endswith(("का", "काय", "कसे", "कोण", "कुठे", "केव्हा")):
        return "interrogative"
    if "!" in text:
        return "exclamatory"
    if default_type and default_type != "declarative":
        return default_type
    return "declarative"


def classify_language_category(text: str, dialect_preserved: bool) -> str:
    """Categorize text as standard_marathi, dialectal_marathi, or code_mixed_marathi."""
    ratio = devanagari_ratio(text)
    if dialect_preserved:
        return "dialectal_marathi"
    if 0.35 <= ratio < 0.85:
        return "code_mixed_marathi"
    return "standard_marathi"


def compute_quality_score(text: str, deva_ratio: float, dialect_preserved: bool) -> float:
    """Compute a 0.0-1.0 quality score based on length, script purity, and punctuation."""
    words = text.split()
    length_score = min(len(words) / 8.0, 1.0) * 0.35
    purity_score = deva_ratio * 0.45
    punct_score = 0.20 if text.endswith((".", "।", "?", "!")) or len(words) >= 4 else 0.10
    bonus = 0.05 if dialect_preserved else 0.0
    return round(min(length_score + purity_score + punct_score + bonus, 1.0), 3)


def _char_ngrams(text: str, n: int = 4) -> Set[str]:
    compact = re.sub(r"\s+", " ", text.lower()).strip()
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class MarathiPreprocessor:
    """Configurable preprocessing pipeline implementing FF_180 Stages 2 & 4."""

    def __init__(
        self,
        min_deva_ratio: float = 0.35,
        min_chars: int = 5,
        near_dup_threshold: float = 0.88,
        filter_offensive: bool = True,
    ) -> None:
        self.min_deva_ratio = min_deva_ratio
        self.min_chars = min_chars
        self.near_dup_threshold = near_dup_threshold
        self.filter_offensive = filter_offensive

    def process_records(
        self,
        records: List[Dict[str, Any]],
        default_source: str = "custom",
        default_task: str = "general",
        default_sentence_type: str = "declarative",
    ) -> Tuple[List[Dict[str, Any]], PreprocessingStats]:
        stats = PreprocessingStats(total_raw=len(records))
        seen_hashes: Set[str] = set()
        seen_ngrams: List[Set[str]] = []
        processed: List[Dict[str, Any]] = []

        for idx, rec in enumerate(records):
            raw_text = str(rec.get("text") or "").strip()
            if not raw_text or len(raw_text) < self.min_chars:
                stats.filtered_empty += 1
                continue

            if any(pat.search(raw_text) for pat in SPAM_PATTERNS):
                stats.filtered_spam += 1
                continue

            if self.filter_offensive and any(kw in raw_text for kw in OFFENSIVE_KEYWORDS):
                stats.filtered_offensive += 1
                continue

            # Dialect preservation branch before aggressive normalization
            region, dialect, dialect_preserved = detect_dialect_and_region(
                raw_text,
                hint_region=rec.get("region"),
                hint_dialect=rec.get("dialect"),
            )

            cleaned = normalize_unicode_and_whitespace(raw_text, preserve_dialect=dialect_preserved)
            if not cleaned or len(cleaned) < self.min_chars:
                stats.filtered_empty += 1
                continue

            ratio = devanagari_ratio(cleaned)
            if ratio < self.min_deva_ratio:
                stats.filtered_non_marathi += 1
                continue

            text_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
            if text_hash in seen_hashes:
                stats.filtered_exact_dup += 1
                continue

            grams = _char_ngrams(cleaned)
            # Compare against recent window for O(N) scalability on large datasets
            is_near_dup = any(
                jaccard_similarity(grams, prev) >= self.near_dup_threshold
                for prev in seen_ngrams[-300:]
            )
            if is_near_dup:
                stats.filtered_near_dup += 1
                continue

            seen_hashes.add(text_hash)
            seen_ngrams.append(grams)

            if dialect_preserved:
                stats.dialect_preserved_count += 1

            sentence_type = rec.get("sentence_type") or classify_sentence_type(
                cleaned, default_type=default_sentence_type
            )
            lang_cat = rec.get("language_category") or classify_language_category(
                cleaned, dialect_preserved=dialect_preserved
            )
            quality_score = compute_quality_score(cleaned, ratio, dialect_preserved)

            processed.append(
                {
                    "id": rec.get("id") or f"{default_source}_{idx:06d}",
                    "text": cleaned,
                    "raw_text": raw_text,
                    "region": region,
                    "dialect": dialect,
                    "sentence_type": sentence_type,
                    "quality_score": quality_score,
                    "language_category": lang_cat,
                    "dialect_preserved": dialect_preserved,
                    "source_dataset": rec.get("source_dataset") or default_source,
                    "task": rec.get("task") or default_task,
                    "original_label": str(rec.get("original_label", "")),
                }
            )

        stats.valid_count = len(processed)
        return processed, stats
