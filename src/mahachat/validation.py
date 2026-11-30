"""Stage 5 & Stage 6: Automated Corpus Correctness Checks & Benchmarking."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd

from .config import BENCHMARK_BASELINES, CORPUS_COLUMNS, OUTPUTS_DIR


def validate_corpus_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Run automated correctness checks: schema, Unicode NFC, nulls, and duplicates."""
    missing_cols = [col for col in CORPUS_COLUMNS if col not in df.columns]
    null_texts = int(df["text"].isna().sum()) if "text" in df.columns else len(df)
    empty_texts = (
        int((df["text"].astype(str).str.strip() == "").sum())
        if "text" in df.columns
        else len(df)
    )
    exact_duplicates = (
        int(df["text"].duplicated().sum()) if "text" in df.columns else 0
    )

    non_nfc_count = 0
    if "text" in df.columns:
        for val in df["text"].dropna().astype(str):
            if unicodedata.normalize("NFC", val) != val:
                non_nfc_count += 1

    quality_out_of_range = 0
    if "quality_score" in df.columns:
        scores = pd.to_numeric(df["quality_score"], errors="coerce")
        quality_out_of_range = int(((scores < 0.0) | (scores > 1.0) | scores.isna()).sum())

    passed = (
        len(missing_cols) == 0
        and null_texts == 0
        and empty_texts == 0
        and exact_duplicates == 0
        and non_nfc_count == 0
        and quality_out_of_range == 0
        and len(df) > 0
    )

    return {
        "passed": passed,
        "row_count": len(df),
        "missing_columns": missing_cols,
        "null_texts": null_texts,
        "empty_texts": empty_texts,
        "exact_duplicates": exact_duplicates,
        "non_nfc_unicode_count": non_nfc_count,
        "quality_out_of_range_count": quality_out_of_range,
    }


def compute_corpus_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute Stage 5 corpus statistics and benchmark comparison against AI4Bharat IndicNLP."""
    texts = df["text"].dropna().astype(str).tolist() if "text" in df.columns else []
    tokens = [tok for txt in texts for tok in txt.split()]
    vocab = set(tokens)

    region_dist = (
        df["region"].value_counts().to_dict() if "region" in df.columns else {}
    )
    dialect_dist = (
        df["dialect"].value_counts().to_dict() if "dialect" in df.columns else {}
    )
    sentence_type_dist = (
        df["sentence_type"].value_counts().to_dict()
        if "sentence_type" in df.columns
        else {}
    )
    lang_cat_dist = (
        df["language_category"].value_counts().to_dict()
        if "language_category" in df.columns
        else {}
    )
    avg_quality = (
        round(float(pd.to_numeric(df["quality_score"], errors="coerce").mean()), 3)
        if "quality_score" in df.columns and len(df) > 0
        else 0.0
    )
    dialect_preserved_pct = (
        round(float(df["dialect_preserved"].astype(bool).mean() * 100), 2)
        if "dialect_preserved" in df.columns and len(df) > 0
        else 0.0
    )

    return {
        "valid_sentence_count": len(texts),
        "total_tokens": len(tokens),
        "vocabulary_size": len(vocab),
        "type_token_ratio": round(len(vocab) / len(tokens), 4) if tokens else 0.0,
        "avg_tokens_per_sentence": round(len(tokens) / len(texts), 2) if texts else 0.0,
        "avg_quality_score": avg_quality,
        "dialect_preserved_pct": dialect_preserved_pct,
        "region_distribution": region_dist,
        "dialect_distribution": dialect_dist,
        "sentence_type_distribution": sentence_type_dist,
        "language_category_distribution": lang_cat_dist,
        "baselines": BENCHMARK_BASELINES,
    }


def generate_validation_report(
    df: pd.DataFrame, output_path: Path | None = None
) -> Dict[str, Any]:
    """Run validation + metrics and save JSON report to outputs/."""
    report = {
        "validation": validate_corpus_dataframe(df),
        "metrics": compute_corpus_metrics(df),
    }
    target = output_path or (OUTPUTS_DIR / "corpus_validation_report.json")
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
