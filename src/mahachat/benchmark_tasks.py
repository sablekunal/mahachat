"""Stage 6 Evaluation: Test the AI wrapper on labeled MarathiNLP tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .config import OUTPUTS_DIR
from .llm_wrapper import MarathiLLMWrapper


def evaluate_classification_task(
    wrapper: MarathiLLMWrapper,
    corpus_df: pd.DataFrame,
    task: str = "sentiment",
    sample_size: int = 10,
    use_corpus_grounding: bool = True,
) -> Dict[str, Any]:
    """Evaluate the LLM wrapper on a labeled MarathiNLP task subset."""
    subset = corpus_df.copy()
    if "task" in subset.columns:
        task_rows = subset[subset["task"] == task]
        if not task_rows.empty:
            subset = task_rows

    if "original_label" in subset.columns:
        subset = subset[subset["original_label"].astype(str).str.strip() != ""]

    if sample_size < len(subset) and "original_label" in subset.columns and subset["original_label"].nunique() > 1:
        # Stratified round-robin sampling so sorted datasets do not collapse to a single class
        groups = [
            g.sample(frac=1.0, random_state=42)
            for _, g in subset.groupby("original_label", sort=True)
        ]
        selected_rows = []
        idx = 0
        while len(selected_rows) < sample_size:
            added = False
            for g in groups:
                if idx < len(g) and len(selected_rows) < sample_size:
                    selected_rows.append(g.iloc[idx])
                    added = True
            if not added:
                break
            idx += 1
        subset = pd.DataFrame(selected_rows)
    else:
        subset = subset.head(sample_size)
    if subset.empty:
        return {
            "task": task,
            "evaluated_count": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "errors": 0,
            "details": [],
        }

    y_true: List[str] = []
    y_pred: List[str] = []
    details: List[Dict[str, Any]] = []
    errors = 0

    for _, row in subset.iterrows():
        text = str(row["text"])
        expected = str(row["original_label"]).strip().lower()
        res = wrapper.run_task(
            task=task,
            user_input=text,
            use_corpus_grounding=use_corpus_grounding,
        )
        if res.get("error"):
            errors += 1
            pred = "error"
        else:
            parsed = res.get("parsed") or {}
            pred = str(parsed.get("label", "unknown")).strip().lower()

        y_true.append(expected)
        y_pred.append(pred)
        details.append(
            {
                "id": row.get("id", ""),
                "text": text,
                "expected": expected,
                "predicted": pred,
                "correct": expected == pred,
                "latency_ms": res.get("latency_ms", 0.0),
                "error": res.get("error"),
            }
        )

    acc = round(float(accuracy_score(y_true, y_pred)), 4) if y_true else 0.0
    macro_f1 = (
        round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
        if y_true
        else 0.0
    )

    report = {
        "task": task,
        "provider": wrapper.provider,
        "model": wrapper.model,
        "grounded": use_corpus_grounding,
        "evaluated_count": len(y_true),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "errors": errors,
        "details": details,
    }

    out_path = OUTPUTS_DIR / f"eval_{task}_{wrapper.provider}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
