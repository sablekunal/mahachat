"""Lightweight TF-IDF + LogisticRegression fallback classifier for regional Marathi dialects."""

from __future__ import annotations

from functools import lru_cache
import pickle
import re
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd

from .config import DIALECT_MARKERS, PROCESSED_DATA_DIR, RAW_DATA_DIR, SDML_DISTRICT_TO_DIALECT

DIALECT_MODEL_PATH = PROCESSED_DATA_DIR / "dialect_clf.pkl"
_SDML_PREFIX_RE = re.compile(r"^\s*<\d+>\s*")


def train_dialect_classifier(
    max_per_dialect: int = 2500,
    output_path: Path = DIALECT_MODEL_PATH,
) -> Path:
    """Train TF-IDF (char_wb + word) + LogisticRegression dialect model on SDML + Standard Marathi."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion

    sdml_path = RAW_DATA_DIR / "sdml_narrations.csv"
    if not sdml_path.exists():
        raise FileNotFoundError(f"SDML dataset not found at {sdml_path}")

    df_sdml = pd.read_csv(sdml_path, low_memory=False)
    dev_cols = [c for c in df_sdml.columns if c.endswith("_devnagari")]

    # Use top 85% of narrations for training (reserving bottom 15% for unseen evaluation)
    cutoff = int(len(df_sdml) * 0.85)
    rows = []
    for _, row in df_sdml.iloc[:cutoff].iterrows():
        dist = str(row.get("district") or "").strip().replace("\u0261", "g")
        if dist not in SDML_DISTRICT_TO_DIALECT:
            continue
        _, dialect = SDML_DISTRICT_TO_DIALECT[dist]
        for col in dev_cols:
            val = row.get(col)
            if pd.isna(val):
                continue
            sent = _SDML_PREFIX_RE.sub("", str(val)).strip()
            if len(sent) >= 15 and len(sent.split()) >= 4:
                rows.append((sent, dialect))

    df_all = pd.DataFrame(rows, columns=["text", "dialect"]).drop_duplicates("text")
    balanced = [g.sample(n=min(max_per_dialect, len(g)), random_state=42) for _, g in df_all.groupby("dialect")]

    std_path = PROCESSED_DATA_DIR / "marathi_modified_corpus.csv"
    df_corp = pd.read_csv(std_path, encoding="utf-8-sig")
    std = (
        df_corp[df_corp["dialect"] == "Standard Marathi"][["text"]]
        .dropna()
        .drop_duplicates("text")
        .head(max_per_dialect)
        .copy()
    )
    std["dialect"] = "Standard Marathi"
    data = pd.concat(balanced + [std], ignore_index=True)

    feats = FeatureUnion(
        [
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), min_df=2, sublinear_tf=True)),
            ("word", TfidfVectorizer(analyzer="word", token_pattern=r"[\u0900-\u097F]+", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ]
    )
    X = feats.fit_transform(data["text"])
    clf = LogisticRegression(max_iter=1000, C=3.0, random_state=42)
    clf.fit(X, data["dialect"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump({"vectorizer": feats, "classifier": clf}, f)

    _load_model.cache_clear()
    return output_path


@lru_cache(maxsize=1)
def _load_model() -> Optional[dict]:
    if not DIALECT_MODEL_PATH.exists():
        return None
    with DIALECT_MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def predict_dialect_ml(text: str, min_confidence: float = 0.48) -> Optional[Tuple[str, str, float]]:
    """Predict (dialect, region, confidence) if ML model is available and confident."""
    bundle = _load_model()
    if bundle is None or not text.strip():
        return None

    vec = bundle["vectorizer"].transform([text])
    clf = bundle["classifier"]
    probs = clf.predict_proba(vec)[0]
    best_idx = int(probs.argmax())
    conf = float(probs[best_idx])
    dialect = str(clf.classes_[best_idx])
    if conf < min_confidence or dialect == "Standard Marathi":
        return None
    region = DIALECT_MARKERS.get(dialect, {}).get("region", "Maharashtra")
    return dialect, region, round(conf, 3)
