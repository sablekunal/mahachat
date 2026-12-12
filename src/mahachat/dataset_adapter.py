"""Stage 3 & L3Cube MarathiNLP Modifier: Load, adapt, annotate, and export CSV/JSONL."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from .config import (
    CORPUS_COLUMNS,
    CORPUS_LEVELS,
    L3CUBE_DATASETS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SDML_DISTRICT_TO_DIALECT,
    SDML_NARRATIONS_URL,
)
from .preprocessing import MarathiPreprocessor, PreprocessingStats

# Curated fallback samples (used only if HuggingFace is unreachable or in offline mode)
OFFLINE_SAMPLE_RECORDS: Dict[str, List[Dict[str, Any]]] = {
    "mahasent": [
        {"text": "पुण्यातील नवीन मेट्रो सेवा खरोखरच खूप सोयीस्कर आणि स्वच्छ आहे!", "original_label": "positive", "region": "Western Maharashtra", "dialect": "Standard Marathi"},
        {"text": "आजचा चित्रपट मला अजिबात आवडला नाही, वेळ वाया गेला.", "original_label": "negative"},
        {"text": "कार्यक्रम वेळेवर सुरू झाला आणि सर्व व्यवस्था सामान्य होती.", "original_label": "neutral"},
        {"text": "कोकणातला पाऊस आणि गरमागरम वडे म्हणजे लय भारी बेत!", "original_label": "positive", "region": "Konkan", "dialect": "Malvani"},
        {"text": "माका तर हा नवीन रस्ता लय आवडलो आसा, प्रवास सोपा झालो.", "original_label": "positive"},
        {"text": "काऊन बे, आज गाडी इतकी उशिरा काहून राह्यली?", "original_label": "negative"},
    ],
    "mahanews": [
        {"text": "महाराष्ट्र सरकारने शेतकऱ्यांसाठी नवीन सिंचन योजना जाहीर केली आहे.", "original_label": "state"},
        {"text": "भारतीय क्रिकेट संघाने अंतिम सामन्यात शानदार विजय मिळवला.", "original_label": "sports"},
        {"text": "कृत्रिम बुद्धिमत्तेचा वापर आता मराठी भाषेतील संशोधनातही वेगाने वाढत आहे.", "original_label": "technology"},
        {"text": "नागपूरमध्ये विदर्भ साहित्य संमेलनाचे भव्य आयोजन करण्यात आले आहे.", "original_label": "entertainment"},
    ],
    "mahahate": [
        {"text": "सर्व नागरिकांनी शांतता आणि सलोखा राखणे अत्यंत आवश्यक आहे.", "original_label": "non_hate"},
        {"text": "विविध प्रदेशातील मराठी बोलीभाषा आपल्या संस्कृतीचा अनमोल ठेवा आहेत.", "original_label": "non_hate"},
    ],
}


_SDML_PREFIX_RE = re.compile(r"^\s*<\d+>\s*")


def load_sdml_narrations(limit: Optional[int] = 1000) -> Tuple[List[Dict[str, Any]], str]:
    """Load real regional Marathi dialect sentences from SDML (sdml.ac.in/csv/narrations.csv)."""
    raw_file = RAW_DATA_DIR / "sdml_narrations.csv"
    if not raw_file.exists():
        import requests

        resp = requests.get(SDML_NARRATIONS_URL, timeout=30)
        resp.raise_for_status()
        raw_file.write_bytes(resp.content)

    df = pd.read_csv(raw_file, low_memory=False)
    dev_cols = [c for c in df.columns if c.endswith("_devnagari")]

    # Bucket sentences by target dialect so all 5 regional dialects are represented evenly
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "Varhadi": [],
        "Malvani": [],
        "Ahirani": [],
        "Marathwada": [],
        "Kolhapuri": [],
    }

    for row_idx, row in df.iterrows():
        raw_dist = str(row.get("district") or "").strip().replace("\u0261", "g")
        if raw_dist not in SDML_DISTRICT_TO_DIALECT:
            continue
        region, dialect = SDML_DISTRICT_TO_DIALECT[raw_dist]
        taluka = str(row.get("taluka") or "").strip().replace("\u0261", "g")
        village = str(row.get("village") or "").strip().replace("\u0261", "g")

        for col in dev_cols:
            val = row.get(col)
            if pd.isna(val):
                continue
            sent = _SDML_PREFIX_RE.sub("", str(val)).strip()
            if len(sent) < 10 or len(sent.split()) < 3:
                continue
            sent_num = col.split("_", 1)[0]
            buckets[dialect].append(
                {
                    "id": f"sdml_{raw_dist.lower()}_{row_idx:04d}_{sent_num}",
                    "text": sent,
                    "region": region,
                    "dialect": dialect,
                    "original_label": f"{raw_dist}/{taluka}/{village}",
                    "source_dataset": "sdml.ac.in/narrations",
                    "task": "dialect_narration",
                }
            )

    if limit is None:
        combined = [rec for recs in buckets.values() for rec in recs]
    else:
        # Round-robin balanced selection across all 5 dialects
        combined = []
        per_dialect = max(limit // len(buckets), 1)
        for recs in buckets.values():
            combined.extend(recs[:per_dialect])
        # Top up if limit isn't divisible by 5
        idx = 0
        dialect_names = list(buckets.keys())
        while len(combined) < limit:
            d = dialect_names[idx % len(dialect_names)]
            pos = per_dialect + (idx // len(dialect_names))
            if pos < len(buckets[d]):
                combined.append(buckets[d][pos])
            idx += 1
            if idx > limit * 2:
                break

    return combined[:limit] if limit is not None else combined, "sdml:sdml.ac.in/narrations"


def load_l3cube_dataset(
    dataset_key: str,
    split: str = "test",
    limit: Optional[int] = 200,
    allow_offline_fallback: bool = True,
) -> Tuple[List[Dict[str, Any]], str]:
    """Load a dataset from l3cube-pune/MarathiNLP or SDML, with offline fallback."""
    key = dataset_key.lower()
    if key == "sdml":
        return load_sdml_narrations(limit=limit)
    if key not in L3CUBE_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_key}'. Available: {list(L3CUBE_DATASETS.keys())}")

    meta = L3CUBE_DATASETS[key]
    hf_id = meta["hf_id"]
    text_col = meta["text_col"]
    label_col = meta["label_col"]
    label_map = meta["label_map"]

    # 1. Try direct GitHub raw CSV/XLSX from l3cube-pune/MarathiNLP if configured
    github_urls = meta.get("github_raw", {})
    if split in github_urls:
        try:
            raw_url = github_urls[split]
            df_raw = pd.read_excel(raw_url) if raw_url.lower().endswith(".xlsx") else pd.read_csv(raw_url)
            # Normalize column lookup case-insensitively
            col_lookup = {c.lower(): c for c in df_raw.columns}
            actual_text_col = next(
                (col_lookup[c] for c in (text_col.lower(), "marathi_text", "marathi_sentence", "text", "tweet", "sentence", "headline", "news") if c in col_lookup),
                None,
            )
            actual_label_col = next(
                (col_lookup[c] for c in (label_col.lower(), "label", "sentiment") if c in col_lookup),
                None,
            )
            if limit is not None:
                if actual_label_col and 1 < df_raw[actual_label_col].nunique() <= 20:
                    n_classes = df_raw[actual_label_col].nunique()
                    per_cls = max(limit // n_classes, 1)
                    grouped = df_raw.groupby(actual_label_col, sort=False).head(per_cls)
                    # Top up if division remainder leaves fewer than `limit` rows
                    if len(grouped) < limit:
                        remaining = df_raw.drop(index=grouped.index).head(limit - len(grouped))
                        df_raw = pd.concat([grouped, remaining]).head(limit)
                    else:
                        df_raw = grouped.head(limit)
                else:
                    df_raw = df_raw.head(limit)
            records: List[Dict[str, Any]] = []
            for i, row in df_raw.iterrows():
                text_val = row.get(actual_text_col, "") if actual_text_col else ""
                raw_label = row.get(actual_label_col, "") if actual_label_col else ""
                mapped_label = label_map.get(raw_label, raw_label)
                records.append(
                    {
                        "id": f"{key}_{split}_{i:06d}",
                        "text": str(text_val),
                        "original_label": str(mapped_label),
                        "source_dataset": f"github:l3cube-pune/MarathiNLP/{key}",
                        "task": meta["task"],
                    }
                )
            return records, f"github:l3cube-pune/MarathiNLP/{key}:{split}"
        except Exception:
            pass

    # 2. Try Hugging Face Hub
    try:
        from datasets import load_dataset

        ds = load_dataset(hf_id, split=split)
        if limit is not None:
            ds = ds.select(range(min(limit, len(ds))))

        records: List[Dict[str, Any]] = []
        for i, row in enumerate(ds):
            text_val = row.get(text_col) or row.get("sentence") or row.get("tweet") or ""
            raw_label = row.get(label_col, "")
            mapped_label = label_map.get(raw_label, raw_label)
            records.append(
                {
                    "id": f"{key}_{split}_{i:06d}",
                    "text": str(text_val),
                    "original_label": str(mapped_label),
                    "source_dataset": hf_id,
                    "task": meta["task"],
                }
            )
        return records, f"huggingface:{hf_id}:{split}"
    except Exception as exc:
        if not allow_offline_fallback or key not in OFFLINE_SAMPLE_RECORDS:
            raise RuntimeError(f"Failed to load {hf_id} ({split}): {exc}") from exc

        fallback = []
        for i, row in enumerate(OFFLINE_SAMPLE_RECORDS[key]):
            fallback.append(
                {
                    "id": f"{key}_fallback_{i:06d}",
                    "text": row["text"],
                    "original_label": row.get("original_label", ""),
                    "region": row.get("region"),
                    "dialect": row.get("dialect"),
                    "source_dataset": f"{hf_id} (offline-sample)",
                    "task": meta["task"],
                }
            )
        return fallback, f"offline_fallback:{hf_id}"


def load_custom_records(file_path: Path) -> List[Dict[str, Any]]:
    """Load custom Marathi records from CSV or JSONL."""
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)
        return df.to_dict(orient="records")
    if file_path.suffix.lower() in (".jsonl", ".ndjson"):
        records = []
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records
    raise ValueError("Unsupported file format. Use .csv or .jsonl")


def build_modified_corpus(
    dataset_keys: List[str],
    split: str = "test",
    limit_per_dataset: Optional[int] = 100,
    custom_file: Optional[Path] = None,
    output_stem: str = "marathi_modified_corpus",
    filter_offensive: bool = True,
) -> Dict[str, Any]:
    """Modify L3Cube datasets to project requirements, annotate, and export CSV & JSONL."""
    preprocessor = MarathiPreprocessor(filter_offensive=filter_offensive)
    all_raw: List[Dict[str, Any]] = []
    sources_used: List[str] = []

    for key in dataset_keys:
        recs, src = load_l3cube_dataset(key, split=split, limit=limit_per_dataset)
        all_raw.extend(recs)
        sources_used.append(src)

    if custom_file is not None:
        custom_recs = load_custom_records(custom_file)
        all_raw.extend(custom_recs)
        sources_used.append(f"custom:{custom_file.name}")

    cleaned_records, stats = preprocessor.process_records(all_raw, default_source="l3cube_modified")

    df = pd.DataFrame(cleaned_records, columns=CORPUS_COLUMNS)
    csv_path = PROCESSED_DATA_DIR / f"{output_stem}.csv"
    jsonl_path = PROCESSED_DATA_DIR / f"{output_stem}.jsonl"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in cleaned_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "sources": sources_used,
        "stats": stats.to_dict(),
        "csv_path": str(csv_path),
        "jsonl_path": str(jsonl_path),
        "record_count": len(cleaned_records),
    }


def load_processed_corpus(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the modified corpus CSV or JSONL into a DataFrame."""
    target = path or (PROCESSED_DATA_DIR / "marathi_modified_corpus.csv")
    if not target.exists():
        raise FileNotFoundError(
            f"Processed corpus not found at {target}. Run preprocessing first."
        )
    if target.suffix.lower() == ".jsonl":
        return pd.read_json(target, lines=True)
    return pd.read_csv(target, encoding="utf-8-sig")


def load_corpus_by_level(level: str = "D") -> pd.DataFrame:
    """Load corpus for wrapper mode Level A (Raw), B (Filtered), C (L3Cube+Hate), or D (Full 4+2)."""
    lvl = level.strip().upper()
    if lvl not in CORPUS_LEVELS:
        raise ValueError(f"Unknown corpus level '{level}'. Choose from {list(CORPUS_LEVELS.keys())}")
    target = CORPUS_LEVELS[lvl]["path"]
    if not target.exists():
        # Fall back to default processed corpus if specific level file hasn't been built yet
        return load_processed_corpus()
    return pd.read_csv(target, encoding="utf-8-sig")
