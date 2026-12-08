"""Automated cleaning, filtering, dialect verification & quality scoring for marathi-corpus.db."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from pathlib import Path
import sys
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from mahachat.config import CORPUS_COLUMNS, OUTPUTS_DIR, PROCESSED_DATA_DIR
from mahachat.preprocessing import (
    classify_dialect_detailed,
    classify_language_category,
    classify_sentence_type,
    compute_quality_score,
    devanagari_ratio,
    normalize_unicode_and_whitespace,
)

DEFAULT_RAW_DB = Path(r"C:\Users\kunal\Downloads\marathi-corpus.db")
CLEANED_DB_PATH = PROCESSED_DATA_DIR / "marathi-corpus-cleaned.db"

SELF_REPORTED_DIALECT_MAP = {
    "वऱ्हाडी (Varhadi / Vidarbha)": ("Vidarbha", "Varhadi"),
    "मराठवाड्यातील मराठी (Marathwada)": ("Marathwada", "Marathwada"),
    "देशी / पश्चिम महाराष्ट्र (Deshi / Western Maharashtra)": ("Western Maharashtra", "Kolhapuri"),
    "कोल्हापुरी / चंदगडी (Kolhapuri / Chandgadi)": ("Western Maharashtra", "Kolhapuri"),
    "कोकणी (Konkani Marathi)": ("Konkan", "Malvani"),
    "खानदेशी / अहिराणी (Khandeshi / Ahirani)": ("Khandesh", "Ahirani"),
}


def is_keyboard_smash(text: str) -> bool:
    """Detect Latin keyboard-smash gibberish (e.g. 'Ccmkd dkdk', 'gfoif th tpo')."""
    ascii_letters = re.findall(r"[A-Za-z]", text)
    if not ascii_letters:
        return False
    vowels = sum(1 for ch in ascii_letters if ch.lower() in "aeiou")
    vowel_ratio = vowels / len(ascii_letters)
    a_ratio = sum(1 for ch in ascii_letters if ch.lower() == "a") / len(ascii_letters)

    words = re.findall(r"[A-Za-z]+", text)
    no_vowel_words = sum(1 for w in words if len(w) >= 2 and not re.search(r"[aeiouAEIOU]", w))
    no_vowel_ratio = no_vowel_words / len(words) if words else 0.0
    consonant_cluster_words = sum(1 for w in words if re.search(r"[bcdfghjklmnpqrstvwxyz]{3,}", w.lower()))
    cluster_ratio = consonant_cluster_words / len(words) if words else 0.0

    # Romanized Marathi always has frequent 'a' (> 5%); keyboard smash often lacks 'a' or vowels
    return vowel_ratio < 0.22 or no_vowel_ratio >= 0.35 or a_ratio < 0.02


def clean_sqlite_corpus(raw_db_path: Path = DEFAULT_RAW_DB) -> dict:
    if not raw_db_path.exists():
        raise FileNotFoundError(f"Source database not found: {raw_db_path}")

    # Copy raw DB to cleaned DB path (never mutate the user's raw DB)
    shutil.copy2(raw_db_path, CLEANED_DB_PATH)

    conn_raw = sqlite3.connect(raw_db_path)
    resp_df = pd.read_sql("SELECT * FROM responses", conn_raw)
    sess_df = pd.read_sql("SELECT id, metadata, consent_research, consent_ai, paste_attempts FROM respondent_sessions", conn_raw)
    q_df = pd.read_sql("SELECT id, category FROM questions", conn_raw)
    qm_raw_df = pd.read_sql("SELECT * FROM response_quality_metrics", conn_raw)
    conn_raw.close()

    # Parse session metadata
    sess_meta = {}
    for _, row in sess_df.iterrows():
        try:
            m = json.loads(row["metadata"] or "{}")
        except Exception:
            m = {}
        sess_meta[row["id"]] = {
            "district": m.get("district", ""),
            "taluka": m.get("taluka", ""),
            "self_dialect": m.get("dialect", ""),
            "consent_research": int(row["consent_research"] or 0),
            "consent_ai": int(row["consent_ai"] or 0),
            "paste_attempts": int(row["paste_attempts"] or 0),
        }

    q_cat = dict(zip(q_df["id"], q_df["category"]))

    stats = {
        "raw_total_responses": len(resp_df),
        "raw_quality_score_mean": round(float(qm_raw_df["quality_score"].mean()), 2),
        "raw_flagged_count": int(qm_raw_df["flagged"].sum()),
        "filtered_gibberish": 0,
        "filtered_romanized_marathi": 0,
        "filtered_empty_or_short": 0,
        "filtered_duplicate": 0,
        "valid_cleaned_responses": 0,
    }

    rejected_rows = []
    valid_records = []
    seen_texts = set()

    conn_clean = sqlite3.connect(CLEANED_DB_PATH)
    cur = conn_clean.cursor()

    for idx, row in resp_df.iterrows():
        rid = row["id"]
        sid = row["session_id"]
        qid = row["question_id"]
        raw_text = str(row["response_text"] or "").strip()
        meta = sess_meta.get(sid, {})

        if not raw_text or len(raw_text) < 5:
            stats["filtered_empty_or_short"] += 1
            rejected_rows.append({"id": rid, "reason": "empty_or_short", "text": raw_text})
            cur.execute("DELETE FROM responses WHERE id = ?", (rid,))
            cur.execute("DELETE FROM response_quality_metrics WHERE response_id = ?", (rid,))
            cur.execute("DELETE FROM typing_metrics WHERE response_id = ?", (rid,))
            continue

        ratio = devanagari_ratio(raw_text)
        if ratio < 0.35:
            reason = "gibberish_keyboard_smash" if is_keyboard_smash(raw_text) else "non_devanagari_romanized"
            if reason == "gibberish_keyboard_smash":
                stats["filtered_gibberish"] += 1
            else:
                stats["filtered_romanized_marathi"] += 1
            rejected_rows.append({"id": rid, "reason": reason, "text": raw_text})
            cur.execute("DELETE FROM responses WHERE id = ?", (rid,))
            cur.execute("DELETE FROM response_quality_metrics WHERE response_id = ?", (rid,))
            cur.execute("DELETE FROM typing_metrics WHERE response_id = ?", (rid,))
            continue

        # Text-verified dialect classification (do not blindly trust dropdown metadata)
        dialect_info = classify_dialect_detailed(raw_text)
        dialect = dialect_info["dialect"]
        region = dialect_info["region"]
        dialect_preserved = dialect_info["dialect_preserved"]

        cleaned_text = normalize_unicode_and_whitespace(raw_text, preserve_dialect=dialect_preserved)
        if cleaned_text in seen_texts:
            stats["filtered_duplicate"] += 1
            rejected_rows.append({"id": rid, "reason": "exact_duplicate", "text": raw_text})
            cur.execute("DELETE FROM responses WHERE id = ?", (rid,))
            cur.execute("DELETE FROM response_quality_metrics WHERE response_id = ?", (rid,))
            cur.execute("DELETE FROM typing_metrics WHERE response_id = ?", (rid,))
            continue
        seen_texts.add(cleaned_text)

        clean_ratio = devanagari_ratio(cleaned_text)
        q_score_01 = compute_quality_score(cleaned_text, clean_ratio, dialect_preserved)
        q_score_100 = round(q_score_01 * 100.0, 1)
        lang_cat = classify_language_category(cleaned_text, dialect_preserved=dialect_preserved)
        sent_type = classify_sentence_type(cleaned_text, default_type="declarative")

        words = cleaned_text.split()
        cur.execute(
            "UPDATE responses SET response_text = ?, word_count = ?, char_count = ? WHERE id = ?",
            (cleaned_text, len(words), len(cleaned_text), rid),
        )
        paste_cnt = meta.get("paste_attempts", 0)
        flagged = 1 if paste_cnt > 0 else 0
        flag_reason = "paste_detected" if paste_cnt > 0 else ""
        cur.execute(
            "UPDATE response_quality_metrics SET quality_score = ?, mostly_english = ?, flagged = ?, flag_reason = ? WHERE response_id = ?",
            (q_score_100, 1 if clean_ratio < 0.85 else 0, flagged, flag_reason, rid),
        )

        self_d = meta.get("self_dialect", "")
        district = meta.get("district", "")
        task_cat = str(q_cat.get(qid, "survey")).lower()

        valid_records.append(
            {
                "id": rid,
                "text": cleaned_text,
                "raw_text": raw_text,
                "region": region,
                "dialect": dialect,
                "sentence_type": sent_type,
                "quality_score": q_score_01,
                "language_category": lang_cat,
                "dialect_preserved": dialect_preserved,
                "source_dataset": "sqlite:marathi-corpus.db",
                "task": task_cat,
                "original_label": f"{district} | {self_d}".strip(" |"),
            }
        )

    conn_clean.commit()
    conn_clean.close()

    stats["valid_cleaned_responses"] = len(valid_records)
    stats["clean_retention_pct"] = round((len(valid_records) / len(resp_df)) * 100, 2) if len(resp_df) else 0.0

    # Export standardized MahaChat CSV & JSONL
    out_df = pd.DataFrame(valid_records, columns=CORPUS_COLUMNS)
    csv_path = PROCESSED_DATA_DIR / "marathi_modified_corpus.csv"
    jsonl_path = PROCESSED_DATA_DIR / "marathi_modified_corpus.jsonl"
    out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in valid_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Compute before/after comparison
    self_reported_dist = {}
    for _, r in resp_df.iterrows():
        sd = sess_meta.get(r["session_id"], {}).get("self_dialect", "Unknown")
        mapped = SELF_REPORTED_DIALECT_MAP.get(sd, ("Unknown", sd))[1]
        self_reported_dist[mapped] = self_reported_dist.get(mapped, 0) + 1

    comparison = {
        "source_db": str(raw_db_path),
        "cleaned_db": str(CLEANED_DB_PATH),
        "stats": stats,
        "before_self_reported_dialect_dist": self_reported_dist,
        "after_text_verified_dialect_dist": out_df["dialect"].value_counts().to_dict(),
        "after_language_category_dist": out_df["language_category"].value_counts().to_dict(),
        "after_sentence_type_dist": out_df["sentence_type"].value_counts().to_dict(),
        "after_task_category_dist": out_df["task"].value_counts().to_dict(),
        "after_avg_quality_score_0_100": round(float(out_df["quality_score"].mean() * 100), 2),
        "rejected_samples": rejected_rows,
    }

    cmp_path = OUTPUTS_DIR / "db_cleaning_comparison.json"
    cmp_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    return comparison


if __name__ == "__main__":
    res = clean_sqlite_corpus()
    print(json.dumps({k: v for k, v in res.items() if k != "rejected_samples"}, indent=2, ensure_ascii=False))
    print(f"\nRejected count: {len(res['rejected_samples'])}")
