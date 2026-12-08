"""Naturally adapt cleaned survey responses into their target regional Marathi dialects
using the configured LLM, then run full MahaChat labeling, filtering, and validation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import sqlite3
from pathlib import Path
import sys
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from mahachat.config import (
    CORPUS_COLUMNS,
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    NVIDIA_MODEL,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
)
from mahachat.preprocessing import (
    classify_dialect_detailed,
    classify_language_category,
    classify_sentence_type,
    compute_quality_score,
    devanagari_ratio,
    normalize_unicode_and_whitespace,
)

CLEANED_DB_PATH = PROCESSED_DATA_DIR / "marathi-corpus-cleaned.db"

TARGET_DIALECT_MAP = {
    "वऱ्हाडी (Varhadi / Vidarbha)": "Varhadi",
    "मराठवाड्यातील मराठी (Marathwada)": "Marathwada",
    "कोकणी (Konkani Marathi)": "Malvani",
    "खानदेशी / अहिराणी (Khandeshi / Ahirani)": "Ahirani",
    "कोल्हापुरी / चंदगडी (Kolhapuri / Chandgadi)": "Kolhapuri",
    # "देशी / पश्चिम महाराष्ट्र" stays natural Standard / Deshi Marathi
}

DIALECT_GUIDES = {
    "Varhadi": (
        "Varhadi (Vidarbha: Akola/Buldhana/Amravati). Use natural Varhadi grammar and words where appropriate: "
        "मला->मले, तुला->तुले, त्याला->त्याले, तिला->तिले, आम्हाला->आम्हाले, का->काऊन, "
        "करत आहे/राहिला->करून राह्यलो/राह्यली/राह्यले, होतं->व्हतं, दगड->धोंडा. "
        "Keep it natural, respectful, and faithful to the original meaning."
    ),
    "Malvani": (
        "Malvani (Konkan: Sindhudurg/Ratnagiri). Use natural Malvani grammar and words where appropriate: "
        "मला->माका, तुला->तुका, आहे->आसा, नाही->न्हय, कुठे->खय, "
        "जायचे/यायचे/करायचे/खायचे->जावचा/येवचा/करूचा/खाऊचा, मिळेल->भेटतली, गावाला->गावाक. "
        "Keep it natural and faithful to the original meaning."
    ),
    "Ahirani": (
        "Ahirani (Khandesh: Dhule/Jalgaon/Nandurbar). Use natural Ahirani grammar and words where appropriate: "
        "माझा/माझी->मना, तुझा/तुझी->तुना, आहे->शे, आहेत->शेत, "
        "राहिला/करत आहे->ऱ्हायना, लागला->लागना, झाला->व्हयना, जाऊन/येऊन/करून->जाईसन/येईसन/करीसन. "
        "Keep it natural and faithful to the original meaning."
    ),
    "Marathwada": (
        "Marathwada Marathi (Beed/Latur/Jalna/Nanded/Aurangabad). Use natural Marathwada phrasing where appropriate: "
        "का->काहून, नाही->न्हाई, त्याला/तिला->तेला, खूप->लय, होतं->हुतं, "
        "येतं का/जातं का->येतंय का/जातंय का, बघावं. "
        "Keep it natural and faithful to the original meaning."
    ),
    "Kolhapuri": (
        "Kolhapuri (Western Maharashtra: Kolhapur/Sangli/Satara). Use natural Kolhapuri phrasing where appropriate: "
        "खूप छान->लय भारी, आहे->हाय (at clause end), होय->व्हय, नाही->न्हाय, खूप->लय. "
        "Keep it natural and faithful to the original meaning."
    ),
}


def _extract_json_array(text: str) -> list[str] | None:
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        arr = json.loads(match.group(0))
        if isinstance(arr, list):
            return [str(x).strip() for x in arr]
    except json.JSONDecodeError:
        return None
    return None


def adapt_batch(dialect: str, items: list[tuple[str, str]]) -> dict[str, str]:
    """Adapt a batch of (response_id, text) into the target dialect via NVIDIA NIM."""
    guide = DIALECT_GUIDES[dialect]
    numbered = "\n".join(f"{i+1}. {txt}" for i, (_, txt) in enumerate(items))
    prompt = (
        f"Rewrite each Marathi survey response below into natural, authentic {dialect} dialect "
        f"so it sounds like a real native speaker from that region.\n"
        f"Dialect guide: {guide}\n"
        f"Rules:\n"
        f"- Preserve the exact meaning, facts, and personal tone of each response.\n"
        f"- Fix any spelling typos and output clean Devanagari Marathi.\n"
        f"- Return ONLY a JSON array of {len(items)} strings in the exact same order. No markdown, no extra text.\n\n"
        f"Input responses:\n{numbered}"
    )

    for attempt in range(2):
        try:
            resp = requests.post(
                f"{NVIDIA_BASE_URL.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {NVIDIA_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": NVIDIA_MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are an expert Marathi linguist fluent in Maharashtra's regional dialects. Output ONLY a valid JSON array of strings.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                    "max_tokens": 2048,
                },
                timeout=60,
            )
            if not resp.ok:
                continue
            msg = resp.json()["choices"][0]["message"]
            content = msg.get("content") or msg.get("reasoning_content") or ""
            arr = _extract_json_array(content)
            if arr and len(arr) == len(items):
                out = {}
                for (rid, orig_txt), new_txt in zip(items, arr):
                    if new_txt and len(new_txt) >= 8 and devanagari_ratio(new_txt) >= 0.65:
                        out[rid] = new_txt
                    else:
                        out[rid] = orig_txt
                return out
        except Exception:
            continue
    return {rid: txt for rid, txt in items}


def run_naturalization_and_relabel() -> dict:
    conn = sqlite3.connect(CLEANED_DB_PATH)
    resp_df = pd.read_sql("SELECT * FROM responses", conn)
    sess_df = pd.read_sql("SELECT id, metadata, paste_attempts FROM respondent_sessions", conn)
    q_df = pd.read_sql("SELECT id, category FROM questions", conn)

    sess_meta = {}
    for _, row in sess_df.iterrows():
        try:
            m = json.loads(row["metadata"] or "{}")
        except Exception:
            m = {}
        sess_meta[row["id"]] = {
            "district": m.get("district", ""),
            "self_dialect": m.get("dialect", ""),
            "paste_attempts": int(row["paste_attempts"] or 0),
        }
    q_cat = dict(zip(q_df["id"], q_df["category"]))

    # Group rows to adapt by target dialect
    batches: list[tuple[str, list[tuple[str, str]]]] = []
    by_dialect: dict[str, list[tuple[str, str]]] = {}
    for _, row in resp_df.iterrows():
        sd = sess_meta.get(row["session_id"], {}).get("self_dialect", "")
        target = TARGET_DIALECT_MAP.get(sd)
        if target:
            by_dialect.setdefault(target, []).append((row["id"], str(row["response_text"])))

    for dialect, items in by_dialect.items():
        for i in range(0, len(items), 10):
            batches.append((dialect, items[i : i + 10]))

    print(f"Adapting {sum(len(b[1]) for b in batches)} regional responses across {len(batches)} batches...")
    adapted_map: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(adapt_batch, d, items): (d, len(items)) for d, items in batches}
        done_cnt = 0
        for fut in as_completed(futures):
            adapted_map.update(fut.result())
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(batches):
                print(f"  Completed {done_cnt}/{len(batches)} batches")

    # Apply adapted text + run full MahaChat labeling & filtering
    cur = conn.cursor()
    valid_records = []
    seen_texts = set()
    dup_removed = 0

    for _, row in resp_df.iterrows():
        rid = row["id"]
        sid = row["session_id"]
        qid = row["question_id"]
        orig_text = str(row["response_text"] or "").strip()
        new_raw = adapted_map.get(rid, orig_text)

        dialect_info = classify_dialect_detailed(new_raw)
        dialect = dialect_info["dialect"]
        region = dialect_info["region"]
        dialect_preserved = dialect_info["dialect_preserved"]

        cleaned = normalize_unicode_and_whitespace(new_raw, preserve_dialect=dialect_preserved)
        if not cleaned or len(cleaned) < 5 or devanagari_ratio(cleaned) < 0.35 or cleaned in seen_texts:
            dup_removed += 1
            cur.execute("DELETE FROM responses WHERE id = ?", (rid,))
            cur.execute("DELETE FROM response_quality_metrics WHERE response_id = ?", (rid,))
            cur.execute("DELETE FROM typing_metrics WHERE response_id = ?", (rid,))
            continue
        seen_texts.add(cleaned)

        clean_ratio = devanagari_ratio(cleaned)
        q_score_01 = compute_quality_score(cleaned, clean_ratio, dialect_preserved)
        q_score_100 = round(q_score_01 * 100.0, 1)
        lang_cat = classify_language_category(cleaned, dialect_preserved=dialect_preserved)
        sent_type = classify_sentence_type(cleaned, default_type="declarative")

        cur.execute(
            "UPDATE responses SET response_text = ?, word_count = ?, char_count = ? WHERE id = ?",
            (cleaned, len(cleaned.split()), len(cleaned), rid),
        )
        paste_cnt = sess_meta.get(sid, {}).get("paste_attempts", 0)
        cur.execute(
            "UPDATE response_quality_metrics SET quality_score = ?, mostly_english = ?, flagged = ?, flag_reason = ? WHERE response_id = ?",
            (q_score_100, 1 if clean_ratio < 0.85 else 0, 1 if paste_cnt > 0 else 0, "paste_detected" if paste_cnt > 0 else "", rid),
        )

        meta = sess_meta.get(sid, {})
        valid_records.append(
            {
                "id": rid,
                "text": cleaned,
                "raw_text": orig_text,
                "region": region,
                "dialect": dialect,
                "sentence_type": sent_type,
                "quality_score": q_score_01,
                "language_category": lang_cat,
                "dialect_preserved": dialect_preserved,
                "source_dataset": "sqlite:marathi-corpus.db (dialect-adapted)",
                "task": str(q_cat.get(qid, "survey")).lower(),
                "original_label": f"{meta.get('district', '')} | {meta.get('self_dialect', '')}".strip(" |"),
            }
        )

    conn.commit()
    conn.close()

    out_df = pd.DataFrame(valid_records, columns=CORPUS_COLUMNS)
    out_df.to_csv(PROCESSED_DATA_DIR / "marathi_modified_corpus.csv", index=False, encoding="utf-8-sig")
    with (PROCESSED_DATA_DIR / "marathi_modified_corpus.jsonl").open("w", encoding="utf-8") as f:
        for rec in valid_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "total_valid": len(valid_records),
        "duplicates_or_invalid_removed": dup_removed,
        "dialect_distribution": out_df["dialect"].value_counts().to_dict(),
        "region_distribution": out_df["region"].value_counts().to_dict(),
        "language_category_distribution": out_df["language_category"].value_counts().to_dict(),
        "sentence_type_distribution": out_df["sentence_type"].value_counts().to_dict(),
        "dialect_preserved_pct": round(float(out_df["dialect_preserved"].mean() * 100), 2),
        "avg_quality_score": round(float(out_df["quality_score"].mean()), 3),
    }
    (OUTPUTS_DIR / "db_naturalized_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_naturalization_and_relabel()
