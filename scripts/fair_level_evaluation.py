"""Fair, leakage-free evaluation of Levels A, B, C, D + Ungrounded baseline
across (1) Held-out NLP tasks (sentiment, topic, hate) and (2) 15-prompt multi-dialect chat."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from mahachat.benchmark_tasks import evaluate_classification_task
from mahachat.config import OUTPUTS_DIR
from mahachat.dataset_adapter import load_corpus_by_level
from mahachat.llm_wrapper import MarathiLLMWrapper
from mahachat.preprocessing import classify_dialect_detailed, devanagari_ratio

DIALECT_CHAT_PROMPTS = [
    # Malvani (3)
    ("Malvani", "माका सांग खय जावचा आसा, गावाक जायची बस खय भेटतली?"),
    ("Malvani", "तुका आज काय खाऊचा आसा? माका तर गरम वडे लय आवडतात."),
    ("Malvani", "कोकणात पाऊस लय पडता आसा, तुका गावाक येवचा आसा का?"),
    # Varhadi (3)
    ("Varhadi", "काऊन बे, आज मले गावात जायचं काम राह्यलं, तुले काय वाटतं?"),
    ("Varhadi", "मले सांग, आज घरी काय करून राह्यली आई?"),
    ("Varhadi", "तुले कालच सांगितलं व्हतं ना, त्याले बोलावून घे म्हणून!"),
    # Ahirani (3)
    ("Ahirani", "मना भाऊ आज गावाकडं गेला शे, तुना काय बेत हाय?"),
    ("Ahirani", "मी बाजारमा जाईसन भाजी लईसन येईसन, तुले काही पाहिजे का?"),
    ("Ahirani", "तुना गावमा यंदा पाऊस कसा व्हयना शे?"),
    # Marathwada (3)
    ("Marathwada", "आज गाडी इतकी उशिरा काहून आली, काहीच कळत न्हाई."),
    ("Marathwada", "तेला कालच सांगितलं हुतं की लय उशीर करू नको."),
    ("Marathwada", "तुम्ही उद्या गावाकडं येतंय का न्हाई ते सांगा."),
    # Kolhapuri (3)
    ("Kolhapuri", "कोल्हापूरचा तांबडा पांढरा रस्सा म्हणजे लय भारी विषय, तुला आवडतो का?"),
    ("Kolhapuri", "व्हय, आम्ही उद्या सकाळीच कामाला सुरुवात करणार, तू येणार का?"),
    ("Kolhapuri", "मला असल्या खोट्या गोष्टी अजिबात आवडत न्हाय, तुला काय वाटतं?"),
]


def run_fair_task_eval() -> dict:
    df_full = load_corpus_by_level("D")
    tasks = ["sentiment", "topic", "hate"]
    sample_size = 15

    # Build disjoint stratified held-out test sets (15 per task) and exclude them from all retrieval pools
    held_out_by_task = {}
    held_out_ids = set()
    for t in tasks:
        sub = df_full[df_full["task"] == t].dropna(subset=["original_label"])
        if sample_size < len(sub) and sub["original_label"].nunique() > 1:
            groups = [g.sample(frac=1.0, random_state=42) for _, g in sub.groupby("original_label", sort=True)]
            picked = []
            idx = 0
            while len(picked) < sample_size:
                added = False
                for g in groups:
                    if idx < len(g) and len(picked) < sample_size:
                        picked.append(g.iloc[idx])
                        added = True
                if not added:
                    break
                idx += 1
            sub = pd.DataFrame(picked)
        else:
            sub = sub.head(sample_size)
        held_out_by_task[t] = sub
        held_out_ids.update(sub["id"].tolist())

    summary = {}
    modes = ["Ungrounded", "A", "B", "C", "D"]

    for mode in modes:
        mode_res = {}
        if mode == "Ungrounded":
            pool_df = pd.DataFrame()
        else:
            raw_pool = load_corpus_by_level(mode)
            pool_df = raw_pool[~raw_pool["id"].isin(held_out_ids)].copy()

        wrapper = MarathiLLMWrapper(corpus_df=pool_df, corpus_level=mode if mode != "Ungrounded" else "D")
        for t in tasks:
            # Evaluate on the exact same held-out test records
            test_df = held_out_by_task[t]
            combined = pd.concat([test_df, pool_df], ignore_index=True) if not pool_df.empty else test_df
            # Pass pool_df directly for grounding while iterating test_df
            rep = evaluate_classification_task(
                wrapper=MarathiLLMWrapper(corpus_df=pool_df, corpus_level=mode if mode != "Ungrounded" else "D"),
                corpus_df=test_df,
                task=t,
                sample_size=sample_size,
                use_corpus_grounding=(mode != "Ungrounded"),
            )
            latencies = [d["latency_ms"] for d in rep["details"] if d.get("latency_ms")]
            mode_res[t] = {
                "accuracy": rep["accuracy"],
                "macro_f1": rep["macro_f1"],
                "errors": rep["errors"],
                "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
            }
            print(f"Task Eval | Mode={mode:10s} | Task={t:9s} | Acc={rep['accuracy']:.4f} | F1={rep['macro_f1']:.4f}")
        summary[mode] = mode_res
    return summary


def _get_real_sdml_chat_prompts(per_dialect: int = 2) -> list[tuple[str, str]]:
    """Sample real unseen native-speaker sentences from SDML narrations."""
    import re
    from mahachat.config import RAW_DATA_DIR, SDML_DISTRICT_TO_DIALECT

    sdml_path = RAW_DATA_DIR / "sdml_narrations.csv"
    if not sdml_path.exists():
        return []
    df_sdml = pd.read_csv(sdml_path, low_memory=False)
    dev_cols = [c for c in df_sdml.columns if c.endswith("_devnagari")]
    prefix_re = re.compile(r"^\s*<\d+>\s*")
    buckets: dict[str, list[str]] = {d: [] for d in ("Malvani", "Varhadi", "Ahirani", "Marathwada", "Kolhapuri")}
    # Read from bottom half of SDML to avoid overlap with training/corpus head
    for _, row in df_sdml.iloc[::-1].iterrows():
        dist = str(row.get("district") or "").strip().replace("\u0261", "g")
        if dist not in SDML_DISTRICT_TO_DIALECT:
            continue
        _, dialect = SDML_DISTRICT_TO_DIALECT[dist]
        if len(buckets[dialect]) >= per_dialect:
            continue
        for col in dev_cols[:5]:
            val = row.get(col)
            if pd.isna(val):
                continue
            sent = prefix_re.sub("", str(val)).strip()
            if len(sent) >= 20 and len(sent.split()) >= 5:
                buckets[dialect].append(sent)
                break
    return [(d, s) for d, sents in buckets.items() for s in sents]


def run_dialect_chat_eval() -> dict:
    summary = {}
    all_details = []
    prompts = DIALECT_CHAT_PROMPTS + _get_real_sdml_chat_prompts(per_dialect=2)
    top_k = 3

    for lvl in ("A", "B", "C", "D"):
        w = MarathiLLMWrapper(corpus_level=lvl)
        detected_ok = 0
        mirrored_ok = 0
        dialect_matched_ex = 0
        requested_slots = top_k * len(prompts)
        clean_ok = 0
        latencies = []

        for expected_d, prompt in prompts:
            res = w.chat(prompt, use_corpus_grounding=True, top_k=top_k)
            reply = res.get("reply") or ""
            det = res.get("detected_dialect") == expected_d
            if det:
                detected_ok += 1

            # Check if reply actually mirrors the target dialect (or has target dialect markers)
            reply_dialect = classify_dialect_detailed(reply)["dialect"]
            mirrored = reply_dialect == expected_d
            if mirrored:
                mirrored_ok += 1

            # Check cleanliness (no "उत्तर:", no English prose > 35%, non-empty)
            is_clean = (
                bool(reply)
                and "उत्तर:" not in reply
                and "**" not in reply
                and devanagari_ratio(reply) >= 0.75
            )
            if is_clean:
                clean_ok += 1

            exs = res.get("corpus_examples") or []
            dialect_matched_ex += sum(1 for e in exs if e.get("dialect") == expected_d)
            if res.get("latency_ms"):
                latencies.append(res["latency_ms"])

            all_details.append({
                "level": lvl,
                "expected_dialect": expected_d,
                "detected_dialect": res.get("detected_dialect"),
                "reply_detected_dialect": reply_dialect,
                "mirrored": mirrored,
                "clean": is_clean,
                "reply": reply,
                "examples": exs,
                "latency_ms": res.get("latency_ms"),
            })

        n = len(prompts)
        summary[lvl] = {
            "prompts": n,
            "corpus_rows": len(w.corpus_df),
            "dialect_detection_acc": round(detected_ok / n, 4),
            "dialect_mirroring_rate": round(mirrored_ok / n, 4),
            "clean_reply_rate": round(clean_ok / n, 4),
            "dialect_matched_retrieval_rate": round(dialect_matched_ex / requested_slots, 4) if requested_slots else 0.0,
            "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        }
        print(f"Chat Eval | Level={lvl} (n={n}) | Det={summary[lvl]['dialect_detection_acc']:.2f} | Mirror={summary[lvl]['dialect_mirroring_rate']:.2f} | Clean={summary[lvl]['clean_reply_rate']:.2f} | RetrievalCov={summary[lvl]['dialect_matched_retrieval_rate']:.2f}")

    return {"summary": summary, "details": all_details}


if __name__ == "__main__":
    task_res = run_fair_task_eval()
    chat_res = run_dialect_chat_eval()
    report = {"task_evaluation": task_res, "dialect_chat_evaluation": chat_res["summary"], "chat_details": chat_res["details"]}
    out_path = OUTPUTS_DIR / "fair_level_evaluation_fixed.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved fair evaluation to:", out_path)
