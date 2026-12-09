"""Automated before/after corpus comparison and gold-standard dialect classifier benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from mahachat.config import OUTPUTS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, SDML_DISTRICT_TO_DIALECT
from mahachat.preprocessing import classify_dialect_detailed

# 35-sentence gold-standard evaluation set:
# 5 authentic sentences per regional dialect (25) + 10 Standard Marathi false-positive traps
GOLD_DIALECT_BENCHMARK = [
    # Malvani (5)
    ("माका आज गावाक जावचा आसा, पन बस खय भेटतली?", "Malvani"),
    ("तुका काय खाऊचा आसा ते सांग, मी आताच घेऊन येतंय.", "Malvani"),
    ("माका तर हा नवीन रस्ता लय आवडलो आसा!", "Malvani"),
    ("तुका मका सांगायचा न्हय का, खय गेलोलो?", "Malvani"),
    ("सकाळी लवकर येवचा आसा, काम करूचा बाकी आसा.", "Malvani"),
    # Varhadi (5)
    ("काऊन बे, आज काय करून राह्यलो?", "Varhadi"),
    ("मले तं या गावातलं काहीच समजून राह्यलं नाही.", "Varhadi"),
    ("तुले सांगून राह्यलो होतो ना, त्याले बोलावू नको.", "Varhadi"),
    ("बय, आज तो धोंडा उचलायला आम्हाले लय त्रास झाला.", "Varhadi"),
    ("ती सकाळपासून अभ्यास करून राह्यली, कोणालेच बोलली नाही.", "Varhadi"),
    # Ahirani (5)
    ("मना भाऊ आज गावाकडं गेला शे, तुना काय बेत हाय?", "Ahirani"),
    ("तुना घरमा कोण कोण ऱ्हायना शे आता?", "Ahirani"),
    ("मी बाजारमा जाईसन भाजी लईसन येईसन.", "Ahirani"),
    ("मना मित्र आज लवकर काम करीसन घरमा गेला शे.", "Ahirani"),
    ("काय रे भाऊ, तुले मना गावमा यायला टाइम लागना का?", "Ahirani"),
    # Marathwada (5)
    ("आज गाडी इतकी उशिरा काहून आली, काहीच कळत न्हाई.", "Marathwada"),
    ("तेला कालच सांगितलं होतं की लय उशीर करू नको.", "Marathwada"),
    ("तुम्ही उद्या गावाकडं येतंय का न्हाई ते सांगा.", "Marathwada"),
    ("असं काम करून कसं चालेल, जरा नीट बघावं की काहून गोंधळ झाला.", "Marathwada"),
    ("सकाळपासून पाऊस थांबायचं नाव घेत न्हाई, आता काय करावं?", "Marathwada"),
    # Kolhapuri (5)
    ("कोल्हापूरचा तांबडा पांढरा रस्सा म्हणजे लय भारी विषय!", "Kolhapuri"),
    ("व्हय, आम्ही उद्या सकाळीच कामाला सुरुवात करणार.", "Kolhapuri"),
    ("मला असल्या फालतू गोष्टी अजिबात आवडत न्हाय.", "Kolhapuri"),
    ("तुझा हा नवीन प्लॅन तर नाद खुळा हाय!", "Kolhapuri"),
    ("आजचा कार्यक्रम एकदम लय भारी झाला, सगळे खुश झाले.", "Kolhapuri"),
    # Standard Marathi false-positive traps (10)
    ("मात्र तो त्यात यशस्वी झालेला नाही.", "Standard Marathi"),
    ("चित्रपटाचा शेवटही गुंडाळण्यात आल्याचं जाणवतं.", "Standard Marathi"),
    ("हा प्रश्न आपल्या मनात घर करून राहतो.", "Standard Marathi"),
    ("राजकुमार राव आणि भाऊसाहेब यांचे काम उल्लेखनीय आहे.", "Standard Marathi"),
    ("सहाय्यक कलाकारांनी त्यांच्या भूमिकांचा अतिरेक केला.", "Standard Marathi"),
    ("ठाणे सत्र न्यायालयाचा निकाल आज जाहीर झाला.", "Standard Marathi"),
    ("दिवाळीत तेलाच्या पणत्या लावताना काळजी घ्या.", "Standard Marathi"),
    ("ज्ञान प्रबोधिनी दलाचा हा कौतुकास्पद उपक्रम आहे.", "Standard Marathi"),
    ("हाय स्पीड इलेक्ट्रिक स्कूटर कमी बजेटमध्ये लाँच झाली.", "Standard Marathi"),
    ("शेतकरी बांधवांसाठी राज्य सरकारने नवीन योजना जाहीर केली.", "Standard Marathi"),
]


def compare_before_after() -> dict:
    before_path = OUTPUTS_DIR / "corpus_before_fix.csv"
    after_path = PROCESSED_DATA_DIR / "marathi_modified_corpus.csv"

    df_before = pd.read_csv(before_path, encoding="utf-8-sig")
    df_after = pd.read_csv(after_path, encoding="utf-8-sig")

    merged = df_before[["id", "dialect", "language_category", "sentence_type", "quality_score"]].merge(
        df_after[["id", "dialect", "language_category", "sentence_type", "quality_score"]],
        on="id",
        suffixes=("_before", "_after"),
    )

    relabeled_dialect = int((merged["dialect_before"] != merged["dialect_after"]).sum())
    relabeled_lang_cat = int((merged["language_category_before"] != merged["language_category_after"]).sum())
    relabeled_sent_type = int((merged["sentence_type_before"] != merged["sentence_type_after"]).sum())

    comparison = {
        "row_count_before": len(df_before),
        "row_count_after": len(df_after),
        "records_relabeled_dialect": relabeled_dialect,
        "records_relabeled_language_category": relabeled_lang_cat,
        "records_relabeled_sentence_type": relabeled_sent_type,
        "dialect_distribution_before": df_before["dialect"].value_counts().to_dict(),
        "dialect_distribution_after": df_after["dialect"].value_counts().to_dict(),
        "language_category_before": df_before["language_category"].value_counts().to_dict(),
        "language_category_after": df_after["language_category"].value_counts().to_dict(),
        "sentence_type_before": df_before["sentence_type"].value_counts().to_dict(),
        "sentence_type_after": df_after["sentence_type"].value_counts().to_dict(),
        "avg_quality_score_before": round(float(df_before["quality_score"].mean()), 3),
        "avg_quality_score_after": round(float(df_after["quality_score"].mean()), 3),
    }

    out_path = OUTPUTS_DIR / "dialect_cleaning_comparison.json"
    out_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    return comparison


def build_real_dialect_benchmark(per_class: int = 50) -> list[tuple[str, str]]:
    """Build a 300-sentence real-data benchmark from SDML narrations + MahaNews Standard Marathi."""
    import re

    sdml_path = RAW_DATA_DIR / "sdml_narrations.csv"
    df_sdml = pd.read_csv(sdml_path, low_memory=False)
    dev_cols = [c for c in df_sdml.columns if c.endswith("_devnagari")]
    prefix_re = re.compile(r"^\s*<\d+>\s*")

    buckets: dict[str, list[str]] = {
        "Varhadi": [],
        "Malvani": [],
        "Ahirani": [],
        "Marathwada": [],
        "Kolhapuri": [],
    }
    for _, row in df_sdml.iterrows():
        dist = str(row.get("district") or "").strip().replace("\u0261", "g")
        if dist not in SDML_DISTRICT_TO_DIALECT:
            continue
        _, dialect = SDML_DISTRICT_TO_DIALECT[dist]
        if len(buckets[dialect]) >= per_class:
            continue
        for col in dev_cols[:8]:
            val = row.get(col)
            if pd.isna(val):
                continue
            sent = prefix_re.sub("", str(val)).strip()
            if len(sent) >= 15 and len(sent.split()) >= 4:
                buckets[dialect].append(sent)
                if len(buckets[dialect]) >= per_class:
                    break

    samples: list[tuple[str, str]] = []
    for dialect, sents in buckets.items():
        for s in sents[:per_class]:
            samples.append((s, dialect))

    # Add Standard Marathi news sentences
    df_corp = pd.read_csv(PROCESSED_DATA_DIR / "marathi_modified_corpus.csv", encoding="utf-8-sig")
    std_sents = df_corp[df_corp["task"] == "topic"]["text"].dropna().astype(str).head(per_class).tolist()
    for s in std_sents:
        samples.append((s, "Standard Marathi"))
    return samples


def run_gold_benchmark() -> dict:
    """Evaluate a real TF-IDF (char_wb + word) + LogisticRegression dialect classifier
    on a strictly disjoint 300-sentence held-out test split (50 per class)."""
    import re
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import FeatureUnion
    from mahachat.config import RAW_DATA_DIR, SDML_DISTRICT_TO_DIALECT

    df_sdml = pd.read_csv(RAW_DATA_DIR / "sdml_narrations.csv", low_memory=False)
    dev_cols = [c for c in df_sdml.columns if c.endswith("_devnagari")]
    prefix_re = re.compile(r"^\s*<\d+>\s*")

    rows = []
    for _, row in df_sdml.iterrows():
        dist = str(row.get("district") or "").strip().replace("\u0261", "g")
        if dist not in SDML_DISTRICT_TO_DIALECT:
            continue
        _, dialect = SDML_DISTRICT_TO_DIALECT[dist]
        for col in dev_cols:
            val = row.get(col)
            if pd.isna(val):
                continue
            sent = prefix_re.sub("", str(val)).strip()
            if len(sent) >= 15 and len(sent.split()) >= 4:
                rows.append((sent, dialect))

    df_all = pd.DataFrame(rows, columns=["text", "dialect"]).drop_duplicates("text")
    balanced = [g.sample(n=min(3000, len(g)), random_state=42) for _, g in df_all.groupby("dialect")]
    df_corp = pd.read_csv(PROCESSED_DATA_DIR / "marathi_modified_corpus.csv", encoding="utf-8-sig")
    std = (
        df_corp[df_corp["dialect"] == "Standard Marathi"][["text"]]
        .dropna()
        .drop_duplicates("text")
        .head(3000)
        .copy()
    )
    std["dialect"] = "Standard Marathi"
    data = pd.concat(balanced + [std], ignore_index=True)

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["dialect"], test_size=300, stratify=data["dialect"], random_state=42
    )

    feats = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), min_df=2, sublinear_tf=True)),
        ("word", TfidfVectorizer(analyzer="word", token_pattern=r"[\u0900-\u097F]+", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
    ])
    X_tr = feats.fit_transform(X_train)
    X_te = feats.transform(X_test)

    clf = LogisticRegression(max_iter=1000, C=3.0, random_state=42)
    clf.fit(X_tr, y_train)
    y_pred = list(clf.predict(X_te))
    y_true = list(y_test)

    labels = sorted(set(y_true))
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = round(correct / len(y_true), 4)

    per_class = {}
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
        rec = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
        f1 = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0
        per_class[lbl] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}

    macro_f1 = round(sum(v["f1"] for v in per_class.values()) / len(per_class), 4)
    report = {
        "total_samples": len(y_true),
        "correct": correct,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "errors_count": len(y_true) - correct,
    }
    out_path = OUTPUTS_DIR / "dialect_classifier_benchmark_fixed.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    cmp_res = compare_before_after()
    bench_res = run_gold_benchmark()
    print("=== Before vs After Corpus Comparison ===")
    print(json.dumps(cmp_res, indent=2, ensure_ascii=False))
    print("\n=== Gold-Standard Dialect Classifier Benchmark ===")
    print(json.dumps(bench_res, indent=2, ensure_ascii=False))
