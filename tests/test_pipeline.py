"""Unit and integration tests for MahaChat preprocessing, validation, and LLM wrapper."""

from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mahachat.benchmark_tasks import evaluate_classification_task
from mahachat.dataset_adapter import build_modified_corpus, load_corpus_by_level, load_l3cube_dataset, load_processed_corpus
from mahachat.llm_wrapper import MarathiLLMWrapper
from mahachat.preprocessing import MarathiPreprocessor, classify_dialect_detailed
from mahachat.validation import validate_corpus_dataframe


def test_preprocessing_filters_and_preserves_dialects():
    raw = [
        {"text": ""},
        {"text": "This is pure English text without Marathi."},
        {"text": "Buy now click here free money!!!"},
        {"text": "माका तर हा नवीन रस्ता लय आवडलो आसा!"},  # Malvani dialect
        {"text": "माका तर हा नवीन रस्ता लय आवडलो आसा!"},  # Exact duplicate
        {"text": "पुण्यातील नवीन मेट्रो सेवा खूप सोयीस्कर आहे."},
    ]
    prep = MarathiPreprocessor()
    cleaned, stats = prep.process_records(raw, default_source="unit_test")

    assert stats.filtered_empty == 1
    assert stats.filtered_non_marathi == 1
    assert stats.filtered_spam == 1
    assert stats.filtered_exact_dup == 1
    assert stats.dialect_preserved_count == 1
    assert stats.valid_count == 2

    malvani_rec = next(r for r in cleaned if r["dialect"] == "Malvani")
    assert malvani_rec["dialect_preserved"] is True
    assert malvani_rec["region"] == "Konkan"
    assert malvani_rec["language_category"] == "dialectal_marathi"


def test_build_modified_corpus_and_validate(tmp_path, monkeypatch):
    import mahachat.dataset_adapter as da

    monkeypatch.setattr(da, "PROCESSED_DATA_DIR", tmp_path)
    res = build_modified_corpus(
        dataset_keys=["mahasent", "mahanews"],
        split="test",
        limit_per_dataset=5,
        output_stem="test_corpus",
    )
    assert res["record_count"] > 0
    assert Path(res["csv_path"]).exists()
    assert Path(res["jsonl_path"]).exists()

    df = load_processed_corpus(Path(res["csv_path"]))
    val = validate_corpus_dataframe(df)
    assert val["passed"] is True
    assert val["non_nfc_unicode_count"] == 0
    assert val["exact_duplicates"] == 0


def test_llm_wrapper_mock_tasks_and_evaluation(tmp_path):
    df = pd.DataFrame(
        [
            {
                "id": "1",
                "text": "पुण्यातील नवीन मेट्रो सेवा खूप छान आहे!",
                "region": "Western Maharashtra",
                "dialect": "Standard Marathi",
                "quality_score": 0.95,
                "task": "sentiment",
                "original_label": "positive",
            },
            {
                "id": "2",
                "text": "हा चित्रपट मला अजिबात आवडला नाही, वेळ वाया गेला.",
                "region": "Western Maharashtra",
                "dialect": "Standard Marathi",
                "quality_score": 0.92,
                "task": "sentiment",
                "original_label": "negative",
            },
        ]
    )
    log_file = tmp_path / "feedback.jsonl"
    wrapper = MarathiLLMWrapper(corpus_df=df, provider="mock", feedback_log_path=log_file)

    gen = wrapper.run_task("generate", "पावसाळ्यावर एक वाक्य लिहा")
    assert gen["error"] is None
    assert gen["corpus_examples_used"] > 0
    assert log_file.exists()

    chat_res = wrapper.chat("माका सांग खय जावचा आसा?")
    assert chat_res["error"] is None
    assert chat_res["detected_dialect"] == "Malvani"
    assert any(m["word"] == "माका" for m in chat_res["glossary_matches"])

    eval_report = evaluate_classification_task(wrapper, df, task="sentiment", sample_size=2)
    assert eval_report["evaluated_count"] == 2
    assert eval_report["accuracy"] == 1.0


def test_dialect_classifier_precision_and_no_substring_false_positives():
    # Authentic regional dialect sentences
    assert classify_dialect_detailed("माका आज गावाक जावचा आसा, पन बस खय भेटतली?")["dialect"] == "Malvani"
    assert classify_dialect_detailed("काऊन बे, मले आज काहीच समजून राह्यलं नाही.")["dialect"] == "Varhadi"
    assert classify_dialect_detailed("मना भाऊ आज गावाकडं गेला शे, तुना काय बेत हाय?")["dialect"] == "Ahirani"
    assert classify_dialect_detailed("आज गाडी इतकी उशिरा काहून आली, काहीच कळत न्हाई.")["dialect"] == "Marathwada"
    assert classify_dialect_detailed("कोल्हापूरचा रस्सा म्हणजे लय भारी विषय!")["dialect"] == "Kolhapuri"

    # Standard Marathi sentences containing old substring traps must stay Standard Marathi
    traps = [
        "मात्र तो त्यात यशस्वी झालेला नाही.",
        "चित्रपटाचा शेवटही गुंडाळण्यात आल्याचं जाणवतं.",
        "हा प्रश्न आपल्या मनात घर करून राहतो.",
        "राजकुमार राव आणि भाऊसाहेब यांचे काम उल्लेखनीय आहे.",
        "सहाय्यक कलाकारांनी त्यांच्या भूमिकांचा अतिरेक केला.",
        "ठाणे सत्र न्यायालयाचा निकाल आज जाहीर झाला.",
        "दिवाळीत तेलाच्या पणत्या लावताना काळजी घ्या.",
        "ज्ञान प्रबोधिनी दलाचा हा कौतुकास्पद उपक्रम आहे.",
        "हाय स्पीड इलेक्ट्रिक स्कूटर कमी बजेटमध्ये लाँच झाली.",
        "शेतकरी बांधवांसाठी राज्य सरकारने नवीन योजना जाहीर केली.",
    ]
    for sentence in traps:
        res = classify_dialect_detailed(sentence)
        assert res["dialect"] == "Standard Marathi", f"False positive on: {sentence} -> {res}"
        assert res["dialect_preserved"] is False


def test_sdml_real_dialect_loader_balanced():
    records, src = load_l3cube_dataset("sdml", limit=25)
    assert src == "sdml:sdml.ac.in/narrations"
    assert len(records) == 25
    dialects = {r["dialect"] for r in records}
    assert dialects == {"Varhadi", "Malvani", "Ahirani", "Marathwada", "Kolhapuri"}


def test_wrapper_corpus_levels_a_b_c_d(tmp_path):
    for lvl in ("A", "B", "C", "D"):
        df = load_corpus_by_level(lvl)
        assert not df.empty, f"Level {lvl} returned empty DataFrame"
        w = MarathiLLMWrapper(provider="mock", corpus_level=lvl, feedback_log_path=tmp_path / f"fb_{lvl}.jsonl")
        res = w.chat("माका सांग खय जावचा आसा?")
        assert res["error"] is None
        assert res["corpus_level"] == lvl
        assert res["detected_dialect"] == "Malvani"


def test_hybrid_ml_dialect_classifier():
    from mahachat.dialect_ml import DIALECT_MODEL_PATH, predict_dialect_ml

    if DIALECT_MODEL_PATH.exists():
        # Unseen rural SDML-style sentences without explicit keyword triggers
        pred = predict_dialect_ml("येक दिवस झगडा व्होस त्यास्नीवाली मंग तो कासव सांगस")
        assert pred is None or pred[0] in {"Ahirani", "Varhadi", "Malvani", "Marathwada", "Kolhapuri"}
        # Standard Marathi news should not be misclassified as a regional dialect
        std = classify_dialect_detailed("महाराष्ट्र सरकारने शेतकऱ्यांसाठी नवीन सिंचन योजना जाहीर केली आहे.")
        assert std["dialect"] == "Standard Marathi"
