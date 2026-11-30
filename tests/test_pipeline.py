"""Unit and integration tests for MahaChat preprocessing, validation, and LLM wrapper."""

from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mahachat.benchmark_tasks import evaluate_classification_task
from mahachat.dataset_adapter import build_modified_corpus, load_processed_corpus
from mahachat.llm_wrapper import MarathiLLMWrapper
from mahachat.preprocessing import MarathiPreprocessor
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
