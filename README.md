# MahaChat — Marathi Text Corpus Creation, Preprocessing & Global LLM Wrapper

**Project Group:** TY_CS-J08 (FF_180) — *Marathi Text Corpus Creation and Preprocessing for Large Language Models (LLMs)*  
**Base Corpus:** [`l3cube-pune/MarathiNLP`](https://github.com/l3cube-pune/MarathiNLP)

---

## Overview

MahaChat implements a complete end-to-end pipeline that **adapts and modifies `l3cube-pune/MarathiNLP` datasets** to meet standardized LLM corpus requirements, validates data quality, benchmarks corpus metrics against **AI4Bharat IndicNLP**, and exposes the curated corpus through a **lightweight AI wrapper** connected to global LLMs (**Gemini** and **OpenAI / ChatGPT**) for real-world Marathi NLP tasks.

### Architecture & Pipeline Stages

1. **Stage 2 & 4 — Corpus Modification & Preprocessing (`src/mahachat/preprocessing.py`, `src/mahachat/dataset_adapter.py`)**
   - Loads `l3cube-pune` datasets (`MahaSent-MR`, `MahaNews`, `MahaHate`, `MahaEmotions`, `MahaSum`) and optional custom regional CSV/JSONL files.
   - **Primary Filtering:** Discards empty records, spam/URLs, non-Marathi text (Devanagari script ratio check), offensive text, exact duplicates, and near-duplicates (4-gram Jaccard similarity).
   - **Normalization Engine:** Unicode NFC normalization, zero-width character removal, whitespace/punctuation cleanup.
   - **Dialect Preservation Branch:** Detects and preserves regional Maharashtra dialects (*Varhadi*, *Malvani*, *Ahirani*, *Marathwada*, *Kolhapuri*) instead of overwriting authentic dialectal vocabulary.
   - **Standardized Schema Annotation & Export:** Annotates every record with:
     `id`, `text`, `raw_text`, `region`, `dialect`, `sentence_type`, `quality_score`, `language_category`, `dialect_preserved`, `source_dataset`, `task`, `original_label`
     and exports clean **CSV** (`utf-8-sig`) and **JSONL** files to `data/processed/`.

2. **Stage 5 & 6 — Validation & Benchmarking (`src/mahachat/validation.py`)**
   - Automated checks: schema completeness, UTF-8 / Unicode NFC consistency, zero nulls, zero duplicates, and valid quality scores (`0.0–1.0`).
   - Computes valid sentence count, vocabulary size, type-token ratio, duplicate reduction rate, clean-data percentage, and region/dialect distributions alongside **AI4Bharat IndicNLP** and **L3Cube-MahaCorpus** reference baselines.

3. **Stage 6 — Global LLM Wrapper & Feedback Loop (`src/mahachat/llm_wrapper.py`, `src/mahachat/benchmark_tasks.py`)**
   - Connects the curated corpus to **Gemini** or **OpenAI (ChatGPT)** (plus a deterministic `mock` mode for offline testing).
   - Retrieves top-k relevant dialect/task examples from the modified corpus to ground LLM prompts.
   - Supports 7 Marathi tasks: `generate`, `translate`, `qa`, `sentiment`, `topic`, `hate`, and `summarize`.
   - Logs every run (latency, corpus examples used, parsed JSON, errors) to `outputs/wrapper_feedback.jsonl` to feed edge cases back into preprocessing rules.

---

## Project Structure

```text
mahachat/
├── app.py                         # Streamlit interactive dashboard
├── main.py                        # CLI entry point
├── requirements.txt
├── .env.example                   # Environment template (Gemini / OpenAI keys)
├── src/mahachat/
│   ├── config.py                  # Schema, L3Cube registry, dialect markers, baselines
│   ├── preprocessing.py           # Filtering, Unicode NFC, dialect preservation, annotation
│   ├── dataset_adapter.py         # L3Cube-MarathiNLP loader, modifier & CSV/JSONL exporter
│   ├── validation.py              # Correctness checks & Stage 5 benchmarking
│   ├── llm_wrapper.py             # Corpus-grounded AI wrapper (Gemini / OpenAI / Mock)
│   └── benchmark_tasks.py         # Task accuracy & Macro-F1 evaluator
└── tests/
    └── test_pipeline.py           # Automated pytest suite
```

---

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys
Copy `.env.example` to `.env` and set your key:
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash

# Optional for ChatGPT:
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini
```

### 3. CLI Commands
```bash
# Step 1: Load & modify L3Cube-MarathiNLP datasets -> data/processed/marathi_modified_corpus.{csv,jsonl}
python main.py preprocess --datasets mahasent mahanews mahahate --split test --limit 50

# Step 2: Validate schema, Unicode NFC, duplicates & generate benchmark report
python main.py validate

# Step 3: Run a Marathi task with corpus grounding
python main.py ask --task sentiment --input "पुण्यातील नवीन मेट्रो सेवा खूप छान आहे!" --provider gemini
python main.py ask --task translate --input "Marathi dialects vary across regions of Maharashtra." --provider gemini
python main.py ask --task generate --input "कोकणातील पावसाचे वर्णन करा" --dialect Malvani --provider gemini

# Step 4: Evaluate wrapper accuracy & Macro-F1 on modified L3Cube test samples
python main.py evaluate --task sentiment --sample-size 10 --provider gemini
```

### 4. Streamlit Web UI
```bash
streamlit run app.py
```

### 5. Run Tests
```bash
pytest -v
```
