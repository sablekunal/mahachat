# MahaChat — Marathi Text Corpus Creation, Preprocessing & Global LLM Wrapper

**Project Group:** TY_CS-J08 (FF_180) — *Marathi Text Corpus Creation and Preprocessing for Large Language Models (LLMs)*  
**Base Corpus:** [`l3cube-pune/MarathiNLP`](https://github.com/l3cube-pune/MarathiNLP)

---

## Overview

MahaChat is a **corpus-grounded Marathi AI Chatbot Wrapper** (not just a translator). It enables global LLMs (**ChatGPT / OpenAI** and **Gemini**) to accurately understand regional, dialectal, and colloquial Marathi words (e.g., *Malvani*, *Varhadi*, *Ahirani*, *Marathwada*, *Kolhapuri*) that standard chatbots often misinterpret or treat as out-of-vocabulary.

It implements a complete end-to-end pipeline that **adapts and modifies `l3cube-pune/MarathiNLP` datasets** to meet standardized LLM corpus requirements, validates data quality, benchmarks corpus metrics against **AI4Bharat IndicNLP**, and grounds the chatbot in both the curated corpus and a Marathi dialect word glossary.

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
LLM_PROVIDER=nvidia
NVIDIA_API_KEY=your_nvidia_nim_api_key
NVIDIA_MODEL=nvidia/nemotron-3.5-bolt-e4b
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1

# Optional Gemini / ChatGPT:
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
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

---

## Normal Chatbot vs. MahaChat Wrapper (Observed Comparison)

Tested live with `gemini-3.5-flash-lite` on regional Marathi prompts using `use_corpus_grounding=False` (Normal Chatbot) vs. `use_corpus_grounding=True` (MahaChat Wrapper with `MARATHI_WORD_GLOSSARY` + `l3cube-pune/MarathiNLP` corpus grounding):

| Dialect / Prompt | Normal Chatbot (Ungrounded) | MahaChat Wrapper (Corpus + Dialect Grounded) |
| :--- | :--- | :--- |
| **Malvani:** `माका सांग खय जावचा आसा?` | Replied in standard Marathi with an English translation note: *"तुम्हाला नक्की कुठे जायचं आहे? ... (Konkani/Marathi: Tell me where exactly you want to go...)"* (1978 ms) | Detected **Malvani / Konkan**, resolved `माका → मला`, `आसा → आहे`, `खय → कुठे` + 3 corpus examples, and replied naturally **in Malvani**: *"अरे, तुका खय जावचा आसा ते मका सांग ना! ... सांग, काय काम आसा किंवा कुठल्या गावाला जावचं आसा?"* (1119 ms) |
| **Varhadi:** `काऊन बे, आज काय करून राह्यलो?` | Generic casual reply: *"अरे भाऊ, काय नाय, बसलोय जरा निवांत! ..."* (951 ms) | Detected **Varhadi / Vidarbha**, resolved `काऊन → का / कशासाठी`, `राह्यलो → करत आहे / राहिलो` + 3 corpus examples, and responded with full intent understanding. (1155 ms) |
| **Ahirani + Kolhapuri:** `मना भाऊ आज गावाकडं गेला शे, तुना काय बेत हाय?` | Dropped Ahirani forms and replied in generic Marathi. (1241 ms) | Detected **Ahirani / Khandesh**, resolved `मना → माझा`, `तुना → तुझा`, `शे → आहे`, `हाय → आहे`, `बेत → योजना/प्रकार` + 3 corpus examples, and replied **in matching dialect**: *"तुना भाऊ गावाकडं गेला शे म्हंजे मज्जाच शे मग! ... काही विशेष बेत हाय का तुना?"* (1435 ms) |

