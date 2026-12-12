# MahaChat — Corpus-Grounded Marathi AI & Dialect Wrapper Documentation

**Project Group:** `TY_CS-J08 (FF_180)` — *Marathi Text Corpus Creation, Preprocessing & Global LLM Wrapper*  
**Primary Sources:** User Survey DB (`marathi-corpus.db`), Survey of Dialects of the Marathi Language ([sdml.ac.in](https://sdml.ac.in/mr)), & [`l3cube-pune/MarathiNLP`](https://github.com/l3cube-pune/MarathiNLP)  
**Default LLM Evaluated:** `nvidia/nemotron-3.5-bolt-e4b` (also supports Gemini & OpenAI)

---

## 1. System Overview & 12-Field Corpus Schema

MahaChat is a **corpus-grounded Marathi AI Chatbot Wrapper** that decodes regional & colloquial Marathi dialects (*Varhadi*, *Malvani*, *Ahirani*, *Marathwada*, *Kolhapuri*), cleans and validates raw text into a standardized 12-column schema, and grounds LLM responses with dialect-matched corpus examples and a Marathi dialect glossary (`MARATHI_WORD_GLOSSARY`).

| Field | Description / Values |
| :--- | :--- |
| **`id`, `text`, `raw_text`** | Unique record ID, Unicode NFC-normalized cleaned text, and original raw text |
| **`dialect`, `region`, `dialect_preserved`** | `Standard Marathi`, `Varhadi` (*Vidarbha*), `Malvani` (*Konkan*), `Ahirani` (*Khandesh*), `Marathwada`, `Kolhapuri` (*Western Maharashtra*) |
| **`language_category`** | `standard_marathi`, `dialectal_marathi`, `code_mixed_marathi` (`0.35 <= devanagari_ratio < 0.85`) |
| **`sentence_type`** | `declarative`, `interrogative` (`?` or Marathi/dialectal question particles), `exclamatory` (`!`) |
| **`quality_score`** | `0.000 – 1.000` (word length, Devanagari script purity, punctuation completeness, dialect bonus) |
| **`source_dataset`, `task`, `original_label`** | Provenance and ground-truth task label (`sentiment`, `topic`, `hate`, `dialect_narration`, survey category) |

---

## 2. Dialect Classifier Upgrade & Benchmark

### Root Cause Fixed
The original `detect_dialect_and_region()` used naive substring matching (`marker in text`), producing **367 false-positive dialect tags** on Standard Marathi text (e.g., `"ले"` inside `झालेला`, `"शे"` inside `शेवटही`/`विशेष`, `"मना"` inside `मनात`, `"राव"` inside `राजकुमार राव`, `"हाय"` inside `सहाय्यक`/`हाय स्पीड`, `"लय"` inside `न्यायालय`, `"तुका"` inside `कौतुकाचे`).

### Word-Boundary & Weighted-Evidence Classifier
Upgraded `src/mahachat/config.py` and `src/mahachat/preprocessing.py` with:
- Unicode NFC normalization + Devanagari token extraction (`[\u0900-\u097F]+`)
- Devanagari-safe phrase boundaries `(?<![\u0900-\u097F])...(?![\u0900-\u097F])`
- Tiered evidence weights (`strong=3.0`, `medium=1.5`, `weak=0.5`; threshold `>= 2.0`) and loanword exclusion for `"हाय"` (`हाय स्पीड`, `हाय कोर्ट`, etc.)

### Gold-Standard Dialect Benchmark (`N = 35`)
Tested on **35 held-out sentences** (5 per regional dialect + 10 Standard Marathi false-positive traps):
- **Overall Accuracy:** `100.0%` (`35 / 35`) | **Macro-F1:** `1.00` | **Per-Class Precision / Recall / F1:** `1.00` across all 6 classes.

![Gold-Standard Dialect Classifier Benchmark](assets/dialect_benchmark_performance.png)

---

## 3. Survey Database Cleaning & Dialect Naturalization (`marathi-corpus.db`)

Audited `marathi-corpus.db` (`213` sessions, `696` raw responses), removed invalid entries, recalculated real quality metrics in `data/processed/marathi-corpus-cleaned.db`, and naturally adapted regional responses into authentic dialects:

| Metric | Raw `marathi-corpus.db` | Cleaned & Naturalized DB |
| :--- | :---: | :---: |
| **Total / Valid Responses** | `696` | **`670`** (`96.26%` retention) |
| **Gibberish Removed** | `0` | **`8`** (Latin keyboard-smash filtered) |
| **Romanized (Non-Devanagari) Removed** | `0` | **`18`** (`devanagari_ratio < 0.35`) |
| **Paste-Attempt Rows Flagged** | `0` (all `flagged=0`) | **`8`** (`flagged=1, paste_detected`) |
| **Quality Score** | `100.0` (dummy constant) | **`99.9`** (`0.999` normalized, computed per record) |
| **Dialect Distribution** | Self-reported only (unverified) | **`541` Standard, `51` Varhadi, `48` Malvani, `14` Ahirani, `10` Marathwada, `6` Kolhapuri (`19.25%` dialectal)** |

![Survey DB Cleaning and Dialect Verification](assets/db_cleaning_comparison.png)

---

## 4. Multi-Level Corpus Architecture (Levels A, B, C, D)

| Level | Mode | Contents | Records |
| :--- | :--- | :--- | :---: |
| **Level A** | `1: Raw Data` | Unfiltered raw survey responses (`data/raw/corpus_level_a_raw.csv`) | **`696`** |
| **Level B** | `2: Filtered Data` | Cleaned & dialect-naturalized survey DB (`data/processed/corpus_level_b_filtered.csv`) | **`670`** |
| **Level C** | `3: L3Cube + Hate` | `MahaSent-MR`, `MahaNews`, `MahaHate` (`.xlsx`), `HateEval-Mr` (`data/processed/corpus_level_c_l3cube_hate.csv`) | **`1,923`** |
| **Level D** | `4 + 2: Full Corpus` | Level B Filtered + Twitter/Social (`MahaSent_ST`, `MahaSent_All`) + L3Cube + Hate + SDML (`data/processed/marathi_modified_corpus.csv`) | **`4,089`** |

### Full Corpus (Level D) Validation Statistics
- **Total Raw → Valid:** `4,170 → 4,089` (`98.06%` clean; `12` empty, `13` spam, `20` non-Marathi, `21` offensive, `15` duplicates removed)
- **Tokens / Vocabulary:** `56,556` total tokens | `19,955` unique vocabulary | `TTR: 0.3528` | Avg Quality: `0.955` | Dialect-Preserved: `16.14%` (`660` rows)
- **Validation (`python main.py validate`):** **PASSED** (`0` nulls, `0` empty, `0` exact duplicates, `0` non-NFC)

![Dialect Distribution Before vs After](assets/comparison_dialect_before_after.png)
![Language Category and Sentence Type Comparison](assets/comparison_categories_before_after.png)

---

## 5. Fair Leakage-Free Evaluation (Levels A, B, C, D vs. Ungrounded)

All **45 stratified held-out test records** (`15` `sentiment`, `15` `topic`, `15` `hate`) were excluded from every level's retrieval pool (`0` leakage), alongside a **25-prompt multi-dialect chat benchmark** (`15` colloquial + `10` unseen SDML prompts across `5` dialects):

| Mode | Sentiment Acc (M-F1) | Topic Acc (M-F1) | Hate Acc (M-F1) | Chat Detection | Chat Mirroring | Dialect Retrieval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ungrounded** | `0.8667` (`0.8667`) | `0.2000` (`0.1292`) | `0.6000` (`0.5734`) | — | — | — |
| **Level A** (*Raw*) | `0.8667` (`0.8660`) | `0.2667` (`0.1667`) | `0.6000` (`0.5333`) | `80%` | `64%` | `0%` |
| **Level B** (*Filtered*) | `0.8667` (`0.8660`) | `0.3333` (`0.2556`) | `0.5333` (`0.4500`) | `80%` | `64%` | `80%` |
| **Level C** (*L3Cube+Hate*) | `0.8000` (`0.7980`) | **`0.6667` (`0.5357`)** | **`0.7333` (`0.7208`)** | `80%` | `68%` | `8%` |
| **Level D** (*Full 4+2*) | **`0.8667` (`0.8660`)** | **`0.6667` (`0.5357`)** | **`0.7333` (`0.7222`)** | **`80%`** | **`72%`** | **`84%`** |

![Fair Evaluation Across All Corpus Levels](assets/fair_level_evaluation.png)

---

## 6. Quick Start & Verification

```bash
# Run automated test suite (6/6 passing)
pytest -v

# Validate the active processed corpus
python main.py validate

# Ask MahaChat using a specific corpus level (A, B, C, or D)
python main.py ask --task chat --level D --input "माका सांग खय जावचा आसा?"

# Launch Streamlit interactive dashboard (with Level A/B/C/D selector)
streamlit run app.py
```
