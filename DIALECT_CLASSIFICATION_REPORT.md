# MahaChat Dialect Classification, Data Labeling & Corpus Cleaning Report

**Project:** MahaChat (`TY_CS-J08 / FF_180`)  
**Reference:** Survey of Dialects of the Marathi Language ([sdml.ac.in/mr](https://sdml.ac.in/mr), [sdml.ac.in/data-raw-mr](https://sdml.ac.in/data-raw-mr)) & `l3cube-pune/MarathiNLP`  

---

## 1. Aspects of the Data & Labeling Schema

Every record in the MahaChat corpus (`data/processed/marathi_modified_corpus.csv` / `.jsonl`) is annotated across **12 standardized fields** (`CORPUS_COLUMNS` in `src/mahachat/config.py`), informed by both `l3cube-pune/MarathiNLP` task metadata and the lexical/grammatical dimensions of the SDML Marathi dialect survey:

| Aspect / Field | Allowed Values / Range | How It Is Determined from Sentence Wording |
| :--- | :--- | :--- |
| **`dialect`** | `Standard Marathi`, `Varhadi`, `Malvani`, `Ahirani`, `Marathwada`, `Kolhapuri` | Classified by **Devanagari word-boundary & phrase matching** with tiered evidence weights (`strong=3.0`, `medium=1.5`, `weak=0.5`; threshold `>= 2.0`). |
| **`region`** | `Standard / Pan-Maharashtra`, `Vidarbha`, `Konkan`, `Khandesh`, `Marathwada`, `Western Maharashtra` | Mapped directly from the detected dialect (e.g., *Varhadi → Vidarbha*, *Malvani → Konkan*, *Ahirani → Khandesh*, *Kolhapuri → Western Maharashtra*). |
| **`dialect_preserved`** | `True` / `False` | `True` when regional dialect evidence score `>= 2.0`; prevents aggressive punctuation normalization from stripping authentic regional expressions. |
| **`language_category`** | `standard_marathi`, `dialectal_marathi`, `code_mixed_marathi` | `dialectal_marathi` if `dialect_preserved=True`; `code_mixed_marathi` if `0.35 <= devanagari_ratio < 0.85` (English/Roman + Marathi mix); otherwise `standard_marathi`. |
| **`sentence_type`** | `declarative`, `interrogative`, `exclamatory` | `interrogative` if `?` is present or sentence ends with Marathi/dialectal question particles (`का`, `काय`, `कसे`, `कसा`, `कशी`, `कोण`, `कुठे`, `केव्हा`, `काऊन`, `काहून`, `खय`); `exclamatory` if `!` is present; else `declarative`. |
| **`quality_score`** | `0.000 – 1.000` | Weighted score combining word length (`min(words/8, 1.0) × 0.35`), Devanagari purity (`deva_ratio × 0.45`), punctuation completeness (`0.20` or `0.10`), and dialect bonus (`+0.05`). |
| **`text` & `raw_text`** | Cleaned UTF-8 NFC vs. original raw text | `text` applies Unicode NFC, zero-width char removal, URL/mention stripping, hashtag unwrapping, smart-quote normalization, and whitespace cleanup. |
| **`source_dataset`, `task`, `original_label`, `id`** | Dataset provenance & ground-truth label | Preserved from `MahaSent-MR` (`sentiment`: positive/negative/neutral), `MahaNews` (`topic`), `MahaHate` (`hate`), etc. |

### Dialect-Specific Lexical & Grammatical Markers
- **Malvani (Konkan):** Pronouns `माका`, `मका`, `तुका`; interrogative `खय`; copula `आसा`; negation `न्हय`; `-चा/-चं/-तली` verb forms (`जावचा`, `जावचं`, `येवचा`, `करूचा`, `खाऊचा`, `भेटतली`, `बोलतलो`, `गेलोलो`); dative `गावाक`.
- **Varhadi (Vidarbha):** Interrogative `काऊन`; progressive auxiliaries `राह्यलो`, `राह्यली`, `राह्यले`, `करून राह्यलो`; dative `-ले` pronouns (`मले`, `तुले`, `त्याले`, `तिले`, `याले`, `आम्हाले`, `तुम्हाले`, `कोणाले`, `घराले`); discourse markers `बे`, `बय`, `आहे का बे`, `धोंडा`.
- **Ahirani (Khandesh):** Possessives `मना`, `तुना`, `आम्हना`, `तुम्हना`; copula `शे`; verbs `ऱ्हायना`, `लागना`, `व्हयना`; `-ईसन` conjunctive participles (`जाईसन`, `येईसन`, `करीसन`, `खाईसन`, `बघीसन`, `म्हनीसन`).
- **Marathwada:** Interrogative `काहून`; negation `न्हाई`; dative `तेला`; auxiliaries/phrases `येतंय का`, `जातंय का`, `करतंय का`, `बघावं`.
- **Kolhapuri (Western Maharashtra):** `लय भारी`, `व्हय`, `न्हाय`, `नाद खुळा`, and clause-final/copular `हाय` (excluding English loanword compounds like `हाय स्पीड`, `हाय कोर्ट`, `हाय व्होल्टेज`).

---

## 2. Root-Cause Audit of the Original Corpus

Auditing the previous 998-record processed corpus (`outputs/corpus_before_fix.csv`) revealed that **all 367 records tagged as regional dialects (`36.77%`) were false positives** caused by naive Python `marker in text` substring matching:

| Old Dialect Tag | Old Count | Triggering Substring | Example False-Positive Words in Standard Marathi |
| :--- | :---: | :--- | :--- |
| **Varhadi** | **286** | `"ले"` | `झालेला`, `भरकटलेला`, `असलेले`, `दिले`, `सांगितले` |
| **Ahirani** | **42** | `"शे"` (33), `"मना"` (9) | `शेवटही`, `विशेष`, `पैशे`, `प्रवेश`, `मनात`, `मनापासून` |
| **Kolhapuri** | **30** | `"राव"` (20), `"हाय"` (7), `"भाऊ"` (3) | `पुनरावलोकन`, `राजकुमार राव`, `सहाय्यक`, `व्हायला`, `भाऊसाहेब` |
| **Marathwada** | **7** | `"लय"` (4), `"तेला"` (3) | `न्यायालय`, `न्यायालयीन`, `साक्षरतेला`, `तेलाच्या` |
| **Malvani** | **2** | `"तुका"` (2) | `कौतुकाचे`, `कौतुकास्पद` |

Additionally, **46 code-mixed records** were misclassified under `dialectal_marathi` because the false-positive dialect flag took precedence over `code_mixed_marathi`.

---

## 3. Implemented Fixes & Automation

1. **`src/mahachat/config.py`**:
   - Replaced raw substring markers (such as bare `"ले"`) with explicit word/phrase tokens (`DIALECT_MARKERS`).
   - Added tiered `DIALECT_RULES` (`strong`, `medium`, `weak`) with `DIALECT_SCORE_THRESHOLD = 2.0` and `HIGH_LOANWORD_FOLLOWERS` to filter out `"हाय स्पीड"` / `"हाय कोर्ट"`.
   - Expanded `MARATHI_WORD_GLOSSARY` with Varhadi, Ahirani, and Malvani tokens (`मले`, `तुले`, `त्याले`, `तिले`, `आम्हाले`, `तुम्हाले`, `कोणाले`, `न्हय`, `व्हयना`, `करीसन`).
2. **`src/mahachat/preprocessing.py`**:
   - Implemented `classify_dialect_detailed()` using Unicode NFC normalization, Devanagari token extraction (`[\u0900-\u097F]+`), and Devanagari-safe phrase boundaries `(?<![\u0900-\u097F])...(?![\u0900-\u097F])` (because `\b` splits on Devanagari combining matras).
   - Updated `detect_dialect_and_region()` to wrap `classify_dialect_detailed()` while preserving its 3-tuple return signature.
   - Enhanced `classify_sentence_type()` to strip trailing punctuation and recognize dialectal interrogatives (`काऊन`, `काहून`, `खय`).
3. **`scripts/audit_and_compare.py` & `tests/test_pipeline.py`**:
   - Built an automated before/after comparison and a 35-sentence gold-standard dialect benchmark.
   - Added regression tests covering all 5 dialects and 10 Standard Marathi false-positive traps.

---

## 4. Before vs. After Results

### 4.1 Old Buggy DB vs. Rebuilt Real SDML-Grounded DB (`MahaSent-MR` + `MahaNews` + `SDML`)

| Metric | Before Fix (Old Pipeline, $N_{\text{in}}=1{,}000$) | Rebuilt Real DB (L3Cube + SDML, $N_{\text{in}}=1{,}500$) |
| :--- | :---: | :---: |
| **Valid Output Records** | 998 (2 empty removed) | **1,496** (2 empty, 1 non-Marathi, 1 dup removed) |
| **Standard Marathi** | 631 (367 false-positive dialect tags) | **998** (`MahaSent-MR` + `MahaNews`, 0 false positives) |
| **Varhadi (*Vidarbha*)** | 286 (fake substring `"ले"`) | **100** (real SDML speakers) |
| **Kolhapuri (*Western MH*)** | 30 (fake substring `"राव"`/`"हाय"`/`"भाऊ"`) | **100** (real SDML speakers) |
| **Marathwada** | 7 (fake substring `"लय"`/`"तेला"`) | **100** (real SDML speakers) |
| **Ahirani (*Khandesh*)** | 42 (fake substring `"शे"`/`"मना"`) | **99** (real SDML speakers) |
| **Malvani (*Konkan*)** | 2 (fake substring `"तुका"`) | **99** (real SDML speakers) |
| **`standard_marathi` (`language_category`)** | 542 | **863** |
| **`code_mixed_marathi` (`language_category`)** | 89 | **135** (+46 recovered) |
| **`dialectal_marathi` (`language_category`)** | 367 (false positives) | **498** (33.29%, 100% real SDML speakers) |
| **`sentence_type` (decl / excl / interr)** | 735 / 172 / 91 | **1,217 / 170 / 109** |
| **Schema / NFC / Duplicate Validation** | Passed | **Passed (0 nulls, 0 dups, 0 non-NFC)** |

*(Full JSON diff saved to `outputs/dialect_cleaning_comparison.json` and `outputs/corpus_validation_report.json`.)*

### 4.2 Gold-Standard Dialect Classifier Benchmark (`scripts/audit_and_compare.py`)

Evaluated on **35 held-out sentences** (5 each for *Malvani*, *Varhadi*, *Ahirani*, *Marathwada*, *Kolhapuri*, plus 10 *Standard Marathi* false-positive traps):

- **Overall Accuracy:** `1.0000` (**35 / 35**)
- **Macro-F1:** `1.0000`
- **Per-Class Precision / Recall / F1:** `1.0000` across all 6 classes (`Ahirani`, `Kolhapuri`, `Malvani`, `Marathwada`, `Standard Marathi`, `Varhadi`).

### 4.3 Automated Test Suite (`pytest -v`)
- **5 / 5 tests passed** (`test_preprocessing_filters_and_preserves_dialects`, `test_build_modified_corpus_and_validate`, `test_llm_wrapper_mock_tasks_and_evaluation`, `test_dialect_classifier_precision_and_no_substring_false_positives`, `test_sdml_real_dialect_loader_balanced`).

---

## 5. Visual Comparison Charts

1. **Dialect Distribution (Before vs. After Cleaning):**  
   ![Dialect Distribution Before vs. After](outputs/comparison_dialect_before_after.png)
2. **Language Category & Sentence Type (Before vs. After Cleaning):**  
   ![Language Category and Sentence Type Comparison](outputs/comparison_categories_before_after.png)
3. **Gold-Standard Dialect Classifier Benchmark (Precision / Recall / F1):**  
   ![Gold-Standard Dialect Classifier Benchmark](outputs/dialect_benchmark_performance.png)
