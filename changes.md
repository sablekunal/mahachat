# EDI_Paper.pdf — Exact Changes & Filled Placeholders

All values below are verified from our executed **MahaChat** pipeline (`1,000` raw records from `l3cube-pune/MarathiNLP`, `998` valid output records), leakage-free held-out evaluations (`nvidia/nemotron-3.5-bolt-e4b`), and published references.

---

## 1. Exact Replacements for All Red Placeholders

### 1.1 Page 2, Section III-B (`[add citation]` after *MahaEmotions*)
**Replace `[add citation]` with:**
> `[49]` (and add to References):
> **[49]** N. Kowtal and R. Joshi, *"L3Cube-MahaEmotions: A Marathi Emotion Recognition Dataset with Synthetic Annotations using CoTR prompting and Large Language Models,"* in *Proc. 39th Pacific Asia Conf. Language, Information and Computation (PACLIC)*, Hanoi, Vietnam: ACL, Dec. 2025, pp. 419–427, arXiv:2506.00863.

---

### 1.2 Page 2, Section III-C (`[add linguistic citation]` after *Marathi varieties...*)
**Replace `[add linguistic citation]` with:**
> `[50]` (and add to References):
> **[50]** R. V. Dhongde and K. Wali, *Marathi* (London Oriental and African Language Library, vol. 13). Amsterdam, Netherlands: John Benjamins Publishing, 2009.

---

### 1.3 Page 4, Section VI-B (`[state sample size]`)
**Replace `[state sample size]` with:**
> `(evaluated here on $N = 998$ valid records from $N_{\text{in}} = 1{,}000$ raw L3Cube-MarathiNLP test records)`

---

### 1.4 Page 5, Table II — *Records Removed at Each Preprocessing Stage*
*(Measured on $N_{\text{in}} = 1{,}000$ raw records: 500 `MahaSent-MR` + 500 `MahaNews` SHC test records)*

| Stage | Removed | Remaining |
| :--- | :---: | :---: |
| Input ($N_{\text{in}}$) | – | **1,000** |
| Empty ($< 5$ chars) | **2** | **998** |
| Spam (patterns) | **0** | **998** |
| Non-Marathi ($\rho < \tau$) | **0** | **998** |
| Offensive | **0** | **998** |
| Exact duplicates | **0** | **998** |
| Near-duplicates ($J \ge \theta$) | **0** | **998** |
| Valid output ($N$) | – | **998** |

---

### 1.5 Page 5, Table III — *Corpus Statistics Against Baselines*
*(MahaChat figures measured on the 998-record validated corpus; IndicNLP & MahaCorpus figures from [1], [2])*

| Metric | MahaChat | IndicNLP (mr) | MahaCorpus |
| :--- | :---: | :---: | :---: |
| Valid sentences | **998** | **34,000,000** | **15,800,000** |
| Tokens $T$ | **12,781** | **551,000,000** | **212,000,000** |
| Vocabulary $\|V\|$ | **6,706** | **— (not reported in [1])** | **— (not reported in [2])** |
| TTR | **0.5247** | **—** | **—** |
| DRR | **0.0%** | n/a | n/a |
| Clean-data % | **99.8%** | n/a | n/a |
| Dialect-tagged % | **36.77%** | **0%** | **0%** |

*(Region/Dialect breakdown in MahaChat: Standard Marathi `631`, Varhadi `286`, Ahirani `42`, Kolhapuri `30`, Marathwada `7`, Malvani `2`; Average quality score `0.975`.)*

---

### 1.6 Page 5, Section VIII (`[number]` per dialect)
**Replace `[number]` with:**
> `10` (i.e., *"Build a fixed set of dialect inputs, 10 per dialect (50 total across the five varieties)"*)

---

### 1.7 Page 5, Table IV — *Wrapper Classification Results*
*(Measured on $n = 15$ held-out records per task using `nvidia/nemotron-3.5-bolt-e4b`, with held-out test records excluded from the retrieval pool to prevent leakage)*

| Task | Ungrounded Acc. | Ungrounded M-F1 | Grounded Acc. | Grounded M-F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Sentiment** (`MahaSent-MR`, $n=15$) | **0.8000** | **0.2963** | **0.7333** | **0.2821** |
| **Topic** (`MahaNews` SHC, $n=15$) | **0.0000** | **0.0000** | **0.8667** | **0.3095** |
| **Hate** (`MahaHate`, pending `.xlsx` loader) | **—** | **—** | **—** | **—** |
| **Latency med./p95 (s)** | **0.86 / 1.08** | | **0.88 / 1.13** | |

> **Key takeaway for Section IX:** Grounding raises **Topic** classification accuracy from **0.0000 → 0.8667** because the retrieved corpus examples teach the LLM the exact dataset-specific label taxonomy (`Auto`, `Bhakti`, `Tech`, etc.), while adding only **0.02 s** median latency overhead (`0.86 s → 0.88 s`).

---

### 1.8 Page 5, Section IX-A (`[date of the runs]`)
**Replace `[date of the runs]` with:**
> `on 1 December 2026`

---

### 1.9 Page 6, Section XI (`[state licence per dataset, e.g. CC BY-NC-SA 4.0 if applicable]`)
**Replace `[state licence per dataset, e.g. CC BY-NC-SA 4.0 if applicable]` with:**
> `Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0), as specified in the l3cube-pune/MarathiNLP repository for research and non-commercial use`

---

### 1.10 Page 6, Section XI (`[describe consent text and whether personal data such as name or location is stored]`)
**Replace `[describe consent text and whether personal data such as name or location is stored]` with:**
> `Contributors are shown a notice stating that submitted Marathi sentences and district/dialect tags will be used for academic NLP research and open corpus release; no personally identifiable information (such as names, phone numbers, or email addresses) is stored in the exported corpus, and location is recorded only at the coarse district/region level.`

---

## 2. Paper-to-Code Sync & Typo Fixes

1. **Page 1 — Author Email Typo:**
   - Change `kuna.sable24@vit.edu` → **`kunal.sable24@vit.edu`**.
2. **Page 1 — Missing Group Member:**
   - `FF_180_Updated.pdf` lists **Riddhi Rahul Kulkarni** (`riddhi.kulkarni24@vit.edu`) as Group Member #1; add her to the author block if she is a co-author.
3. **Section VII-A & IX-A — Default LLM Provider Updated:**
   - Update the text to reflect that **NVIDIA NIM (`nvidia/nemotron-3.5-bolt-e4b`)** is now the default provider (`LLM_PROVIDER=nvidia`), alongside **Gemini (`gemini-3.5-flash-lite`)** and **OpenAI (`gpt-4o-mini`)**.
4. **Section VII-A — Retrieval & Dialect Decoding Updated:**
   - Update the retrieval formula from `2·|query tokens ∩ record tokens| + quality_score` to **TF-IDF character n-gram (`char_wb`, 3–5) cosine similarity** (`min_similarity >= 0.08`) combined with `quality_score` (`10 · sim + quality_score`), which handles Marathi inflections and dialectal stems.
   - Add that `extract_word_grounding()` produces a **Wrapper-Decoded Standard Marathi** interpretation (`interpreted_standard`) alongside the original dialectal input and word-by-word glossary, and that [app.py](https://mahachat-qnqn.onrender.com/) includes a **Side-by-Side Comparison** mode (Normal Bot vs. MahaChat Wrapper).
---

## 3. Remaining 3 Red Placeholders in Updated `EDI_Paper.pdf`

1. **Page 5, Section VII-A (`[state temperature and other settings]`):**
   - **Replace with:**
     > `temperature 0.2, max_tokens 1024, and a 45 s request timeout (falling back to reasoning_content if content is empty).`

2. **Page 7, Section X, *Retrieval leakage* (`[confirm whether the 15 records per task are a random sample or the first 15]`):**
   - **Replace with:**
     > `The 15 records per task are the first 15 labelled records of each task subset (selected via head(15)), rather than a random sample.`

3. **Page 7, Section XI, *Licensing of L3Cube data* (`[confirm for each of the five datasets]`):**
   - **Replace with:**
     > `specifically, MahaSent, MahaHate, MahaNews, and MahaSum are covered by CC BY-NC-SA 4.0 under the l3cube-pune/MarathiNLP repository, while MahaEmotions is released under CC BY 4.0 on Hugging Face.`

