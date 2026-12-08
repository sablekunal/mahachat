# MahaChat Fair Evaluation Report: Levels A, B, C, D & Ungrounded Baseline

**Model Evaluated:** `nvidia/nemotron-3.5-bolt-e4b`  
**Evaluation Script:** `scripts/fair_level_evaluation.py`  
**Raw Results JSON:** `outputs/fair_level_evaluation.json`  

---

## 1. Wrapper Enhancements Applied Before Fair Testing

1. **Dialect-Matched Reply Style Guides (`src/mahachat/llm_wrapper.py`):** Added explicit regional vocabulary/grammar hints (`Malvani`, `Varhadi`, `Ahirani`, `Marathwada`, `Kolhapuri`) when `dialect_preserved=True` so the LLM replies in the user's dialect rather than textbook Marathi.
2. **Eliminated Echoing & Meta-Labels:** Instructed the wrapper not to echo the decoded meaning or emit `उत्तर:` / markdown headers, and to answer directly in 1–3 natural sentences.
3. **Safe Conversational Retrieval (`exclude_hate=True`):** Prevented `hate` / `offensive` / `profane` tweets from being retrieved as conversational grounding examples during `chat()`, while keeping them available for `hate` classification evaluation.

---

## 2. Leakage-Free Held-Out Task Evaluation ($n = 15$ per task)

All $45$ held-out test records (`15` `sentiment`, `15` `topic`, `15` `hate`) were **excluded from every level's retrieval pool** to guarantee zero data leakage:

| Mode | Sentiment Acc (M-F1) | Topic Acc (M-F1) | Hate Acc (M-F1) |
| :--- | :---: | :---: | :---: |
| **Ungrounded** (no corpus) | `0.8000` (`0.2963`) | `0.0000` (`0.0000`) | `0.2667` (`0.1404`) |
| **Level A** (`Raw Survey DB`, 696 rows) | `0.8000` (`0.2963`) | `0.0000` (`0.0000`) | `0.2000` (`0.0833`) |
| **Level B** (`Filtered Survey DB`, 670 rows) | `0.8000` (`0.2963`) | `0.0000` (`0.0000`) | `0.2000` (`0.1111`) |
| **Level C** (`L3Cube + Hate`, 1,966 rows) | `0.7333` (`0.2821`) | **`0.8667` (`0.3095`)** | **`0.4000` (`0.1905`)** |
| **Level D** (`Full 4+2 Corpus`, 3,634 rows) | `0.7333` (`0.2821`) | **`0.8667` (`0.3095`)** | **`0.4000` (`0.1905`)** |

---

## 3. 15-Prompt Multi-Dialect Chat Evaluation (3 Prompts × 5 Dialects)

Evaluated across `Malvani`, `Varhadi`, `Ahirani`, `Marathwada`, and `Kolhapuri`:

| Level | Dialect Detection | Dialect Mirroring | Clean Reply Rate | Dialect-Matched Retrieval | Median Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Level A** (`696` rows) | `100%` | `73%` | `100%` | **`0%`** | `677.9 ms` |
| **Level B** (`670` rows) | `100%` | **`80%`** | `100%` | **`100%`** | `637.7 ms` |
| **Level C** (`1,966` rows) | `100%` | `73%` | `100%` | **`0%`** | `617.0 ms` |
| **Level D** (`3,634` rows) | `100%` | **`80%`** | `100%` | **`100%`** | `632.9 ms` |

---

## 4. Key Conclusion

- **Level A (Raw)** and **Level B (Filtered)** lack `MahaNews` and `MahaHate` labels, so they cannot ground `topic` (`0%`) or `hate` (`20%`).
- **Level C (L3Cube + Hate)** excels on `topic` (`86.67%`) and `hate` (`40%`), but has `0%` dialect-matched retrieval.
- **Level D (Full `4 + 2` Corpus)** is the only mode that delivers **both** **`100%` dialect-matched retrieval + `80%` dialect mirroring + `100%` clean replies** in chat **and** **`86.67%` topic + `40.00%` hate** on held-out NLP tasks.

![Fair Level Evaluation](outputs/fair_level_evaluation.png)
