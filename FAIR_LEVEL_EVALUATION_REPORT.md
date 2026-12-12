# MahaChat Fair Evaluation Report: Levels A, B, C, D & Ungrounded Baseline

**Model Evaluated:** `nvidia/nemotron-3.5-bolt-e4b`  
**Evaluation Script:** `scripts/fair_level_evaluation.py`  
**Raw Results JSON:** `outputs/fair_level_evaluation_fixed.json`  

---

## 1. Wrapper Enhancements Applied Before Fair Testing

1. **Dialect-Matched Reply Style Guides (`src/mahachat/llm_wrapper.py`):** Added explicit regional vocabulary/grammar hints (`Malvani`, `Varhadi`, `Ahirani`, `Marathwada`, `Kolhapuri`) when `dialect_preserved=True` so the LLM replies in the user's dialect rather than textbook Marathi.
2. **Eliminated Echoing & Meta-Labels:** Instructed the wrapper not to echo the decoded meaning or emit `उत्तर:` / markdown headers, and to answer directly in 1–3 natural sentences.
3. **Safe Conversational Retrieval (`exclude_hate=True`):** Prevented `hate` / `offensive` / `profane` tweets from being retrieved as conversational grounding examples during `chat()`, while keeping them available for `hate` classification evaluation.

---

## 2. Leakage-Free Held-Out Task Evaluation ($n = 15$ per task, Stratified)

All $45$ stratified held-out test records (`15` `sentiment`, `15` `topic`, `15` `hate`) were **excluded from every level's retrieval pool** to guarantee zero data leakage:

| Mode | Sentiment Acc (M-F1) | Topic Acc (M-F1) | Hate Acc (M-F1) |
| :--- | :---: | :---: | :---: |
| **Ungrounded** (no corpus) | `0.8667` (`0.8667`) | `0.2000` (`0.1292`) | `0.6000` (`0.5734`) |
| **Level A** (`Raw Survey DB`, 696 rows) | `0.8667` (`0.8660`) | `0.2667` (`0.1667`) | `0.6000` (`0.5333`) |
| **Level B** (`Filtered Survey DB`, 670 rows) | `0.8667` (`0.8660`) | `0.3333` (`0.2556`) | `0.5333` (`0.4500`) |
| **Level C** (`L3Cube + Hate`, 1,923 rows) | `0.8000` (`0.7980`) | **`0.6667` (`0.5357`)** | **`0.7333` (`0.7208`)** |
| **Level D** (`Full 4+2 Corpus`, 4,089 rows) | **`0.8667` (`0.8660`)** | **`0.6667` (`0.5357`)** | **`0.7333` (`0.7222`)** |

---

## 3. 25-Prompt Multi-Dialect Chat Evaluation (`15` Colloquial + `10` Unseen SDML)

Evaluated across `Malvani`, `Varhadi`, `Ahirani`, `Marathwada`, and `Kolhapuri`:

| Level | Dialect Detection | Dialect Mirroring | Clean Reply Rate | Dialect Retrieval Coverage |
| :--- | :---: | :---: | :---: | :---: |
| **Level A** (`696` rows) | `80%` | `64%` | `100%` | `0%` |
| **Level B** (`670` rows) | `80%` | `64%` | `92%` | `80%` |
| **Level C** (`1,923` rows) | `80%` | `68%` | `100%` | `8%` |
| **Level D** (`4,089` rows) | **`80%`** | **`72%`** | **`100%`** | **`84%`** |

---

## 4. Key Conclusion

- **Level A (Raw)** and **Level B (Filtered)** lack `MahaNews` and `MahaHate` labels, so they underperform on `topic` (`26.7–33.3%`) and `hate` (`53.3–60.0%`).
- **Level C (L3Cube + Hate)** reaches **`66.7%` topic** and **`73.3%` hate**, but has only `8%` dialect retrieval coverage.
- **Level D (Full `4 + 2` Corpus)** delivers **both** **`80%` dialect detection + `72%` dialect mirroring + `84%` dialect retrieval coverage + `100%` clean replies** in chat **and** **`86.7%` sentiment + `66.7%` topic + `73.3%` hate** on stratified held-out NLP tasks.

![Fair Level Evaluation](outputs/fair_level_evaluation.png)
