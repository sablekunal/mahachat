"""Streamlit Dashboard for MahaChat (FF_180): Corpus-Grounded Marathi AI Chatbot Wrapper."""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mahachat.benchmark_tasks import evaluate_classification_task
from mahachat.config import CORPUS_LEVELS, L3CUBE_DATASETS, PROCESSED_DATA_DIR
from mahachat.dataset_adapter import build_modified_corpus, load_corpus_by_level, load_processed_corpus
from mahachat.llm_wrapper import MarathiLLMWrapper, SUPPORTED_TASKS
from mahachat.validation import generate_validation_report

st.set_page_config(page_title="MahaChat — Marathi AI Chatbot Wrapper", layout="wide")
st.title("MahaChat: Corpus-Grounded Marathi AI Chatbot Wrapper")
st.caption(
    "TY_CS-J08 (FF_180) • Enables Global LLMs (ChatGPT / Gemini) to Understand Regional & Colloquial Marathi Words"
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

tab_chat, tab_corpus, tab_val, tab_eval = st.tabs(
    [
        "1. Marathi AI Chatbot Wrapper",
        "2. Modify L3Cube Corpus",
        "3. Validation & Benchmark",
        "4. Task Evaluation",
    ]
)

with tab_chat:
    st.subheader("Chat with MahaChat (Dialect & Marathi Word Understanding)")
    col_p, col_lvl, col_g, col_cmp, col_clr = st.columns([1.6, 2.6, 1.8, 2.0, 1.0])
    chat_provider = col_p.selectbox("LLM Provider", ["nvidia", "gemini", "openai", "mock"], index=0, key="chat_prov")
    corpus_level = col_lvl.selectbox(
        "Corpus Level (A / B / C / D)",
        options=list(CORPUS_LEVELS.keys()),
        index=3,
        format_func=lambda k: CORPUS_LEVELS[k]["label"],
        key="chat_level",
    )
    use_grounding = col_g.checkbox(
        "Enable MahaChat Wrapper", value=True, key="chat_ground"
    )
    compare_mode = col_cmp.checkbox(
        "Compare Side-by-Side (Normal vs Wrapper)", value=True, key="chat_cmp"
    )
    if col_clr.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()
    st.caption(f"Active Corpus: **{CORPUS_LEVELS[corpus_level]['label']}** — {CORPUS_LEVELS[corpus_level]['description']}")

    st.markdown("**Try regional/colloquial Marathi prompts that standard chatbots often miss:**")
    sample_cols = st.columns(3)
    sample_prompt = None
    if sample_cols[0].button("Malvani: माका आज गावाक जावचा आसा, पन बस खय भेटतली?"):
        sample_prompt = "माका आज गावाक जावचा आसा, पन बस खय भेटतली?"
    if sample_cols[1].button("Varhadi: काऊन बे, आज काय करून राह्यलो?"):
        sample_prompt = "काऊन बे, आज काय करून राह्यलो?"
    if sample_cols[2].button("Ahirani: मना भाऊ आज गावाकडं गेला शे, तुना काय बेत हाय?"):
        sample_prompt = "मना भाऊ आज गावाकडं गेला शे, तुना काय बेत हाय?"

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("compare"):
                c_norm, c_wrap = st.columns(2)
                with c_norm:
                    st.markdown("**Normal Bot (Without Wrapper)**")
                    st.write(msg["compare"]["normal_reply"])
                with c_wrap:
                    lvl_tag = f"Level {msg.get('meta', {}).get('corpus_level', 'D')}"
                    st.markdown(f"**MahaChat Wrapper ({lvl_tag} Grounded)**")
                    st.write(msg["content"])
            else:
                st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                meta = msg["meta"]
                with st.expander("Wrapper Grounding Inspector (What MahaChat Understood)"):
                    st.write(
                        f"**Corpus Level:** {meta.get('corpus_level', 'D')} • "
                        f"**Detected Region / Dialect:** {meta['detected_region']} / {meta['detected_dialect']} "
                        f"• **Latency:** {meta['latency_ms']} ms"
                    )
                    if meta.get("interpreted_standard"):
                        st.info(f"**Wrapper-Decoded Standard Marathi:** {meta['interpreted_standard']}")
                    if meta.get("glossary_matches"):
                        st.markdown("**Marathi Dialect Words Resolved:**")
                        st.table(pd.DataFrame(meta["glossary_matches"]))
                    if meta.get("corpus_examples"):
                        st.markdown("**Retrieved L3Cube Corpus Examples:**")
                        st.table(pd.DataFrame(meta["corpus_examples"]))

    user_msg = st.chat_input("मराठीत किंवा बोलीभाषेत काहीही विचारा...") or sample_prompt
    if user_msg:
        st.session_state.chat_history.append({"role": "user", "content": user_msg})
        try:
            df = load_corpus_by_level(corpus_level)
        except FileNotFoundError:
            df = pd.DataFrame()

        wrapper = MarathiLLMWrapper(corpus_df=df, provider=chat_provider, corpus_level=corpus_level)
        with st.spinner("Running MahaChat Wrapper..."):
            res = wrapper.chat(
                user_message=user_msg,
                history=st.session_state.chat_history[:-1],
                use_corpus_grounding=use_grounding,
            )
            compare_data = None
            if compare_mode:
                normal_res = wrapper.chat(
                    user_message=user_msg,
                    history=st.session_state.chat_history[:-1],
                    use_corpus_grounding=False,
                )
                compare_data = {
                    "normal_reply": normal_res.get("error") or normal_res["reply"],
                }

        if res.get("error"):
            reply_text = f"Error from `{chat_provider}`: {res['error']}"
        else:
            reply_text = res["reply"]

        st.session_state.chat_history.append(
            {"role": "assistant", "content": reply_text, "meta": res, "compare": compare_data}
        )
        st.rerun()

with tab_corpus:
    st.subheader("Stage 2–4: Modify & Preprocess L3Cube-MarathiNLP Datasets")
    selected_ds = st.multiselect(
        "Select L3Cube-Pune Datasets",
        options=list(L3CUBE_DATASETS.keys()),
        default=["mahasent", "mahanews", "mahahate"],
    )
    col1, col2 = st.columns(2)
    split = col1.selectbox("Split", ["test", "train", "validation"], index=0)
    limit = col2.number_input("Max records per dataset", min_value=5, max_value=2000, value=50)

    if st.button("Run Preprocessing & Export CSV/JSONL", type="primary"):
        if not selected_ds:
            st.warning("Select at least one dataset.")
        else:
            with st.spinner("Loading, cleaning, preserving dialects, and annotating..."):
                result = build_modified_corpus(
                    dataset_keys=selected_ds,
                    split=split,
                    limit_per_dataset=int(limit),
                )
            st.success(f"Exported {result['record_count']} clean records!")
            st.json(result["stats"])
            st.write("Saved CSV:", result["csv_path"])
            st.write("Saved JSONL:", result["jsonl_path"])

    corpus_csv = PROCESSED_DATA_DIR / "marathi_modified_corpus.csv"
    if corpus_csv.exists():
        st.markdown("#### Preview of Modified Corpus")
        st.dataframe(pd.read_csv(corpus_csv, encoding="utf-8-sig").head(25), use_container_width=True)

with tab_val:
    st.subheader("Stage 5 & 6: Automated Correctness Checks & Benchmarking")
    if st.button("Run Validation & Benchmark Report"):
        try:
            df = load_processed_corpus()
            report = generate_validation_report(df)
            v = report["validation"]
            m = report["metrics"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Schema & Checks Passed", "PASS" if v["passed"] else "FAIL")
            c2.metric("Valid Sentences", m["valid_sentence_count"])
            c3.metric("Vocabulary Size", m["vocabulary_size"])
            c4.metric("Dialect Preserved %", f"{m['dialect_preserved_pct']}%")
            st.json(report)
        except FileNotFoundError as exc:
            st.error(str(exc))

with tab_eval:
    st.subheader("Stage 6: Automated Task Evaluation on Modified MarathiNLP")
    col_e1, col_e2, col_e3 = st.columns([1.5, 2.5, 1.5])
    eval_provider = col_e1.selectbox("Provider", ["nvidia", "gemini", "openai", "mock"], key="eval_prov")
    eval_level = col_e2.selectbox(
        "Corpus Level (A / B / C / D)",
        options=list(CORPUS_LEVELS.keys()),
        index=3,
        format_func=lambda k: CORPUS_LEVELS[k]["label"],
        key="eval_level",
    )
    eval_task = col_e3.selectbox("Task", ["sentiment", "topic", "hate"], key="eval_task")
    sample_n = st.slider("Sample size", min_value=2, max_value=30, value=5)
    if st.button("Run Benchmark Evaluation"):
        try:
            df = load_corpus_by_level(eval_level)
            wrapper = MarathiLLMWrapper(corpus_df=df, provider=eval_provider, corpus_level=eval_level)
            with st.spinner("Evaluating..."):
                rep = evaluate_classification_task(
                    wrapper=wrapper,
                    corpus_df=df,
                    task=eval_task,
                    sample_size=sample_n,
                )
            st.metric("Accuracy", rep["accuracy"])
            st.metric("Macro F1", rep["macro_f1"])
            st.dataframe(pd.DataFrame(rep["details"]), use_container_width=True)
        except FileNotFoundError as exc:
            st.error(str(exc))
