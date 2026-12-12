"""Stage 6: Lightweight AI Wrapper connecting the curated Marathi corpus to Global LLMs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional
import pandas as pd

from .config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LLM_PROVIDER,
    MARATHI_WORD_GLOSSARY,
    NVIDIA_API_KEY,
    NVIDIA_BASE_URL,
    NVIDIA_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    OUTPUTS_DIR,
)
from .preprocessing import (
    detect_dialect_and_region,
    normalize_unicode_and_whitespace,
)


SUPPORTED_TASKS = (
    "chat",
    "generate",
    "qa",
    "sentiment",
    "topic",
    "hate",
    "summarize",
    "translate",
)


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from an LLM response if present."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


class MarathiLLMWrapper:
    """Prompt-based AI wrapper grounding global LLMs with the curated Marathi corpus."""

    def __init__(
        self,
        corpus_df: Optional[pd.DataFrame] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        feedback_log_path: Optional[Path] = None,
        corpus_level: str = "D",
    ) -> None:
        self.corpus_level = corpus_level.strip().upper()
        if corpus_df is not None:
            self.corpus_df = corpus_df
        else:
            try:
                from .dataset_adapter import load_corpus_by_level

                self.corpus_df = load_corpus_by_level(self.corpus_level)
            except Exception:
                self.corpus_df = pd.DataFrame()
        self.provider = (provider or LLM_PROVIDER or "nvidia").lower()
        if model:
            self.model = model
        elif self.provider == "nvidia":
            self.model = NVIDIA_MODEL
        elif self.provider == "gemini":
            self.model = GEMINI_MODEL
        else:
            self.model = OPENAI_MODEL
        self.feedback_log_path = feedback_log_path or (
            OUTPUTS_DIR / "wrapper_feedback.jsonl"
        )

    def retrieve_corpus_examples(
        self,
        query: str,
        task: Optional[str] = None,
        dialect: Optional[str] = None,
        top_k: int = 3,
        min_similarity: float = 0.05,
        exclude_hate: bool = False,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant Marathi examples using TF-IDF char n-gram similarity."""
        if self.corpus_df.empty or "text" not in self.corpus_df.columns:
            return []

        df = self.corpus_df
        if exclude_hate:
            if "task" in df.columns:
                safe_df = df[df["task"].astype(str).str.lower() != "hate"]
                if not safe_df.empty:
                    df = safe_df
            if "original_label" in df.columns:
                safe_df = df[~df["original_label"].astype(str).str.lower().isin({"hate", "offensive", "profane"})]
                if not safe_df.empty:
                    df = safe_df

        if task and "task" in df.columns:
            task_df = df[df["task"] == task]
            if not task_df.empty:
                df = task_df

        if dialect and "dialect" in df.columns:
            dialect_df = df[df["dialect"].str.lower() == dialect.lower()]
            if not dialect_df.empty:
                df = dialect_df

        texts = df["text"].fillna("").astype(str).tolist()
        if not texts:
            return []

        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        corpus_matrix = vectorizer.fit_transform(texts)
        query_vec = vectorizer.transform([query])
        sims = cosine_similarity(query_vec, corpus_matrix).flatten()

        scored = df.copy()
        scored["_sim"] = sims
        scored["_rel_score"] = sims * 10.0 + pd.to_numeric(
            scored.get("quality_score", 0.5), errors="coerce"
        ).fillna(0.5)

        relevant = scored[scored["_sim"] >= min_similarity]
        if relevant.empty:
            relevant = scored

        top_rows = relevant.sort_values("_rel_score", ascending=False).head(top_k)

        return [
            {
                "text": str(r.get("text", "")),
                "dialect": str(r.get("dialect", "Standard Marathi")),
                "region": str(r.get("region", "Maharashtra")),
                "label": str(r.get("original_label", "")),
                "similarity": round(float(r.get("_sim", 0.0)), 3),
            }
            for _, r in top_rows.iterrows()
        ]

    def build_prompt(
        self,
        task: str,
        user_input: str,
        examples: List[Dict[str, Any]],
        target_dialect: Optional[str] = None,
    ) -> str:
        """Construct a structured, corpus-grounded prompt for Marathi NLP tasks."""
        if task not in SUPPORTED_TASKS:
            raise ValueError(f"Unsupported task '{task}'. Choose from {SUPPORTED_TASKS}")

        context_lines = []
        for idx, ex in enumerate(examples, 1):
            label_part = f" | Label: {ex['label']}" if ex.get("label") else ""
            context_lines.append(
                f"{idx}. [{ex['dialect']} / {ex['region']}] {ex['text']}{label_part}"
            )
        corpus_block = "\n".join(context_lines) if context_lines else "(No corpus examples loaded)"

        dialect_note = (
            f"Target dialect/region style: {target_dialect}."
            if target_dialect
            else "Use natural, grammatically accurate Marathi."
        )

        instructions = {
            "chat": (
                f"You are MahaChat, a friendly Marathi AI chatbot. Understand the user's Marathi words, "
                f"regional dialect, and cultural context, and reply naturally in Marathi. {dialect_note}"
            ),
            "generate": (
                f"Generate natural Marathi text for the following prompt. {dialect_note} "
                'Return JSON: {"output": "<marathi text>", "dialect_used": "<dialect>", "notes": "<brief note>"}'
            ),
            "translate": (
                f"Translate the input between English and Marathi accurately. {dialect_note} "
                'Return JSON: {"output": "<translated text>", "source_lang": "<lang>", "target_lang": "<lang>"}'
            ),
            "qa": (
                "Answer the Marathi question using the corpus context when relevant. "
                'Return JSON: {"output": "<marathi answer>", "grounded_in_corpus": true/false}'
            ),
            "sentiment": (
                "Classify the Marathi sentence sentiment as one of: positive, negative, neutral. "
                'Return JSON: {"label": "<positive|negative|neutral>", "confidence": 0.0-1.0, "reason": "<brief>"}'
            ),
            "topic": (
                "Classify the Marathi news/text topic (e.g., state, sports, technology, entertainment, politics, general). "
                'Return JSON: {"label": "<topic>", "confidence": 0.0-1.0, "reason": "<brief>"}'
            ),
            "hate": (
                "Classify the Marathi text as exactly one of: non_hate, hate, offensive, or profane.\n"
                "- non_hate: normal discussion, opinion, or criticism without abuse or slurs.\n"
                "- hate: attacks, dehumanizes, or incites hostility against a protected group, community, religion, caste, or political/social group.\n"
                "- offensive: insults, mocks, or demeans an individual/group without severe profanity or group-wide hate.\n"
                "- profane: contains explicit swear words, vulgar slang, or obscene abuse.\n"
                'Return JSON: {"label": "<non_hate|hate|offensive|profane>", "confidence": 0.0-1.0, "reason": "<brief>"}'
            ),
            "summarize": (
                "Summarize the Marathi text concisely in Marathi. "
                'Return JSON: {"output": "<marathi summary>"}'
            ),
        }

        return (
            "You are a Marathi NLP assistant backed by a regionally diverse, preprocessed Marathi corpus.\n"
            f"Task: {task.upper()}\n"
            f"Instructions: {instructions[task]}\n\n"
            f"Corpus Grounding Examples:\n{corpus_block}\n\n"
            f"Input:\n{user_input}\n"
        )

    def _call_nvidia(self, prompt: str, temperature: float = 0.2) -> str:
        if not NVIDIA_API_KEY:
            raise RuntimeError("NVIDIA_API_KEY is not configured in .env")
        import requests

        url = f"{NVIDIA_BASE_URL.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are MahaChat, a warm, culturally fluent Marathi conversational assistant fluent in all regional dialects of Maharashtra."},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": 1024,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=45)
        if not resp.ok:
            raise RuntimeError(f"NVIDIA NIM API error {resp.status_code}: {resp.text[:300]}")
        msg = resp.json()["choices"][0]["message"]
        return msg.get("content") or msg.get("reasoning_content") or ""

    def _call_gemini(self, prompt: str) -> str:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")
        import google.generativeai as genai

        genai.configure(api_key=GEMINI_API_KEY)
        candidates = [self.model]
        for fallback in (
            "gemini-3.5-flash-lite",
            "gemini-flash-lite-latest",
            "gemini-3.1-flash-lite",
            "gemma-4-26b-a4b-it",
        ):
            if fallback not in candidates:
                candidates.append(fallback)

        last_exc: Optional[Exception] = None
        for model_name in candidates:
            try:
                model = genai.GenerativeModel(model_name)
                response = model.generate_content(prompt)
                self.model = model_name
                return response.text or ""
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "429" in msg or "quota" in msg or "rate" in msg or "404" in msg:
                    continue
                raise
        raise RuntimeError(f"All Gemini models failed: {last_exc}")

    def _call_openai(self, prompt: str) -> str:
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not configured in .env")
        import openai

        openai.api_key = OPENAI_API_KEY
        if hasattr(openai, "OpenAI"):
            client = openai.OpenAI(api_key=OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert Marathi NLP assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            return resp.choices[0].message.content or ""
        resp = openai.ChatCompletion.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are an expert Marathi NLP assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return resp["choices"][0]["message"]["content"] or ""

    def _call_mock(self, task: str, user_input: str, examples: List[Dict[str, Any]]) -> str:
        if task == "sentiment":
            neg_words = ("नाही", "वाईट", "वाया", "अजिबात", "उशिरा")
            label = "negative" if any(w in user_input for w in neg_words) else "positive"
            return json.dumps({"label": label, "confidence": 0.85, "reason": "mock-heuristic"})
        if task == "hate":
            return json.dumps({"label": "non_hate", "confidence": 0.9, "reason": "mock-heuristic"})
        if task == "topic":
            return json.dumps({"label": "general", "confidence": 0.8, "reason": "mock-heuristic"})
        if task == "translate":
            return json.dumps({"output": f"[Mock Translation] {user_input}", "source_lang": "auto", "target_lang": "mr"})
        if task == "summarize":
            return json.dumps({"output": user_input[:120]})
        if task == "qa":
            ctx = examples[0]["text"] if examples else user_input
            return json.dumps({"output": f"संदर्भानुसार उत्तर: {ctx}", "grounded_in_corpus": bool(examples)})
        if task == "chat":
            return f"नमस्कार! मला तुमचा मराठी संदेश समजला: '{user_input}'. मी तुम्हाला नक्कीच मदत करू शकतो."
        return json.dumps({"output": f"मराठी मजकूर: {user_input}", "dialect_used": "Standard Marathi", "notes": "mock"})

    def extract_word_grounding(self, user_message: str) -> Dict[str, Any]:
        """Preprocess user input, resolve regional Marathi words, and build standard interpretation."""
        region, dialect, dialect_preserved = detect_dialect_and_region(user_message)
        cleaned = normalize_unicode_and_whitespace(
            user_message, preserve_dialect=dialect_preserved
        )
        tokens = re.findall(r"[\u0900-\u097FA-Za-z0-9]+|[^\u0900-\u097FA-Za-z0-9\s]+|\s+", cleaned)
        glossary_matches = []
        seen_words = set()
        interpreted_tokens = []

        for tok in tokens:
            if tok in MARATHI_WORD_GLOSSARY:
                info = MARATHI_WORD_GLOSSARY[tok]
                if tok not in seen_words:
                    glossary_matches.append({"word": tok, **info})
                    seen_words.add(tok)
                # Use the primary standard Marathi equivalent
                primary_std = info["standard"].split("/")[0].strip()
                interpreted_tokens.append(primary_std)
            else:
                interpreted_tokens.append(tok)

        interpreted_standard = "".join(interpreted_tokens).strip()
        return {
            "cleaned_text": cleaned,
            "interpreted_standard": interpreted_standard,
            "region": region,
            "dialect": dialect,
            "dialect_preserved": dialect_preserved,
            "glossary_matches": glossary_matches,
        }

    def chat(
        self,
        user_message: str,
        history: Optional[List[Dict[str, str]]] = None,
        use_corpus_grounding: bool = True,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Conversational AI chatbot wrapper that grounds global LLMs on Marathi words & corpus."""
        grounding = self.extract_word_grounding(user_message)
        cleaned = grounding["cleaned_text"]

        if use_corpus_grounding:
            raw_examples = self.retrieve_corpus_examples(
                query=grounding["interpreted_standard"] or cleaned,
                dialect=grounding["dialect"] if grounding["dialect_preserved"] else None,
                top_k=top_k,
                min_similarity=0.03,
                exclude_hate=True,
            )
            examples = [ex for ex in raw_examples if ex.get("similarity", 0.0) >= 0.03]
            if not examples and grounding["dialect_preserved"]:
                # Fall back to top quality examples of the detected dialect when char n-gram overlap is sparse
                examples = raw_examples[:top_k]
        else:
            examples = []

        if use_corpus_grounding:
            glossary_lines = [
                f"- '{m['word']}' ({m['dialect']}) = '{m['standard']}' ({m['meaning']})"
                for m in grounding["glossary_matches"]
            ]
            glossary_block = (
                "\n".join(glossary_lines)
                if glossary_lines
                else "(Standard Marathi / no special dialect words detected)"
            )
            corpus_lines = [
                f"- [{ex['dialect']} / {ex['region']}] {ex['text']}"
                for ex in examples
            ]
            corpus_block = "\n".join(corpus_lines) if corpus_lines else "(None)"

            history_lines = []
            for turn in (history or [])[-6:]:
                role = "User" if turn.get("role") == "user" else "Assistant"
                history_lines.append(f"{role}: {turn.get('content', '')}")
            history_block = "\n".join(history_lines) if history_lines else "(New conversation)"

            dialect_style_hints = {
                "Malvani": (
                    "Grammar & vocabulary for Malvani: माका = मला ('to me', NEVER use माका for 'मी/I'), तुका = तुला, आसा = आहे, खय = कुठे, न्हय = नाही, जावचा/येवचा.\n"
                    "Example:\nUser: माका गावाक जावचा आसा.\nAssistant: तुका खयच्या गावाक जावचा आसा? सांग माका, मी बसची माहिती देतंय."
                ),
                "Varhadi": (
                    "Grammar & vocabulary for Varhadi: मले = मला, मी = I, तुले = तुला, त्याले = त्याला, करून राह्यलो/राह्यली = करत आहे, काऊन = का, व्हतं/व्हती = होतं/होती.\n"
                    "Example:\nUser: काऊन बे, आज काय करून राह्यलो?\nAssistant: अरे मले आज गावात जायचं काम राह्यलं, तुले काही काम व्हतं का?"
                ),
                "Ahirani": (
                    "Grammar & vocabulary for Ahirani: मना = माझा/माझी ('my', NEVER use मना for 'मला'), मले = मला, तुना = तुझा, शे = आहे (replaces आहे — never write 'करतोय शे'), ऱ्हायना = करत आहे, जाईसन/करीसन = जाऊन/करून (never use -ईसन for future tense).\n"
                    "Example:\nUser: मना भाऊ गावाकडं गेला शे, तुना काय बेत हाय?\nAssistant: मी आज घरीच अभ्यास करीसन बसायचा विचार शे, तुना भाऊ कधी येणार शे?"
                ),
                "Marathwada": (
                    "Grammar & vocabulary for Marathwada: काहून = का, न्हाई = नाही (for negations, NEVER write 'काळजी करू न्हाई' — say 'काळजी करू नको'), तेला = त्याला/तिला, लय = खूप, हुतं/हुती = होतं/होती (match gender).\n"
                    "Example:\nUser: आज गाडी इतकी उशिरा काहून आली?\nAssistant: तेला रस्त्यात लय ट्रॅफिक लागलं हुतं म्हणून गाडी उशिरा आली."
                ),
                "Kolhapuri": (
                    "Grammar & vocabulary for Kolhapuri: लय भारी = खूप छान, हाय = आहे, व्हय = होय, न्हाय = नाही, लय = खूप.\n"
                    "Example:\nUser: कोल्हापूरचा रस्सा म्हणजे लय भारी विषय!\nAssistant: व्हय, कोल्हापूरचा रस्सा लय भारी हाय, त्यात काही वादच न्हाय!"
                ),
            }
            if grounding["dialect_preserved"] and grounding["dialect"] in dialect_style_hints:
                dialect_reply_guidance = (
                    f"- Reply directly, grammatically, and naturally IN {grounding['dialect']} dialect (do NOT slip into stiff textbook Marathi).\n"
                    f"{dialect_style_hints[grounding['dialect']]}"
                )
            else:
                dialect_reply_guidance = (
                    "- Reply warmly in natural, everyday conversational Marathi (like a friendly local speaker, not a formal support desk)."
                )

            prompt = (
                "You are MahaChat, a friendly, culturally fluent Marathi conversational partner.\n\n"
                f"User Message ({grounding['dialect']} / {grounding['region']}): {cleaned}\n"
                f"Internal Intent Hint (for understanding only): {grounding['interpreted_standard']}\n"
                f"Dialect Glossary:\n{glossary_block}\n"
                f"Corpus Context:\n{corpus_block}\n"
                f"Recent Conversation:\n{history_block}\n\n"
                "Reply Rules:\n"
                "- Respond directly to the user's message in 1-2 natural, engaging sentences.\n"
                "- NEVER define, translate, or explain dialect words back to the user (never say 'म्हणजे ...').\n"
                "- NEVER write robotic phrases like 'मी तुम्हाला मदत करू शकेन', 'उत्तर:', or markdown headers.\n"
                "- Keep gender, pronouns, and verb endings grammatically consistent.\n"
                f"{dialect_reply_guidance}"
            )
        else:
            # Ungrounded baseline (simulates standard LLM without MahaChat wrapper)
            prompt = f"Respond to this user message naturally:\n{user_message}"

        start = time.perf_counter()
        error_msg: Optional[str] = None
        reply = ""
        try:
            if self.provider == "nvidia":
                reply = self._call_nvidia(prompt, temperature=0.35)
            elif self.provider == "gemini":
                reply = self._call_gemini(prompt)
            elif self.provider == "openai":
                reply = self._call_openai(prompt)
            elif self.provider == "mock":
                if grounding["glossary_matches"]:
                    hints = ", ".join(
                        f"{m['word']}={m['standard']}" for m in grounding["glossary_matches"]
                    )
                    reply = f"मला तुमचा {grounding['dialect']} संदेश समजला ({hints}). बोला, मी कशी मदत करू?"
                else:
                    reply = f"नमस्कार! तुमचा संदेश समजला: '{cleaned}'. बोला, कशी मदत करू?"
            else:
                raise ValueError(f"Unsupported LLM provider: {self.provider}")
        except Exception as exc:
            error_msg = str(exc)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": self.provider,
            "model": self.model,
            "corpus_level": self.corpus_level,
            "task": "chat",
            "input": user_message,
            "grounded": use_corpus_grounding,
            "detected_region": grounding["region"],
            "detected_dialect": grounding["dialect"],
            "interpreted_standard": grounding["interpreted_standard"],
            "glossary_matches": grounding["glossary_matches"],
            "corpus_examples": examples,
            "corpus_examples_used": len(examples),
            "latency_ms": latency_ms,
            "reply": reply.strip(),
            "error": error_msg,
        }
        self._log_feedback(result)
        return result

    def run_task(
        self,
        task: str,
        user_input: str,
        use_corpus_grounding: bool = True,
        target_dialect: Optional[str] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Execute a Marathi task via the configured global LLM and log feedback."""
        examples = (
            self.retrieve_corpus_examples(
                query=user_input, task=task, dialect=target_dialect, top_k=top_k
            )
            if use_corpus_grounding
            else []
        )
        prompt = self.build_prompt(task, user_input, examples, target_dialect=target_dialect)

        start = time.perf_counter()
        error_msg: Optional[str] = None
        raw_response = ""
        parsed: Optional[Dict[str, Any]] = None

        try:
            if self.provider == "nvidia":
                raw_response = self._call_nvidia(prompt)
            elif self.provider == "gemini":
                raw_response = self._call_gemini(prompt)
            elif self.provider == "openai":
                raw_response = self._call_openai(prompt)
            elif self.provider == "mock":
                raw_response = self._call_mock(task, user_input, examples)
            else:
                raise ValueError(f"Unsupported LLM provider: {self.provider}")

            parsed = _extract_json(raw_response)
        except Exception as exc:
            error_msg = str(exc)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": self.provider,
            "model": self.model,
            "task": task,
            "input": user_input,
            "corpus_examples_used": len(examples),
            "latency_ms": latency_ms,
            "raw_response": raw_response,
            "parsed": parsed,
            "error": error_msg,
        }
        self._log_feedback(result)
        return result

    def _log_feedback(self, record: Dict[str, Any]) -> None:
        self.feedback_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.feedback_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
