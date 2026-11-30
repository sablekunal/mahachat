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
    ) -> None:
        self.corpus_df = corpus_df if corpus_df is not None else pd.DataFrame()
        self.provider = (provider or LLM_PROVIDER or "gemini").lower()
        self.model = model or (
            GEMINI_MODEL if self.provider == "gemini" else OPENAI_MODEL
        )
        self.feedback_log_path = feedback_log_path or (
            OUTPUTS_DIR / "wrapper_feedback.jsonl"
        )

    def retrieve_corpus_examples(
        self,
        query: str,
        task: Optional[str] = None,
        dialect: Optional[str] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant Marathi examples from the curated corpus for few-shot/RAG grounding."""
        if self.corpus_df.empty or "text" not in self.corpus_df.columns:
            return []

        df = self.corpus_df
        if task and "task" in df.columns:
            task_df = df[df["task"] == task]
            if not task_df.empty:
                df = task_df

        if dialect and "dialect" in df.columns:
            dialect_df = df[df["dialect"].str.lower() == dialect.lower()]
            if not dialect_df.empty:
                df = dialect_df

        query_tokens = set(query.lower().split())

        def _score(row: pd.Series) -> float:
            text_tokens = set(str(row.get("text", "")).lower().split())
            overlap = len(query_tokens & text_tokens)
            quality = float(row.get("quality_score", 0.5) or 0.5)
            return overlap * 2.0 + quality

        scored = df.copy()
        scored["_rel_score"] = scored.apply(_score, axis=1)
        top_rows = scored.sort_values("_rel_score", ascending=False).head(top_k)

        return [
            {
                "text": str(r.get("text", "")),
                "dialect": str(r.get("dialect", "Standard Marathi")),
                "region": str(r.get("region", "Maharashtra")),
                "label": str(r.get("original_label", "")),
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
                "Classify the Marathi text as: non_hate, hate, offensive, or profane. "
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
        """Preprocess user input and extract regional/colloquial Marathi word hints."""
        region, dialect, dialect_preserved = detect_dialect_and_region(user_message)
        cleaned = normalize_unicode_and_whitespace(
            user_message, preserve_dialect=dialect_preserved
        )
        glossary_matches = []
        for word, info in MARATHI_WORD_GLOSSARY.items():
            if word in cleaned:
                glossary_matches.append({"word": word, **info})
        return {
            "cleaned_text": cleaned,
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

        examples = (
            self.retrieve_corpus_examples(
                query=cleaned,
                dialect=grounding["dialect"] if grounding["dialect_preserved"] else None,
                top_k=top_k,
            )
            if use_corpus_grounding
            else []
        )

        if use_corpus_grounding:
            glossary_lines = [
                f"- '{m['word']}' ({m['dialect']}): standard Marathi '{m['standard']}' ({m['meaning']})"
                for m in grounding["glossary_matches"]
            ]
            glossary_block = (
                "\n".join(glossary_lines)
                if glossary_lines
                else "(No special regional glossary terms matched)"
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

            prompt = (
                "You are MahaChat, a Marathi AI chatbot wrapper.\n"
                "Your job is to understand regional, colloquial, and standard Marathi words accurately "
                "(even dialectal words that standard ChatGPT often misunderstands) and reply naturally in Marathi.\n\n"
                f"Detected Region/Dialect: {grounding['region']} / {grounding['dialect']}\n"
                f"Marathi Word & Dialect Glossary Hints:\n{glossary_block}\n\n"
                f"Relevant Corpus Examples:\n{corpus_block}\n\n"
                f"Recent Conversation:\n{history_block}\n\n"
                f"User Message: {cleaned}\n\n"
                "Respond naturally, helpfully, and conversationally in Marathi (or match the user's language if they ask in English about a Marathi word)."
            )
        else:
            # Ungrounded baseline (simulates standard LLM without MahaChat wrapper)
            prompt = f"Respond to this user message naturally:\n{user_message}"

        start = time.perf_counter()
        error_msg: Optional[str] = None
        reply = ""
        try:
            if self.provider == "gemini":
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
            "task": "chat",
            "input": user_message,
            "grounded": use_corpus_grounding,
            "detected_region": grounding["region"],
            "detected_dialect": grounding["dialect"],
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
            if self.provider == "gemini":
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
