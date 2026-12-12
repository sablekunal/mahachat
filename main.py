"""CLI entry point for MahaChat: Marathi Corpus Preprocessing, Validation & LLM Wrapper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Ensure src/ is importable when running `python main.py` directly
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mahachat.benchmark_tasks import evaluate_classification_task
from mahachat.dataset_adapter import build_modified_corpus, load_corpus_by_level, load_processed_corpus
from mahachat.llm_wrapper import MarathiLLMWrapper, SUPPORTED_TASKS
from mahachat.validation import generate_validation_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MahaChat: L3Cube MarathiNLP Modifier, Validator & Global LLM Wrapper"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. preprocess
    p_prep = sub.add_parser("preprocess", help="Load & modify L3Cube MarathiNLP datasets")
    p_prep.add_argument(
        "--datasets",
        nargs="+",
        default=["mahasent", "mahanews", "sdml"],
        help="Dataset keys (mahasent, mahanews, mahahate, mahaemotions, mahasum, sdml)",
    )
    p_prep.add_argument("--split", default="test", help="Dataset split (train/test/validation)")
    p_prep.add_argument("--limit", type=int, default=50, help="Max rows per dataset")
    p_prep.add_argument("--custom-file", type=Path, default=None, help="Optional CSV/JSONL path")
    p_prep.add_argument("--output-stem", default="marathi_modified_corpus")

    # 2. validate
    p_val = sub.add_parser("validate", help="Run Stage 5/6 validation & benchmarking")
    p_val.add_argument("--corpus", type=Path, default=None, help="Path to CSV/JSONL corpus")

    # 3. ask
    p_ask = sub.add_parser("ask", help="Run a Marathi task via the Global LLM Wrapper")
    p_ask.add_argument("--task", choices=SUPPORTED_TASKS, required=True)
    p_ask.add_argument("--input", required=True, help="Marathi or English input text")
    p_ask.add_argument("--provider", default=None, help="gemini | openai | mock")
    p_ask.add_argument("--dialect", default=None, help="Optional target dialect")
    p_ask.add_argument("--level", choices=["A", "B", "C", "D"], default="D", help="Corpus level (A=Raw, B=Filtered, C=L3Cube+Hate, D=Full)")
    p_ask.add_argument("--no-grounding", action="store_true", help="Disable corpus grounding")

    # 4. evaluate
    p_eval = sub.add_parser("evaluate", help="Benchmark the LLM wrapper on labeled MarathiNLP tasks")
    p_eval.add_argument("--task", default="sentiment", choices=["sentiment", "topic", "hate"])
    p_eval.add_argument("--sample-size", type=int, default=10)
    p_eval.add_argument("--provider", default=None, help="gemini | openai | mock")
    p_eval.add_argument("--level", choices=["A", "B", "C", "D"], default="D", help="Corpus level (A=Raw, B=Filtered, C=L3Cube+Hate, D=Full)")
    p_eval.add_argument("--no-grounding", action="store_true")

    # 5. train-dialect
    p_train = sub.add_parser("train-dialect", help="Train the TF-IDF + LogisticRegression fallback dialect classifier")
    p_train.add_argument("--max-per-dialect", type=int, default=2500)

    args = parser.parse_args()

    if args.command == "preprocess":
        res = build_modified_corpus(
            dataset_keys=args.datasets,
            split=args.split,
            limit_per_dataset=args.limit,
            custom_file=args.custom_file,
            output_stem=args.output_stem,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))

    elif args.command == "validate":
        df = load_processed_corpus(args.corpus)
        report = generate_validation_report(df)
        print(json.dumps(report, indent=2, ensure_ascii=False))

    elif args.command == "train-dialect":
        from mahachat.dialect_ml import train_dialect_classifier

        model_path = train_dialect_classifier(max_per_dialect=args.max_per_dialect)
        print(json.dumps({"status": "trained", "model_path": str(model_path)}, indent=2))

    elif args.command == "ask":
        try:
            df = load_corpus_by_level(args.level)
        except FileNotFoundError:
            df = None
        wrapper = MarathiLLMWrapper(corpus_df=df, provider=args.provider, corpus_level=args.level)
        res = wrapper.run_task(
            task=args.task,
            user_input=args.input,
            use_corpus_grounding=not args.no_grounding,
            target_dialect=args.dialect,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))

    elif args.command == "evaluate":
        df = load_corpus_by_level(args.level)
        wrapper = MarathiLLMWrapper(corpus_df=df, provider=args.provider, corpus_level=args.level)
        report = evaluate_classification_task(
            wrapper=wrapper,
            corpus_df=df,
            task=args.task,
            sample_size=args.sample_size,
            use_corpus_grounding=not args.no_grounding,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))

    elif args.command == "train-dialect":
        from mahachat.dialect_ml import train_dialect_classifier

        model_path = train_dialect_classifier(max_per_dialect=args.max_per_dialect)
        print(json.dumps({"status": "trained", "model_path": str(model_path)}, indent=2))


if __name__ == "__main__":
    main()
