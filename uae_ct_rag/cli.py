"""Command-line interface: ``python -m uae_ct_rag <command>``."""

from __future__ import annotations

import argparse
import sys
import textwrap

from .config import Settings
from .pipeline import Answer, ComplianceAssistant


def _print_answer(a: Answer) -> None:
    print(f"\nAnswer ({a.model + ', grounded in retrieved text' if a.mode == 'llm' else 'offline extractive'}):\n")
    print(a.answer)
    if a.factors:
        print("\nFramework factors: " + ", ".join(a.factor_labels()))
    print("\nSources:")
    for p in a.passages:
        print(f"  {p.score:.3f}  {p.source}")
    print()


def _assistant(args) -> ComplianceAssistant:
    assistant = ComplianceAssistant.create(Settings(), verbose=True)
    if not assistant.online and not args.offline:
        print("Note: no API key is set, so running in offline mode (retrieval + cited extracts, no LLM). "
              "Set ANTHROPIC_API_KEY (Claude) or OPENAI_API_KEY (GPT) for generated answers.\n")
    return assistant


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m uae_ct_rag",
        description="UAE Corporate Tax compliance RAG: answers grounded in the legislation, with sources.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            examples:
              python -m uae_ct_rag ask "What is the penalty for late registration?"
              python -m uae_ct_rag chat
              python -m uae_ct_rag eval --offline
              python -m uae_ct_rag scenarios
        """),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_ask = sub.add_parser("ask", help="answer one question")
    p_ask.add_argument("question", nargs="+")
    sub.add_parser("chat", help="interactive question loop")
    p_eval = sub.add_parser("eval", help="run the 15-question factual evaluation suite")
    p_scn = sub.add_parser("scenarios", help="run the 12 realistic scenario questions")
    sub.add_parser("build-index", help="download the embedding model and build the cached index")
    for p in (p_ask, sub.choices["chat"], p_eval, p_scn):
        p.add_argument("--offline", action="store_true", help="never call the LLM, even if a key is set")

    args = parser.parse_args(argv)
    if args.command == "build-index":
        a = ComplianceAssistant.create(Settings(), verbose=True)
        print(f"Index ready: {len(a.retriever.chunks)} chunks from {len(a.retriever.sources)} documents.")
        return 0

    assistant = _assistant(args)

    if args.command == "ask":
        _print_answer(assistant.ask(" ".join(args.question), offline=args.offline))
    elif args.command == "chat":
        print("Ask a UAE corporate tax question (blank line or 'quit' to exit).")
        while True:
            try:
                question = input("\nQuestion: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question or question.lower() in {"quit", "exit", "q"}:
                break
            _print_answer(assistant.ask(question, offline=args.offline))
    elif args.command == "eval":
        from .evaluation import run_evaluation
        run_evaluation(assistant, offline=args.offline, out_dir=assistant.settings.results_dir)
    elif args.command == "scenarios":
        from .evaluation import run_scenarios
        run_scenarios(assistant, offline=args.offline, out_dir=assistant.settings.results_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
