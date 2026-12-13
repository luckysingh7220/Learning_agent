"""Command-line runner.

    python cli.py --profile data/profiles/beginner_riya.json
    python cli.py --profile data/profiles/intermediate_arjun.json --docs path/to/notes --out pack.md
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from curriculum_agent import KnowledgeBase, LearnerProfile, build_graph, get_llm, get_settings, run
from curriculum_agent.export import to_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a personalised curriculum pack.")
    parser.add_argument("--profile", required=True, help="Learner profile JSON file")
    parser.add_argument("--docs", help="Folder of course material (defaults to data/sample_docs)")
    parser.add_argument("--out", default="outputs/learning_pack.md", help="Markdown output path")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    settings = get_settings()
    profile = LearnerProfile.model_validate(json.loads(Path(args.profile).read_text(encoding="utf-8")))
    kb = KnowledgeBase.from_directory(Path(args.docs) if args.docs else settings.docs_dir, settings)
    llm = get_llm(settings)
    print(f"Knowledge base: {kb.stats()}")
    print(f"LLM: {settings.llm_provider if llm else 'offline (deterministic fallbacks)'}\n")

    graph = build_graph(kb, llm, settings)

    def on_step(node, update):
        for t in update.get("trace", []):
            via = f" [{t['via']}]" if "via" in t else ""
            print(f"  [{t['ms']:>5} ms] {node:<22}{via} {t['summary']}")

    state = run(graph, profile, thread_id=f"{profile.name}-cli", on_step=on_step)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(state), encoding="utf-8")
    review = state["review"]
    print(f"\nReview score {review['score']} | approved={review['approved']} | wrote {out}")


if __name__ == "__main__":
    main()
