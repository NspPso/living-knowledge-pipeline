from __future__ import annotations

import argparse
from pathlib import Path

from living_knowledge_pipeline.compiler import compile_sources, load_articles
from living_knowledge_pipeline.config import ensure_workspace, load_config, write_default_config
from living_knowledge_pipeline.exporters import export_everything
from living_knowledge_pipeline.indexing import (
    build_navigation_guide,
    load_concept_map,
    load_search_index,
    search_articles,
    write_indexes,
)
from living_knowledge_pipeline.ingest import ingest_sources, load_manifest
from living_knowledge_pipeline.llm import live_doctor_check, llm_status
from living_knowledge_pipeline.linter import lint_articles
from living_knowledge_pipeline.qa import compose_answer
from living_knowledge_pipeline.text_utils import pretty_label, slugify
from living_knowledge_pipeline.workspace_artifacts import append_log_entry, ensure_schema_file


def build_pipeline(config, source_overrides: list[str] | None = None) -> dict[str, object]:
    records = ingest_sources(config, source_overrides=source_overrides)
    articles = compile_sources(config, records)
    write_indexes(config, articles)
    issues = lint_articles(config, articles)
    export_everything(config)
    status = llm_status(config)
    return {"sources": len(records), "articles": len(articles), "issues": len(issues), "backend": status.backend}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Living knowledge pipeline")
    parser.add_argument("--config", default="knowledge_pipeline.toml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("bootstrap", help="Create the default config and workspace folders")

    ingest_parser = subparsers.add_parser("ingest", help="Ingest source files")
    ingest_parser.add_argument("--source", action="append", dest="sources")

    subparsers.add_parser("compile", help="Compile wiki notes from the manifest")
    subparsers.add_parser("index", help="Build search and concept indexes from compiled notes")
    subparsers.add_parser("lint", help="Run lint checks on compiled notes")
    subparsers.add_parser("export", help="Export digest, slides, and charts")
    subparsers.add_parser("build", help="Compile + index + lint + export from existing manifest")
    doctor_parser = subparsers.add_parser("doctor", help="Show LLM configuration and optional live connectivity")
    doctor_parser.add_argument("--live", action="store_true")

    run_parser = subparsers.add_parser("run", help="Ingest and rebuild the full pipeline")
    run_parser.add_argument("--source", action="append", dest="sources")

    search_parser = subparsers.add_parser("search", help="Search the compiled wiki")
    search_parser.add_argument("query", nargs="+")

    guide_parser = subparsers.add_parser("guide", help="Suggest the best wiki entrypoints for a question")
    guide_parser.add_argument("query", nargs="+")

    ask_parser = subparsers.add_parser("ask", help="Ask a question against the wiki")
    ask_parser.add_argument("question", nargs="+")
    ask_parser.add_argument("--no-file-back", action="store_true")

    return parser.parse_args()


def ensure_config(config_path: Path) -> None:
    if not config_path.exists():
        write_default_config(config_path)


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    if args.command == "bootstrap":
        ensure_config(config_path)
        config = load_config(config_path)
        ensure_workspace(config)
        ensure_schema_file(config)
        print(f"Config ready at {config_path}")
        print(f"Workspace ready at {config.workspace_root}")
        print(f"Schema ready at {config.schema_path}")
        return 0
    ensure_config(config_path)
    config = load_config(config_path)
    ensure_workspace(config)
    ensure_schema_file(config)
    if args.command == "ingest":
        records = ingest_sources(config, source_overrides=args.sources)
        append_log_entry(
            config,
            operation="ingest",
            title=f"{len(records)} source(s)",
            bullets=[
                f"Sources ingested: {len(records)}",
                "Compiled wiki pages were not refreshed by this command.",
            ],
            links=[
                ("Raw catalog", config.workspace_relative_display(config.raw_dir / "catalog.md")),
                ("Manifest", config.workspace_relative_display(config.raw_dir / "manifest.json")),
            ],
        )
        print(f"Ingested {len(records)} sources into {config.raw_dir}")
        return 0
    if args.command == "compile":
        records = load_manifest(config)
        articles = compile_sources(config, records)
        print(
            f"Compiled {len(articles)} wiki notes into {config.wiki_articles_dir} "
            f"using backend {llm_status(config).backend}"
        )
        return 0
    if args.command == "index":
        articles = load_articles(config)
        write_indexes(config, articles)
        print(f"Indexed {len(articles)} wiki notes into {config.indexes_dir}")
        return 0
    if args.command == "lint":
        issues = lint_articles(config)
        append_log_entry(
            config,
            operation="lint",
            title=f"{len(issues)} issue(s)",
            bullets=[
                f"Articles checked: {len(load_articles(config))}",
                f"Issues found: {len(issues)}",
            ],
            links=[("Lint report", config.workspace_relative_display(config.reports_dir / "lint_report.md"))],
        )
        print(f"Linted wiki with {len(issues)} issues. Report: {config.reports_dir / 'lint_report.md'}")
        return 0
    if args.command == "export":
        payload = export_everything(config)
        print(f"Exported digest/slides/charts for {payload['compiled_articles']} wiki notes")
        return 0
    if args.command == "build":
        records = load_manifest(config)
        articles = compile_sources(config, records)
        write_indexes(config, articles)
        issues = lint_articles(config, articles)
        exports = export_everything(config)
        backend = llm_status(config).backend
        append_log_entry(
            config,
            operation="refresh",
            title=f"{len(articles)} note(s)",
            bullets=[
                f"Sources referenced from manifest: {len(records)}",
                f"Lint issues: {len(issues)}",
                f"Backend: {backend}",
            ],
            links=[
                ("Workspace index", config.workspace_relative_display(config.index_path)),
                ("Lint report", config.workspace_relative_display(config.reports_dir / "lint_report.md")),
                ("Digest", config.workspace_relative_display(config.outputs_dir / "articles" / "knowledge_base_digest.md")),
            ],
        )
        print(
            f"Built pipeline from {len(records)} sources into {len(articles)} articles "
            f"with {len(issues)} lint issues using backend {backend}. Digest: {exports['digest']}"
        )
        return 0
    if args.command == "doctor":
        status = llm_status(config)
        print(f"Provider: {status.provider}")
        print(f"Backend: {status.backend}")
        print(f"API key env var: {status.api_key_env_var}")
        print(f"API key present: {status.api_key_present}")
        print(f"OpenAI SDK installed: {status.sdk_installed}")
        print(f"Compile model: {status.compile_model}")
        print(f"Q&A model: {status.qa_model}")
        if args.live:
            if not status.configured:
                print("Live check skipped because the LLM is not fully configured.")
                return 0
            result = live_doctor_check(config)
            print(f"Live check: {result}")
        return 0
    if args.command == "run":
        counts = build_pipeline(config, source_overrides=args.sources)
        append_log_entry(
            config,
            operation="ingest",
            title=f"{counts['sources']} source(s)",
            bullets=[
                f"Compiled notes: {counts['articles']}",
                f"Lint issues: {counts['issues']}",
                f"Backend: {counts['backend']}",
            ],
            links=[
                ("Workspace index", config.workspace_relative_display(config.index_path)),
                ("Lint report", config.workspace_relative_display(config.reports_dir / "lint_report.md")),
            ],
        )
        print(
            f"Pipeline rebuilt with {counts['sources']} sources and {counts['articles']} wiki notes "
            f"using backend {counts['backend']}."
        )
        return 0
    if args.command == "search":
        query = " ".join(args.query)
        articles = load_articles(config)
        search_index = load_search_index(config)
        hits = search_articles(query, articles=articles, search_index=search_index)
        if not hits:
            print("No results.")
            return 0
        for hit in hits:
            print(f"{hit.title} ({hit.score:.2f})")
            print(f"  articles/{hit.slug}.md")
            print(f"  {hit.excerpt}")
        return 0
    if args.command == "guide":
        query = " ".join(args.query)
        articles = load_articles(config)
        search_index = load_search_index(config)
        concept_map = load_concept_map(config)
        guide = build_navigation_guide(query, articles=articles, search_index=search_index, concept_map=concept_map)
        print(f"Wiki guide for: {query}")
        print("Start with:")
        print("  knowledge_base/index.md")
        print("  knowledge_base/wiki/topic-map.md")
        categories = list(guide["categories"])
        concepts = list(guide["concepts"])
        hits = list(guide["hits"])
        if categories:
            print("\nSuggested categories:")
            for category in categories:
                print(f"  - {pretty_label(category)}")
                print(f"    wiki/categories/{slugify(category)}.md")
        if concepts:
            print("\nSuggested concepts:")
            for concept in concepts:
                print(f"  - {pretty_label(concept)}")
                print(f"    wiki/concepts/{slugify(concept)}.md")
        if hits:
            print("\nTop notes:")
            article_lookup = {article.slug: article for article in articles}
            for hit in hits:
                article = article_lookup.get(hit.slug)
                category = pretty_label(article.category) if article else "Unknown"
                print(f"  - {hit.title} [{category}] ({hit.score:.2f})")
                print(f"    wiki/articles/{hit.slug}.md")
                print(f"    {hit.excerpt}")
        else:
            print("\nNo strong wiki hits found. Fall back to general knowledge after checking the index/topic map.")
        return 0
    if args.command == "ask":
        question = " ".join(args.question)
        answer = compose_answer(question, config, file_back=not args.no_file_back)
        note_links: list[tuple[str, str]] = []
        if answer.note_path:
            note_file = (config.base_dir / answer.note_path).resolve()
            note_links.append(("Filed answer", config.workspace_relative_display(note_file)))
        for hit in answer.hits[:3]:
            note_links.append((hit.title, f"wiki/articles/{hit.slug}.md"))
        append_log_entry(
            config,
            operation="query",
            title=(question[:77] + "...") if len(question) > 80 else question,
            bullets=[
                f"Relevant notes used: {len(answer.hits)}",
                f"Filed back to wiki: {'yes' if answer.note_path else 'no'}",
            ],
            links=note_links,
        )
        print(answer.answer)
        if answer.note_path:
            print(f"\nFiled back to: {answer.note_path}")
        return 0
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
