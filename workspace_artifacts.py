from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime

from living_knowledge_pipeline.config import WorkspaceConfig
from living_knowledge_pipeline.models import WikiArticle
from living_knowledge_pipeline.text_utils import extract_title, normalize_whitespace, pretty_label, slugify


DEFAULT_SCHEMA_TEMPLATE = """# AGENTS.md

## Mission
Maintain this folder as a living research wiki. Raw sources are the source of truth, the wiki is the evolving synthesis, and this file is the schema that defines how the wiki should be maintained.

## Architecture
- `raw/` holds extracted source text, the manifest, and the raw catalog. Treat these files as read-only inputs after ingest.
- `wiki/articles/` holds one source note per ingested document.
- `wiki/categories/` holds landing pages that group related source notes.
- `wiki/concepts/` holds concept pages for ideas that recur across multiple notes.
- `wiki/topic-map.md` highlights cross-category themes and the strongest subtopics inside each category.
- `wiki/answers/` holds filed-back answers that are worth keeping as durable research artifacts.
- `index.md` is the human and LLM navigation map for the current wiki. Read it first when orienting.
- `log.md` is an append-only timeline of ingest, query, lint, and refresh operations.
- `reports/` holds maintenance output such as lint findings.
- `outputs/` holds optional exports such as digests, slide decks, and charts.

## Operating Rules
- Keep raw sources immutable. Read from them, but do not rewrite them during synthesis.
- Prefer updating existing notes over creating near-duplicates.
- Preserve source traceability in every article page.
- When answering a question, cite the notes used and file the answer back if it adds durable value.
- Refresh `index.md` whenever new notes or filed answers are added.
- Append a short entry to `log.md` for ingest, query, lint, and major refresh operations.
- Use links generously so the wiki compounds instead of fragmenting.

## Standard Workflows
### Ingest
1. Read the new source.
2. Create or update the source note in `wiki/articles/`.
3. Refresh related category and concept pages.
4. Refresh `index.md`.
5. Append an `ingest` entry to `log.md`.

### Query
1. Start from `index.md` and `wiki/topic-map.md`, or run `python -m living_knowledge_pipeline.cli guide "<question>"`.
2. Read the most relevant pages in `wiki/`.
3. Answer with explicit note citations and add outside knowledge only as a clearly marked extension.
4. File the answer to `wiki/answers/` when it will be useful again.
5. Append a `query` entry to `log.md`.

### Lint
1. Look for broken links, thin evidence, orphan notes, stale synthesis, and missing cross-references.
2. Record findings in `reports/`.
3. Append a `lint` entry to `log.md`.

## Page Conventions
- Keep pages in Markdown.
- Prefer concise summaries plus evidence bullets.
- Link to categories, concepts, and related notes when they improve navigation.
- Keep durable artifacts in the wiki instead of leaving them stranded in chat history.
"""


def ensure_schema_file(config: WorkspaceConfig) -> None:
    if config.schema_path.exists():
        return
    config.schema_path.write_text(DEFAULT_SCHEMA_TEMPLATE, encoding="utf-8")


def one_line(text: str, limit: int = 140) -> str:
    cleaned = normalize_whitespace(text).replace("|", "\\|")
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def markdown_link(label: str, target: str) -> str:
    return f"[{label}]({target})"


def answer_pages(config: WorkspaceConfig) -> list[tuple[str, str]]:
    pages: list[tuple[str, str]] = []
    for path in sorted(config.wiki_answers_dir.glob("*.md"), reverse=True):
        title = extract_title(path.read_text(encoding="utf-8"), path.stem)
        pages.append((title, config.workspace_relative_display(path)))
    return pages


def write_workspace_index(config: WorkspaceConfig, articles: list[WikiArticle]) -> None:
    ensure_schema_file(config)
    grouped: dict[str, list[WikiArticle]] = defaultdict(list)
    source_counts = Counter(article.source_type for article in articles)
    concept_counts = Counter(concept for article in articles for concept in article.concepts)
    concept_categories: dict[str, set[str]] = defaultdict(set)
    categories = sorted({article.category for article in articles})
    repeated_concepts = [(concept, count) for concept, count in concept_counts.items() if count >= 2]
    last_compiled = max((article.compiled_at for article in articles), default="n/a")

    for article in articles:
        grouped[article.category].append(article)
        for concept in article.concepts:
            concept_categories[concept].add(article.category)
    cross_cutting_topics = [
        (concept, count, sorted(concept_categories[concept]))
        for concept, count in repeated_concepts
        if len(concept_categories[concept]) >= 2
    ]
    cross_cutting_topics.sort(key=lambda item: (-len(item[2]), -item[1], item[0]))

    lines = [
        f"# {config.project_name} Index",
        "",
        "This is the human and LLM-facing map of the current wiki. Start here, then open the linked pages that look relevant.",
        "",
        "## Snapshot",
        f"- Notes: {len(articles)}",
        f"- Categories: {len(categories)}",
        f"- Concept pages: {len(repeated_concepts)}",
        f"- Filed answers: {len(answer_pages(config))}",
        f"- Last compile timestamp: {last_compiled}",
        "",
        "## Core Files",
        "| File | Purpose |",
        "| --- | --- |",
        f"| {markdown_link('AGENTS.md', 'AGENTS.md')} | Schema and workflow rules for maintaining the wiki. |",
        f"| {markdown_link('log.md', 'log.md')} | Append-only history of ingest, query, lint, and refresh operations. |",
        f"| {markdown_link('wiki/topic-map.md', 'wiki/topic-map.md')} | Cross-category themes and the main subtopics inside each category. |",
        f"| {markdown_link('wiki/Home.md', 'wiki/Home.md')} | Landing page with snapshot stats and suggested queries. |",
        "",
        "## Source Mix",
    ]
    for source_type, count in source_counts.most_common():
        lines.append(f"- {pretty_label(source_type)}: {count}")

    lines.extend(["", "## Categories", "| Category | Notes | Landing Page |", "| --- | ---: | --- |"])
    for category in categories:
        rel_path = f"wiki/categories/{slugify(category)}.md"
        lines.append(
            f"| {pretty_label(category)} | {len(grouped[category])} | {markdown_link(rel_path, rel_path)} |"
        )

    lines.extend(["", "## Source Notes", "| Page | Category | Type | Summary |", "| --- | --- | --- | --- |"])
    for category in categories:
        for article in sorted(grouped[category], key=lambda item: item.title.lower()):
            rel_path = f"wiki/articles/{article.slug}.md"
            lines.append(
                f"| {markdown_link(article.title, rel_path)} | {pretty_label(article.category)} | "
                f"{pretty_label(article.source_type)} | {one_line(article.summary)} |"
            )

    lines.extend(["", "## Cross-Cutting Topics"])
    if not cross_cutting_topics:
        lines.append("No cross-category topics have been promoted yet.")
    else:
        lines.extend(["| Topic | Notes | Categories |", "| --- | ---: | --- |"])
        for concept, count, categories_for_concept in cross_cutting_topics[:12]:
            rel_path = f"wiki/concepts/{slugify(concept)}.md"
            lines.append(
                f"| {markdown_link(pretty_label(concept), rel_path)} | {count} | "
                f"{', '.join(pretty_label(category) for category in categories_for_concept)} |"
            )

    lines.extend(["", "## Concept Pages"])
    if not repeated_concepts:
        lines.append("No concept pages have been promoted yet.")
    else:
        lines.extend(["| Page | Linked Notes |", "| --- | ---: |"])
        for concept, count in sorted(repeated_concepts, key=lambda item: (-item[1], item[0])):
            rel_path = f"wiki/concepts/{slugify(concept)}.md"
            lines.append(f"| {markdown_link(pretty_label(concept), rel_path)} | {count} |")

    lines.extend(["", "## Filed Answers"])
    filed_answers = answer_pages(config)
    if not filed_answers:
        lines.append("No filed answers yet.")
    else:
        lines.extend(["| Page |", "| --- |"])
        for title, rel_path in filed_answers[:20]:
            lines.append(f"| {markdown_link(title, rel_path)} |")

    config.index_path.write_text("\n".join(lines), encoding="utf-8")


def ensure_log_file(config: WorkspaceConfig) -> None:
    if config.log_path.exists():
        return
    config.log_path.write_text(
        "\n".join(
            [
                "# Activity Log",
                "",
                "Append-only history of ingest, query, lint, and refresh operations.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def append_log_entry(
    config: WorkspaceConfig,
    operation: str,
    title: str,
    bullets: list[str] | None = None,
    links: list[tuple[str, str]] | None = None,
) -> None:
    ensure_log_file(config)
    timestamp = datetime.now()
    lines = [
        f"## [{timestamp.date().isoformat()}] {operation} | {title}",
        f"- Timestamp: {timestamp.isoformat(timespec='seconds')}",
    ]
    for bullet in bullets or []:
        lines.append(f"- {bullet}")
    if links:
        for label, rel_path in links:
            lines.append(f"- Link: {markdown_link(label, rel_path)}")
    lines.append("")
    with config.log_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
