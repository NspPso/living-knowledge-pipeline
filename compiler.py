from __future__ import annotations

import json
from collections import defaultdict
from collections import Counter
from datetime import datetime

from living_knowledge_pipeline.config import WorkspaceConfig, ensure_workspace
from living_knowledge_pipeline.llm import call_openai, llm_ready, parse_json_object, trim_for_context
from living_knowledge_pipeline.models import SourceRecord, WikiArticle
from living_knowledge_pipeline.text_utils import (
    extractive_summary,
    jaccard_similarity,
    normalize_whitespace,
    pretty_label,
    slugify,
    top_terms,
)


def clear_markdown_files(directory) -> None:
    for path in directory.glob("*.md"):
        path.unlink()


def source_text(config: WorkspaceConfig, record: SourceRecord) -> str:
    return (config.base_dir / record.raw_text_path).read_text(encoding="utf-8", errors="ignore")


def local_article_parts(config: WorkspaceConfig, record: SourceRecord, text: str) -> tuple[str, list[str], list[str]]:
    summary_sentences = extractive_summary(text, sentence_count=config.summary_sentences)
    evidence_sentences = extractive_summary(text, sentence_count=config.evidence_sentences)
    title_terms = set(top_terms(record.title, limit=4))
    concepts = top_terms(f"{record.title}\n{text}", limit=config.max_concepts, banned=title_terms)
    summary = " ".join(summary_sentences) if summary_sentences else "No summary available."
    evidence = evidence_sentences[: config.evidence_sentences] or ["No evidence extracted."]
    return summary, evidence, concepts


def llm_article_parts(config: WorkspaceConfig, record: SourceRecord, text: str) -> tuple[str, list[str], list[str]] | None:
    if not (config.llm_compile_enabled and llm_ready(config)):
        return None
    prompt = "\n".join(
        [
            f"Title: {record.title}",
            f"Source type: {record.source_type}",
            f"Category: {record.category}",
            f"Source path: {record.relative_path}",
            "",
            "Return valid JSON only with this exact shape:",
            '{"summary":"...", "evidence":["..."], "concepts":["..."]}',
            "",
            "Rules:",
            "- Ground every field strictly in the provided source text.",
            "- Summary should be 2 to 4 sentences and useful in a research wiki.",
            f"- Evidence should contain {min(config.evidence_sentences, 5)} concise factual bullets.",
            f"- Concepts should contain 3 to {config.max_concepts} short lowercase phrases.",
            "- Do not mention that you are an AI model.",
            "- Do not wrap the JSON in markdown fences.",
            "",
            "Source text:",
            trim_for_context(text, config.llm_max_source_chars),
        ]
    )
    instructions = (
        "You compile raw research files into a high-signal markdown wiki. "
        "Be faithful to the source, concise, and structured."
    )
    try:
        raw = call_openai(
            config=config,
            model=config.llm_compile_model,
            instructions=instructions,
            prompt=prompt,
            reasoning_effort=config.llm_compile_reasoning_effort,
            verbosity=config.llm_compile_verbosity,
        )
        payload = parse_json_object(raw)
        summary = str(payload.get("summary", "")).strip()
        evidence = [str(item).strip() for item in payload.get("evidence", []) if str(item).strip()]
        concepts = [str(item).strip().lower() for item in payload.get("concepts", []) if str(item).strip()]
        if not summary:
            return None
        if not evidence:
            return None
        if not concepts:
            return None
        return summary, evidence[: config.evidence_sentences], concepts[: config.max_concepts]
    except Exception:
        return None


def normalize_concepts(concepts: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for concept in concepts:
        canonical = normalize_whitespace(slugify(concept).replace("-", " "))
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        normalized.append(canonical)
    return normalized


def attach_related_articles(articles: list[WikiArticle], max_related_links: int) -> None:
    concept_lookup = {article.slug: article.concepts for article in articles}
    pair_scores: dict[tuple[str, str], float] = {}
    for article in articles:
        scored: list[tuple[float, WikiArticle]] = []
        for other in articles:
            if other.slug == article.slug:
                continue
            score = jaccard_similarity(concept_lookup[article.slug], concept_lookup[other.slug])
            if article.category == other.category:
                score += 0.15
            if article.source_type == other.source_type:
                score += 0.05
            pair_scores[(article.slug, other.slug)] = score
            if score > 0:
                scored.append((score, other))
        top = sorted(scored, key=lambda item: item[0], reverse=True)[:max_related_links]
        article.related_slugs[:] = [candidate.slug for _, candidate in top]
        article.related_titles[:] = [candidate.title for _, candidate in top]
    if max_related_links <= 0:
        return
    inbound_counts = {article.slug: 0 for article in articles}
    for article in articles:
        for slug in article.related_slugs:
            if slug in inbound_counts:
                inbound_counts[slug] += 1
    for orphan in articles:
        if inbound_counts[orphan.slug] > 0:
            continue
        candidates = [
            article
            for article in articles
            if article.slug != orphan.slug and pair_scores.get((article.slug, orphan.slug), 0.0) > 0
        ]
        if not candidates:
            continue
        candidates.sort(
            key=lambda article: (
                pair_scores[(article.slug, orphan.slug)],
                len(article.related_slugs) < max_related_links,
                inbound_counts.get(article.slug, 0),
            ),
            reverse=True,
        )
        donor = candidates[0]
        if orphan.slug in donor.related_slugs:
            inbound_counts[orphan.slug] += 1
            continue
        donor.related_slugs.append(orphan.slug)
        donor.related_titles.append(orphan.title)
        inbound_counts[orphan.slug] += 1


def render_article(article: WikiArticle, linkable_concepts: set[str]) -> str:
    concept_links = []
    for term in article.concepts:
        if term in linkable_concepts:
            concept_links.append(f"- [[concepts/{slugify(term)}|{pretty_label(term)}]]")
        else:
            concept_links.append(f"- {pretty_label(term)}")
    related_links = [
        f"- [[articles/{slug}|{title}]]"
        for slug, title in zip(article.related_slugs, article.related_titles, strict=False)
    ]
    evidence_bullets = [f"- {item}" for item in article.evidence]
    return "\n".join(
        [
            "---",
            f'title: "{article.title.replace(chr(34), chr(39))}"',
            f"source_id: {article.source_id}",
            f"source_type: {article.source_type}",
            f"category: {article.category}",
            f"word_count: {article.word_count}",
            f"compiled_at: {article.compiled_at}",
            f"source_path: {article.source_path}",
            "---",
            "",
            f"# {article.title}",
            "",
            "## Summary",
            article.summary,
            "",
            "## Key Evidence",
            *(evidence_bullets or ["- No evidence extracted from this source yet."]),
            "",
            "## Concepts",
            *(concept_links or ["- No concepts extracted yet."]),
            "",
            "## Related Notes",
            *(related_links or ["- No related notes identified yet."]),
            "",
            "## Source Trace",
            f"- Original file: `{article.source_path}`",
            f"- Raw extract: `{article.raw_text_path}`",
        ]
    )


def category_topic_groups(
    items: list[WikiArticle],
    global_concept_counts: Counter[str],
) -> tuple[list[tuple[str, int]], dict[str, list[WikiArticle]], list[WikiArticle]]:
    sorted_items = sorted(items, key=lambda article: article.title.lower())
    if len(sorted_items) < 3:
        return [], {}, sorted_items
    concept_counts = Counter(concept for article in sorted_items for concept in set(article.concepts))
    shared_concepts = [
        (concept, count)
        for concept, count in concept_counts.items()
        if count >= 2 and count < len(sorted_items)
    ]
    shared_concepts.sort(
        key=lambda item: (-item[1], -global_concept_counts.get(item[0], 0), item[0])
    )
    if not shared_concepts:
        return [], {}, sorted_items
    candidate_concepts = {concept for concept, _ in shared_concepts}
    grouped: dict[str, list[WikiArticle]] = defaultdict(list)
    ungrouped: list[WikiArticle] = []
    for article in sorted_items:
        choices = [concept for concept in article.concepts if concept in candidate_concepts]
        if not choices:
            ungrouped.append(article)
            continue
        primary = sorted(
            choices,
            key=lambda concept: (
                -concept_counts[concept],
                -global_concept_counts.get(concept, 0),
                concept,
            ),
        )[0]
        grouped[primary].append(article)
    stable_groups: dict[str, list[WikiArticle]] = {}
    for concept, _ in shared_concepts:
        members = grouped.get(concept, [])
        if len(members) >= 2:
            stable_groups[concept] = members
        else:
            ungrouped.extend(members)
    return shared_concepts, stable_groups, sorted(ungrouped, key=lambda article: article.title.lower())


def render_category_pages(config: WorkspaceConfig, articles: list[WikiArticle]) -> None:
    grouped: dict[str, list[WikiArticle]] = defaultdict(list)
    global_concept_counts = Counter(concept for article in articles for concept in article.concepts)
    for article in articles:
        grouped[article.category].append(article)
    for category, items in grouped.items():
        shared_concepts, topic_groups, ungrouped = category_topic_groups(items, global_concept_counts)
        lines = [
            f"# {pretty_label(category)}",
            "",
            f"- Notes: {len(items)}",
            "",
        ]
        if shared_concepts:
            lines.extend(["## Shared Concepts", ""])
            for concept, count in shared_concepts[:8]:
                lines.append(
                    f"- [[concepts/{slugify(concept)}|{pretty_label(concept)}]] ({count} notes)"
                )
            lines.append("")
        if topic_groups:
            lines.append("## Topic Groups")
            for concept, members in topic_groups.items():
                lines.extend(
                    [
                        "",
                        f"### {pretty_label(concept)}",
                        f"- Notes: {len(members)}",
                    ]
                )
                for item in members:
                    lines.append(f"- [[articles/{item.slug}|{item.title}]]")
            lines.append("")
        lines.append("## Other Notes" if topic_groups else "## Notes")
        lines.append("")
        for item in ungrouped:
            lines.append(f"- [[articles/{item.slug}|{item.title}]]")
        (config.wiki_categories_dir / f"{slugify(category)}.md").write_text("\n".join(lines), encoding="utf-8")


def render_home_page(config: WorkspaceConfig, articles: list[WikiArticle]) -> None:
    categories = sorted({article.category for article in articles})
    source_types: dict[str, int] = defaultdict(int)
    for article in articles:
        source_types[article.source_type] += 1
    lines = [
        f"# {config.project_name}",
        "",
        "## Snapshot",
        f"- Compiled notes: {len(articles)}",
        f"- Categories: {len(categories)}",
        "",
        "## Core Files",
        "- [Workspace index](../index.md)",
        "- [Schema guide](../AGENTS.md)",
        "- [Activity log](../log.md)",
        "- [Topic map](topic-map.md)",
        "",
        "## Source Types",
    ]
    for source_type, count in sorted(source_types.items()):
        lines.append(f"- {pretty_label(source_type)}: {count}")
    lines.extend(["", "## Categories"])
    for category in categories:
        lines.append(f"- [[categories/{slugify(category)}|{pretty_label(category)}]]")
    lines.extend(
        [
            "",
            "## Suggested Queries",
            "- What are the main projects in this workspace?",
            "- Which evaluation choices matter most?",
            "- What artifacts should I review next?",
        ]
    )
    (config.wiki_dir / "Home.md").write_text("\n".join(lines), encoding="utf-8")


def compile_sources(config: WorkspaceConfig, records: list[SourceRecord]) -> list[WikiArticle]:
    ensure_workspace(config)
    timestamp = datetime.now().isoformat(timespec="seconds")
    clear_markdown_files(config.wiki_articles_dir)
    clear_markdown_files(config.wiki_categories_dir)
    articles: list[WikiArticle] = []
    used_slugs: set[str] = set()
    for record in records:
        text = source_text(config, record)
        llm_parts = llm_article_parts(config, record, text)
        if llm_parts is None:
            summary, evidence, concepts = local_article_parts(config, record, text)
        else:
            summary, evidence, concepts = llm_parts
        concepts = normalize_concepts(concepts)
        slug = record.source_id
        if slug in used_slugs:
            slug = f"{slug}-{len(used_slugs)}"
        used_slugs.add(slug)
        articles.append(
            WikiArticle(
                title=record.title,
                slug=slug,
                source_id=record.source_id,
                source_type=record.source_type,
                category=record.category,
                source_path=record.relative_path,
                raw_text_path=record.raw_text_path,
                summary=summary,
                evidence=evidence,
                concepts=concepts,
                related_titles=[],
                related_slugs=[],
                word_count=record.word_count,
                compiled_at=timestamp,
            )
        )
    attach_related_articles(articles, config.max_related_links)
    concept_counts = Counter(concept for article in articles for concept in article.concepts)
    linkable_concepts = {concept for concept, count in concept_counts.items() if count >= 2}
    for article in articles:
        (config.wiki_articles_dir / f"{article.slug}.md").write_text(
            render_article(article, linkable_concepts),
            encoding="utf-8",
        )
    render_category_pages(config, articles)
    render_home_page(config, articles)
    (config.indexes_dir / "articles.json").write_text(
        json.dumps([article.to_dict() for article in articles], indent=2),
        encoding="utf-8",
    )
    return articles


def load_articles(config: WorkspaceConfig) -> list[WikiArticle]:
    payload = json.loads((config.indexes_dir / "articles.json").read_text(encoding="utf-8"))
    return [WikiArticle.from_dict(item) for item in payload]
