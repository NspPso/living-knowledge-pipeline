from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

from living_knowledge_pipeline.compiler import load_articles
from living_knowledge_pipeline.config import WorkspaceConfig
from living_knowledge_pipeline.models import SearchHit, WikiArticle
from living_knowledge_pipeline.text_utils import best_excerpt, content_tokens, pretty_label, slugify
from living_knowledge_pipeline.workspace_artifacts import write_workspace_index


def article_search_text(article: WikiArticle) -> str:
    return " ".join([article.title, article.summary, " ".join(article.evidence), " ".join(article.concepts)])


def build_search_payload(articles: list[WikiArticle]) -> dict[str, object]:
    document_frequencies: Counter[str] = Counter()
    documents: dict[str, dict[str, object]] = {}
    for article in articles:
        counts = Counter(content_tokens(article_search_text(article)))
        for token in counts:
            document_frequencies[token] += 1
        documents[article.slug] = {
            "title": article.title,
            "counts": dict(counts),
        }
    return {
        "document_count": len(articles),
        "document_frequencies": dict(document_frequencies),
        "documents": documents,
    }


def write_concept_pages(config: WorkspaceConfig, articles: list[WikiArticle]) -> dict[str, list[str]]:
    concept_map: dict[str, list[str]] = defaultdict(list)
    article_lookup = {article.slug: article for article in articles}
    for path in config.wiki_concepts_dir.glob("*.md"):
        path.unlink()
    for article in articles:
        for concept in article.concepts:
            concept_map[concept].append(article.slug)
    filtered = {concept: slugs for concept, slugs in concept_map.items() if len(slugs) >= 2}
    for concept, slugs in filtered.items():
        lines = [
            f"# {pretty_label(concept)}",
            "",
            f"- Linked notes: {len(slugs)}",
            "",
            "## Related Notes",
        ]
        for slug in sorted(slugs):
            article = article_lookup[slug]
            lines.append(f"- [[articles/{article.slug}|{article.title}]]")
        (config.wiki_concepts_dir / f"{slugify(concept)}.md").write_text("\n".join(lines), encoding="utf-8")
    return filtered


def write_indexes(config: WorkspaceConfig, articles: list[WikiArticle]) -> dict[str, object]:
    payload = build_search_payload(articles)
    concept_map = write_concept_pages(config, articles)
    backlinks = {article.slug: article.related_slugs for article in articles}
    (config.indexes_dir / "search_index.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (config.indexes_dir / "concepts.json").write_text(json.dumps(concept_map, indent=2), encoding="utf-8")
    (config.indexes_dir / "backlinks.json").write_text(json.dumps(backlinks, indent=2), encoding="utf-8")
    catalog_lines = [
        "# Knowledge Catalog",
        "",
        "| Note | Category | Type | Concepts |",
        "| --- | --- | --- | --- |",
    ]
    for article in articles:
        catalog_lines.append(
            f"| [[articles/{article.slug}|{article.title}]] | {article.category} | {article.source_type} | "
            f"{', '.join(pretty_label(term) for term in article.concepts[:5])} |"
        )
    (config.indexes_dir / "catalog.md").write_text("\n".join(catalog_lines), encoding="utf-8")
    write_workspace_index(config, articles)
    return payload


def load_search_index(config: WorkspaceConfig) -> dict[str, object]:
    return json.loads((config.indexes_dir / "search_index.json").read_text(encoding="utf-8"))


def search_articles(
    query: str,
    articles: list[WikiArticle] | None = None,
    search_index: dict[str, object] | None = None,
    top_k: int = 5,
) -> list[SearchHit]:
    if articles is None:
        raise ValueError("articles are required")
    if search_index is None:
        raise ValueError("search_index is required")
    query_tokens = Counter(content_tokens(query))
    document_count = int(search_index["document_count"])
    document_frequencies = {key: int(value) for key, value in dict(search_index["document_frequencies"]).items()}
    article_by_slug = {article.slug: article for article in articles}
    hits: list[SearchHit] = []
    for slug, payload in dict(search_index["documents"]).items():
        counts = Counter({key: int(value) for key, value in dict(payload["counts"]).items()})
        score = 0.0
        for token, query_count in query_tokens.items():
            tf = counts.get(token, 0)
            if tf == 0:
                continue
            idf = math.log((document_count + 1) / (1 + document_frequencies.get(token, 0))) + 1
            score += (1 + math.log(tf)) * idf * query_count
        article = article_by_slug.get(slug)
        if article and query.lower() in article.title.lower():
            score += 2.5
        if score <= 0:
            continue
        excerpt_source = " ".join([article.summary, *article.evidence]) if article else str(payload.get("title", ""))
        hits.append(
            SearchHit(
                slug=slug,
                title=str(payload["title"]),
                score=score,
                excerpt=best_excerpt(excerpt_source, query=query),
            )
        )
    return sorted(hits, key=lambda item: item.score, reverse=True)[:top_k]


def load_articles_and_index(config: WorkspaceConfig) -> tuple[list[WikiArticle], dict[str, object]]:
    articles = load_articles(config)
    index = load_search_index(config)
    return articles, index
