from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict

from living_knowledge_pipeline.compiler import load_articles
from living_knowledge_pipeline.config import WorkspaceConfig
from living_knowledge_pipeline.models import SearchHit, WikiArticle
from living_knowledge_pipeline.text_utils import best_excerpt, content_tokens, normalize_whitespace, pretty_label, slugify
from living_knowledge_pipeline.workspace_artifacts import write_workspace_index


CATEGORY_ALIAS_HINTS: dict[str, set[str]] = {
    "deep learning course": {
        "deep learning",
        "deep learning course",
        "neural networks course",
        "large language models course",
    },
    "market driven decisions": {
        "market driven decisions",
        "market driven decision making",
        "market driven decision",
    },
    "predictive modeling pdf": {
        "predictive modeling",
        "predictive modelling",
        "predictive modeling pdf",
    },
    "statistical modeling": {
        "statistical modeling",
        "statistical modelling",
        "statistics",
        "stats",
    },
    "r course": {
        "r course",
        "r programming",
        "programming in r",
        "introduction to programming in r",
    },
    "python course": {
        "python course",
        "python virtual course",
    },
    "time series analysis": {
        "time series",
        "time series analysis",
        "forecasting",
    },
    "tableau project": {
        "tableau",
        "tableau project",
        "tableau workbook",
    },
}
LOOKUP_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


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


def load_concept_map(config: WorkspaceConfig) -> dict[str, list[str]]:
    return json.loads((config.indexes_dir / "concepts.json").read_text(encoding="utf-8"))


def normalize_lookup_text(text: str) -> str:
    return normalize_whitespace(text.replace("_", " ").replace("-", " ")).lower()


def lookup_tokens(text: str) -> set[str]:
    return set(LOOKUP_TOKEN_PATTERN.findall(normalize_lookup_text(text)))


def category_aliases(category: str) -> set[str]:
    normalized = normalize_lookup_text(category)
    aliases = {normalized}
    for suffix in (" course", " pdf", " project", " study", " analysis"):
        if normalized.endswith(suffix):
            base = normalized[: -len(suffix)].strip()
            if base:
                aliases.add(base)
    aliases.update(CATEGORY_ALIAS_HINTS.get(normalized, set()))
    return {alias for alias in aliases if alias}


def category_alias_scores(query: str, categories: set[str]) -> Counter[str]:
    query_normalized = normalize_lookup_text(query)
    query_tokens = lookup_tokens(query)
    scores: Counter[str] = Counter()
    for category in categories:
        best_score = 0
        for alias in category_aliases(category):
            alias_tokens = lookup_tokens(alias)
            if not alias_tokens:
                continue
            phrase_match = alias in query_normalized
            token_subset_match = alias_tokens.issubset(query_tokens)
            if not (phrase_match or token_subset_match):
                continue
            score = 6 + (2 * len(alias_tokens))
            if alias == query_normalized:
                score += 10
            elif phrase_match:
                score += 4
            best_score = max(best_score, score)
        if best_score > 0:
            scores[category] = best_score
    return scores


def build_navigation_guide(
    query: str,
    articles: list[WikiArticle],
    search_index: dict[str, object],
    concept_map: dict[str, list[str]] | None = None,
    top_k: int = 5,
) -> dict[str, object]:
    article_lookup = {article.slug: article for article in articles}
    concept_map = concept_map or {}
    search_hits = search_articles(query, articles=articles, search_index=search_index, top_k=max(top_k * 3, 12))
    search_hit_lookup = {hit.slug: hit for hit in search_hits}
    article_scores: defaultdict[str, float] = defaultdict(float)
    category_scores: Counter[str] = Counter()
    concept_scores: Counter[str] = Counter()
    query_terms = set(content_tokens(query))
    matched_category_scores = category_alias_scores(query, {article.category for article in articles})

    for category, score in matched_category_scores.items():
        category_scores[category] += score
        for article in articles:
            if article.category != category:
                continue
            article_scores[article.slug] += float(score)
            for concept in article.concepts:
                if concept in concept_map:
                    concept_scores[concept] += max(score // 3, 1)

    for rank, hit in enumerate(search_hits):
        article_scores[hit.slug] += hit.score
        article = article_lookup.get(hit.slug)
        if article is None:
            continue
        weight = max(top_k - rank, 1)
        category_scores[article.category] += weight
        for concept in article.concepts:
            if concept in concept_map:
                concept_scores[concept] += weight

    for concept, slugs in concept_map.items():
        overlap = len(query_terms.intersection(content_tokens(concept)))
        if overlap <= 0:
            continue
        concept_scores[concept] += overlap * 3 + min(len(slugs), 3)
        for slug in slugs:
            article_scores[slug] += overlap * 2.0
            article = article_lookup.get(slug)
            if article is not None:
                category_scores[article.category] += overlap

    ranked_slugs = sorted(
        [slug for slug, score in article_scores.items() if score > 0],
        key=lambda slug: (-article_scores[slug], article_lookup[slug].title.lower()),
    )
    hits: list[SearchHit] = []
    for slug in ranked_slugs[:top_k]:
        article = article_lookup[slug]
        base_hit = search_hit_lookup.get(slug)
        excerpt_source = " ".join([article.summary, *article.evidence])
        hits.append(
            SearchHit(
                slug=slug,
                title=article.title,
                score=round(article_scores[slug], 2),
                excerpt=base_hit.excerpt if base_hit is not None else best_excerpt(excerpt_source, query=query),
            )
        )

    ranked_categories = category_scores.most_common()
    if ranked_categories:
        top_category_score = ranked_categories[0][1]
        category_cutoff = max(4, top_category_score * 0.5)
        categories = [name for name, score in ranked_categories if score >= category_cutoff][:3]
    else:
        categories = []

    return {
        "hits": hits,
        "categories": categories,
        "concepts": [name for name, _ in concept_scores.most_common(6)],
    }


def write_topic_map(config: WorkspaceConfig, articles: list[WikiArticle], concept_map: dict[str, list[str]]) -> None:
    article_lookup = {article.slug: article for article in articles}
    concept_categories: dict[str, set[str]] = defaultdict(set)
    category_concepts: dict[str, Counter[str]] = defaultdict(Counter)
    for article in articles:
        for concept in article.concepts:
            category_concepts[article.category][concept] += 1
    for concept, slugs in concept_map.items():
        for slug in slugs:
            article = article_lookup.get(slug)
            if article is not None:
                concept_categories[concept].add(article.category)

    cross_cutting = [
        (concept, slugs, sorted(concept_categories[concept]))
        for concept, slugs in concept_map.items()
        if len(concept_categories[concept]) >= 2
    ]
    cross_cutting.sort(key=lambda item: (-len(item[2]), -len(item[1]), item[0]))

    lines = [
        "# Topic Map",
        "",
        "This page surfaces the strongest threads that connect notes across categories and highlights the main subtopics inside each category.",
        "",
        f"- Cross-category threads: {len(cross_cutting)}",
        f"- Concept pages: {len(concept_map)}",
        "",
        "## Cross-Category Threads",
    ]
    if not cross_cutting:
        lines.append("No cross-category threads have been promoted yet.")
    else:
        lines.extend(
            [
                "",
                "| Topic | Notes | Categories | Representative Notes |",
                "| --- | ---: | --- | --- |",
            ]
        )
        for concept, slugs, categories in cross_cutting[:20]:
            note_links = ", ".join(
                f"[[articles/{slug}|{article_lookup[slug].title}]]"
                for slug in sorted(slugs)[:3]
                if slug in article_lookup
            )
            lines.append(
                f"| [[concepts/{slugify(concept)}|{pretty_label(concept)}]] | {len(slugs)} | "
                f"{', '.join(pretty_label(category) for category in categories)} | {note_links or 'n/a'} |"
            )

    lines.extend(["", "## Category Threads"])
    for category in sorted(category_concepts):
        repeated = [
            (concept, count)
            for concept, count in category_concepts[category].items()
            if count >= 2
        ]
        repeated.sort(key=lambda item: (-item[1], item[0]))
        lines.extend(
            [
                "",
                f"### [[categories/{slugify(category)}|{pretty_label(category)}]]",
            ]
        )
        if not repeated:
            lines.append("- No repeated subtopics promoted yet.")
            continue
        for concept, count in repeated[:6]:
            lines.append(
                f"- [[concepts/{slugify(concept)}|{pretty_label(concept)}]] ({count} notes)"
            )

    (config.wiki_dir / "topic-map.md").write_text("\n".join(lines), encoding="utf-8")


def write_indexes(config: WorkspaceConfig, articles: list[WikiArticle]) -> dict[str, object]:
    payload = build_search_payload(articles)
    concept_map = write_concept_pages(config, articles)
    write_topic_map(config, articles, concept_map)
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
