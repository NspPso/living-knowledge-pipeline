from __future__ import annotations

import json
from collections import Counter

from living_knowledge_pipeline.compiler import load_articles
from living_knowledge_pipeline.config import WorkspaceConfig
from living_knowledge_pipeline.ingest import load_manifest
from living_knowledge_pipeline.models import WikiArticle
from living_knowledge_pipeline.text_utils import pretty_label


def export_digest(config: WorkspaceConfig, articles: list[WikiArticle]) -> str:
    source_counts = Counter(article.source_type for article in articles)
    category_counts = Counter(article.category for article in articles)
    concept_counts = Counter(concept for article in articles for concept in article.concepts)
    lines = [
        f"# {config.project_name} Digest",
        "",
        "## Coverage",
        f"- Notes: {len(articles)}",
        f"- Categories: {len(category_counts)}",
        "",
        "## Source Mix",
    ]
    for name, count in source_counts.most_common():
        lines.append(f"- {pretty_label(name)}: {count}")
    lines.extend(["", "## Top Categories"])
    for name, count in category_counts.most_common(8):
        lines.append(f"- {pretty_label(name)}: {count}")
    lines.extend(["", "## Top Concepts"])
    for name, count in concept_counts.most_common(10):
        lines.append(f"- {pretty_label(name)}: {count} notes")
    lines.extend(["", "## Most Connected Notes"])
    for article in sorted(articles, key=lambda item: len(item.related_slugs), reverse=True)[:8]:
        lines.append(f"- [[articles/{article.slug}|{article.title}]]: {len(article.related_slugs)} related notes")
    target = config.outputs_dir / "articles" / "knowledge_base_digest.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    return config.relative_display(target)


def export_marp_slides(config: WorkspaceConfig, articles: list[WikiArticle]) -> str:
    source_counts = Counter(article.source_type for article in articles)
    category_counts = Counter(article.category for article in articles)
    lines = [
        "---",
        "marp: true",
        "paginate: true",
        "theme: default",
        "---",
        "",
        f"# {config.project_name}",
        "",
        "Raw research -> wiki -> Q&A -> outputs",
        "",
        "---",
        "",
        "## Current Footprint",
        "",
        f"- {len(articles)} wiki notes",
        f"- {len(category_counts)} categories",
    ]
    for name, count in source_counts.most_common():
        lines.append(f"- {pretty_label(name)}: {count}")
    lines.extend(["", "---", "", "## Strongest Areas", ""])
    for article in sorted(articles, key=lambda item: item.word_count, reverse=True)[:5]:
        lines.append(f"- {article.title}: {article.summary[:160]}...")
    lines.extend(
        [
            "",
            "---",
            "",
            "## Recommended Workflow",
            "",
            "- Add files to configured source paths",
            "- Run `python -m living_knowledge_pipeline.cli run`",
            "- Ask questions with `python -m living_knowledge_pipeline.cli ask \"...\"`",
            "- Review `knowledge_base/reports/lint_report.md` regularly",
        ]
    )
    target = config.outputs_dir / "slides" / "knowledge_base_overview.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    return config.relative_display(target)


def export_charts(config: WorkspaceConfig, articles: list[WikiArticle]) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        fallback = config.outputs_dir / "charts" / "README.md"
        fallback.write_text("Matplotlib is not installed, so no charts were generated.\n", encoding="utf-8")
        return [config.relative_display(fallback)]
    source_counts = Counter(article.source_type for article in articles)
    category_counts = Counter(article.category for article in articles)
    concept_counts = Counter(concept for article in articles for concept in article.concepts)
    chart_paths: list[str] = []
    chart_specs = [
        ("source_type_distribution.png", source_counts, "Source Types"),
        ("category_distribution.png", category_counts, "Categories"),
        ("top_concepts.png", Counter(dict(concept_counts.most_common(config.chart_top_n))), "Top Concepts"),
    ]
    for filename, counter, title in chart_specs:
        if not counter:
            continue
        labels = [pretty_label(name) for name in counter.keys()]
        values = list(counter.values())
        figure, axis = plt.subplots(figsize=(10, 5))
        axis.bar(labels, values, color="#4e79a7")
        axis.set_title(title)
        axis.set_ylabel("Count")
        axis.tick_params(axis="x", rotation=30)
        figure.tight_layout()
        path = config.outputs_dir / "charts" / filename
        figure.savefig(path, dpi=160)
        plt.close(figure)
        chart_paths.append(config.relative_display(path))
    return chart_paths


def export_everything(config: WorkspaceConfig) -> dict[str, object]:
    articles = load_articles(config)
    manifest = load_manifest(config)
    payload = {
        "ingested_sources": len(manifest),
        "compiled_articles": len(articles),
        "digest": export_digest(config, articles),
        "slides": export_marp_slides(config, articles),
        "charts": export_charts(config, articles),
    }
    (config.outputs_dir / "export_manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
