from __future__ import annotations

import json

from living_knowledge_pipeline.compiler import load_articles
from living_knowledge_pipeline.config import WorkspaceConfig
from living_knowledge_pipeline.models import LintIssue, WikiArticle
from living_knowledge_pipeline.text_utils import slugify, wiki_links_from_text


def valid_link_targets(articles: list[WikiArticle]) -> set[str]:
    targets = {"Home"}
    for article in articles:
        targets.add(f"articles/{article.slug}")
        targets.add(f"categories/{slugify(article.category)}")
        for concept in article.concepts:
            targets.add(f"concepts/{slugify(concept)}")
    return targets


def lint_articles(config: WorkspaceConfig, articles: list[WikiArticle] | None = None) -> list[LintIssue]:
    articles = articles or load_articles(config)
    issues: list[LintIssue] = []
    targets = valid_link_targets(articles)
    inbound_links: dict[str, int] = {article.slug: 0 for article in articles}
    for article in articles:
        for target_slug in article.related_slugs:
            if target_slug in inbound_links:
                inbound_links[target_slug] += 1
    for article in articles:
        text = (config.wiki_articles_dir / f"{article.slug}.md").read_text(encoding="utf-8")
        if len(article.summary) < 120:
            issues.append(
                LintIssue("warning", article.slug, "Short summary", "Summary is brief and may need richer synthesis.")
            )
        if len(article.evidence) < 2:
            issues.append(
                LintIssue("warning", article.slug, "Thin evidence", "Article has fewer than two evidence bullets.")
            )
        if len(article.concepts) < 3:
            issues.append(
                LintIssue("warning", article.slug, "Sparse concepts", "Article extracted too few concepts.")
            )
        if not article.related_slugs:
            issues.append(
                LintIssue("info", article.slug, "No related notes", "Article has no related-note links yet.")
            )
        if inbound_links.get(article.slug, 0) == 0:
            issues.append(
                LintIssue("info", article.slug, "Orphan note", "No other note links back to this article yet.")
            )
        for target in wiki_links_from_text(text):
            if target not in targets:
                issues.append(
                    LintIssue("error", article.slug, "Broken wiki link", f"Link target `{target}` does not resolve.")
                )
    (config.reports_dir / "lint_report.json").write_text(
        json.dumps([issue.to_dict() for issue in issues], indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Lint Report",
        "",
        f"- Articles checked: {len(articles)}",
        f"- Issues found: {len(issues)}",
        "",
    ]
    if not issues:
        lines.append("No lint issues found.")
    else:
        for issue in issues:
            lines.append(f"- [{issue.severity.upper()}] `{issue.article_slug}` {issue.title}: {issue.message}")
    (config.reports_dir / "lint_report.md").write_text("\n".join(lines), encoding="utf-8")
    return issues
