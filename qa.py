from __future__ import annotations

from datetime import datetime

from living_knowledge_pipeline.compiler import load_articles
from living_knowledge_pipeline.config import WorkspaceConfig
from living_knowledge_pipeline.indexing import load_search_index, search_articles
from living_knowledge_pipeline.llm import call_openai, llm_ready, parse_json_object, trim_for_context
from living_knowledge_pipeline.models import AnswerResult, SearchHit
from living_knowledge_pipeline.text_utils import best_excerpt, slugify
from living_knowledge_pipeline.workspace_artifacts import write_workspace_index


def supplemental_hits(question: str, articles, existing_slugs: set[str]):
    lowered = question.lower()
    if not any(term in lowered for term in {"workspace", "overview", "project", "projects", "main"}):
        return []
    ranked = sorted(
        articles,
        key=lambda article: (
            article.source_path.lower().endswith("readme.md"),
            "project" in article.title.lower() or "case study" in article.title.lower(),
            article.word_count,
        ),
        reverse=True,
    )
    extras = []
    for article in ranked:
        if article.slug in existing_slugs:
            continue
        extras.append(article)
        if len(extras) == 3:
            break
    return extras


def build_context(question: str, hits, article_lookup, max_chars: int) -> str:
    chunks: list[str] = []
    for hit in hits:
        article = article_lookup[hit.slug]
        chunks.append(
            "\n".join(
                [
                    f"Title: {article.title}",
                    f"Path: {article.source_path}",
                    f"Category: {article.category}",
                    f"Summary: {article.summary}",
                    "Evidence:",
                    *[f"- {item}" for item in article.evidence[:4]],
                    f"Concepts: {', '.join(article.concepts[:6])}",
                ]
            )
        )
    return trim_for_context("\n\n---\n\n".join(chunks), max_chars)


def local_answer(question: str, hits, article_lookup) -> tuple[str, list[str]]:
    evidence: list[str] = []
    answer_lines = ["The current wiki points to these strongest threads:"]
    for hit in hits[:3]:
        article = article_lookup[hit.slug]
        excerpt = best_excerpt(" ".join([article.summary, *article.evidence]), query=question)
        answer_lines.append(f"- {article.title}: {excerpt}")
        evidence.append(f"{article.title}: {excerpt}")
    answer_lines.append("")
    answer_lines.append("Best next notes to inspect: " + ", ".join(hit.title for hit in hits[:3]))
    return "\n".join(answer_lines), evidence


def llm_answer(question: str, config: WorkspaceConfig, hits, article_lookup) -> tuple[str, list[str]] | None:
    if not (config.llm_qa_enabled and llm_ready(config)):
        return None
    prompt = "\n".join(
        [
            f"User question: {question}",
            "",
            "Answer using only the provided wiki context. Return valid JSON only in this exact shape:",
            '{"answer":"...", "evidence":["..."]}',
            "",
            "Rules:",
            "- The answer should be concise but actually answer the question.",
            "- Prefer synthesis over quoting.",
            "- If the context is incomplete, say so briefly rather than inventing details.",
            "- Evidence should be 2 to 5 short support bullets tied to specific notes.",
            "- Do not wrap the JSON in markdown fences.",
            "",
            "Wiki context:",
            build_context(question, hits[:5], article_lookup, config.llm_max_context_chars),
        ]
    )
    instructions = (
        "You answer questions over a living research wiki. "
        "Synthesize the supplied notes faithfully and keep the answer usable for teammates."
    )
    try:
        raw = call_openai(
            config=config,
            model=config.llm_qa_model,
            instructions=instructions,
            prompt=prompt,
            reasoning_effort=config.llm_qa_reasoning_effort,
            verbosity=config.llm_qa_verbosity,
        )
        payload = parse_json_object(raw)
        answer = str(payload.get("answer", "")).strip()
        evidence = [str(item).strip() for item in payload.get("evidence", []) if str(item).strip()]
        if not answer:
            return None
        if not evidence:
            for hit in hits[:3]:
                article = article_lookup[hit.slug]
                evidence.append(f"{article.title}: {best_excerpt(article.summary, query=question)}")
        return answer, evidence[:5]
    except Exception:
        return None


def compose_answer(question: str, config: WorkspaceConfig, file_back: bool = True) -> AnswerResult:
    articles = load_articles(config)
    search_index = load_search_index(config)
    hits = search_articles(question, articles=articles, search_index=search_index, top_k=4)
    article_lookup = {article.slug: article for article in articles}
    if len(hits) < 3:
        for article in supplemental_hits(question, articles, {hit.slug for hit in hits}):
            hits.append(
                SearchHit(
                    slug=article.slug,
                    title=article.title,
                    score=0.1,
                    excerpt=best_excerpt(" ".join([article.summary, *article.evidence]), query=question),
                )
            )
    if not hits:
        answer = "The current wiki does not contain enough relevant material to answer that confidently yet."
        return AnswerResult(question=question, answer=answer, evidence=[], hits=[], note_path=None)
    llm_result = llm_answer(question, config, hits, article_lookup)
    if llm_result is None:
        answer, evidence = local_answer(question, hits, article_lookup)
    else:
        answer, evidence = llm_result
    note_path: str | None = None
    if file_back:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        slug = slugify(question)[:60]
        note_file = config.wiki_answers_dir / f"{timestamp}-{slug}.md"
        note_file.write_text(
            "\n".join(
                [
                    f"# Q&A: {question}",
                    "",
                    "## Answer",
                    answer,
                    "",
                    "## Evidence",
                    *[f"- {item}" for item in evidence],
                    "",
                    "## Citations",
                    *[f"- [[articles/{hit.slug}|{hit.title}]]" for hit in hits],
                ]
            ),
            encoding="utf-8",
        )
        write_workspace_index(config, articles)
        note_path = config.relative_display(note_file)
    return AnswerResult(question=question, answer=answer, evidence=evidence, hits=hits, note_path=note_path)
