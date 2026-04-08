from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
import zipfile

from living_knowledge_pipeline.compiler import attach_related_articles
from living_knowledge_pipeline.indexing import build_search_payload, search_articles
from living_knowledge_pipeline.llm import llm_status, parse_json_object
from living_knowledge_pipeline.models import WikiArticle
from living_knowledge_pipeline.config import ensure_workspace, load_config
from living_knowledge_pipeline.extractors import (
    extract_content,
    extract_docx_text,
    extract_presentation_text,
    fallback_source_title,
    infer_category,
    suggest_pdf_title,
)
from living_knowledge_pipeline.ingest import ingest_sources
from living_knowledge_pipeline.text_utils import extract_title, slugify
from living_knowledge_pipeline.workspace_artifacts import append_log_entry, write_workspace_index


class TextUtilsTests(unittest.TestCase):
    def test_extract_title_prefers_heading(self) -> None:
        text = "# Project Memory\n\nSome details."
        self.assertEqual(extract_title(text, "fallback"), "Project Memory")

    def test_slugify_normalizes_text(self) -> None:
        self.assertEqual(slugify("Spotify Hit Project!"), "spotify-hit-project")

    def test_suggest_pdf_title_prefers_chapter_line(self) -> None:
        text = "Predictive Modeling\nChapter 2: A short tour of the predictive modeling process\nNotes"
        self.assertEqual(
            suggest_pdf_title(text),
            "Chapter 2: A short tour of the predictive modeling process",
        )

    def test_fallback_source_title_strips_duplicate_number_suffixes(self) -> None:
        path = Path(r"C:\Users\Malcolm\Downloads\01 Neural Networks-1-6.pdf")
        self.assertEqual(fallback_source_title(path), "01 Neural Networks")

    def test_fallback_source_title_strips_parenthetical_number_suffix(self) -> None:
        path = Path(r"C:\Users\Malcolm\Downloads\01_Python_Virtual_Course (6).pdf")
        self.assertEqual(fallback_source_title(path), "01 Python Virtual Course")

    def test_fallback_source_title_splits_camel_case_and_preserves_acronyms(self) -> None:
        self.assertEqual(fallback_source_title(Path(r"C:\Users\Malcolm\Downloads\BERTPaper.pdf")), "BERT Paper")
        self.assertEqual(fallback_source_title(Path(r"C:\Users\Malcolm\Downloads\09 XAI-1.pdf")), "09 XAI")
        self.assertEqual(fallback_source_title(Path(r"C:\Users\Malcolm\OneDrive\Chapter 4 STats.docx")), "Chapter 4 Stats")


class ExtractorTests(unittest.TestCase):
    def test_infer_category_uses_parent_folder_for_absolute_paths(self) -> None:
        category = infer_category(
            "C:/Users/Malcolm/OneDrive/Desktop/Tableau Project/Computer Prices Project.twbx",
            "workbook",
        )
        self.assertEqual(category, "Tableau Project")

    def test_infer_category_maps_course_materials(self) -> None:
        self.assertEqual(
            infer_category("C:/Users/Malcolm/Downloads/Module 3.pptx", "slides"),
            "R course",
        )
        self.assertEqual(
            infer_category("C:/Users/Malcolm/Downloads/Week2_Day1.pptx", "slides"),
            "Market Driven Decisions",
        )
        self.assertEqual(
            infer_category("C:/Users/Malcolm/Downloads/BERTPaper.pdf", "paper"),
            "Deep Learning Course",
        )
        self.assertEqual(
            infer_category("C:/Users/Malcolm/Downloads/02_Python_Virtual_Course_Pandas_Introduction.pdf", "paper"),
            "Python course",
        )

    def test_extract_content_reads_packaged_tableau_workbook(self) -> None:
        workbook_xml = """<?xml version='1.0' encoding='utf-8'?>
<workbook source-build='2025.2.4' version='18.1'>
  <datasources>
    <datasource caption='Sample Data' name='federated.sample'>
      <connection class='federated'>
        <named-connections>
          <named-connection caption='sample_csv' name='textscan.sample'>
            <connection class='textscan' directory='Data' filename='sample.csv' />
          </named-connection>
        </named-connections>
        <relation type='table'>
          <columns>
            <column datatype='string' name='device_type' ordinal='0' />
            <column datatype='real' name='price_usd' ordinal='1' />
          </columns>
        </relation>
      </connection>
    </datasource>
  </datasources>
  <worksheets>
    <worksheet name='Overview' />
  </worksheets>
</workbook>
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            workbook_path = Path(temp_dir) / "sample_workbook.twbx"
            with zipfile.ZipFile(workbook_path, "w") as archive:
                archive.writestr("sample_workbook.twb", workbook_xml)
                archive.writestr("Data/sample.csv", "device_type,price_usd\nLaptop,999\n")
            text, metadata = extract_content(workbook_path)
        self.assertIn("Tableau workbook: Sample Workbook", text)
        self.assertIn("Worksheets (1): Overview", text)
        self.assertIn("Fields preview (2): device_type, price_usd", text)
        self.assertTrue(metadata["tableau_extracted"])
        self.assertEqual(metadata["source_type"], "workbook")
        self.assertEqual(metadata["suggested_title"], "Sample Workbook")

    def test_extract_presentation_text_reads_slide_titles_and_body(self) -> None:
        core_xml = """<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<cp:coreProperties xmlns:cp='http://schemas.openxmlformats.org/package/2006/metadata/core-properties'
 xmlns:dc='http://purl.org/dc/elements/1.1/'>
  <dc:title>R Module 1</dc:title>
</cp:coreProperties>
"""
        slide_xml = """<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<p:sld xmlns:a='http://schemas.openxmlformats.org/drawingml/2006/main'
 xmlns:p='http://schemas.openxmlformats.org/presentationml/2006/main'>
  <p:cSld>
    <p:spTree>
      <p:sp><p:txBody><a:p><a:r><a:t>Intro to R</a:t></a:r></a:p></p:txBody></p:sp>
      <p:sp><p:txBody><a:p><a:r><a:t>Vectors and data frames</a:t></a:r></a:p></p:txBody></p:sp>
    </p:spTree>
  </p:cSld>
</p:sld>
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            deck_path = Path(temp_dir) / "Module 1.pptx"
            with zipfile.ZipFile(deck_path, "w") as archive:
                archive.writestr("docProps/core.xml", core_xml)
                archive.writestr("ppt/slides/slide1.xml", slide_xml)
            text, metadata = extract_presentation_text(deck_path)
        self.assertIn("Presentation deck: R Module 1", text)
        self.assertIn("Slide 1: Intro to R", text)
        self.assertIn("Vectors and data frames", text)
        self.assertTrue(metadata["presentation_extracted"])
        self.assertEqual(metadata["suggested_title"], "R Module 1")

    def test_extract_presentation_text_ignores_generic_powerpoint_title(self) -> None:
        core_xml = """<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<cp:coreProperties xmlns:cp='http://schemas.openxmlformats.org/package/2006/metadata/core-properties'
 xmlns:dc='http://purl.org/dc/elements/1.1/'>
  <dc:title>PowerPoint Presentation</dc:title>
</cp:coreProperties>
"""
        slide_xml = """<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<p:sld xmlns:a='http://schemas.openxmlformats.org/drawingml/2006/main'
 xmlns:p='http://schemas.openxmlformats.org/presentationml/2006/main'>
  <p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Introduction to Programming in R</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>
</p:sld>
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            deck_path = Path(temp_dir) / "Module 1.pptx"
            with zipfile.ZipFile(deck_path, "w") as archive:
                archive.writestr("docProps/core.xml", core_xml)
                archive.writestr("ppt/slides/slide1.xml", slide_xml)
            _, metadata = extract_presentation_text(deck_path)
        self.assertEqual(metadata["suggested_title"], "Module 1 - Introduction to Programming in R")

    def test_extract_presentation_text_prefixes_week_day_decks(self) -> None:
        core_xml = """<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<cp:coreProperties xmlns:cp='http://schemas.openxmlformats.org/package/2006/metadata/core-properties'
 xmlns:dc='http://purl.org/dc/elements/1.1/'>
  <dc:title>PowerPoint Presentation</dc:title>
</cp:coreProperties>
"""
        slide_xml = """<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<p:sld xmlns:a='http://schemas.openxmlformats.org/drawingml/2006/main'
 xmlns:p='http://schemas.openxmlformats.org/presentationml/2006/main'>
  <p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Segmentation/Clustering</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld>
</p:sld>
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            deck_path = Path(temp_dir) / "Week2_Day1.pptx"
            with zipfile.ZipFile(deck_path, "w") as archive:
                archive.writestr("docProps/core.xml", core_xml)
                archive.writestr("ppt/slides/slide1.xml", slide_xml)
            _, metadata = extract_presentation_text(deck_path)
        self.assertEqual(metadata["suggested_title"], "Week 2 Day 1 - Segmentation/Clustering")

    def test_extract_docx_text_reads_paragraphs_and_comments(self) -> None:
        document_xml = """<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'>
  <w:body>
    <w:p><w:r><w:t>Chapter 3: Regression Review</w:t></w:r></w:p>
    <w:p><w:r><w:t>Linear models estimate relationships between predictors and outcomes.</w:t></w:r></w:p>
  </w:body>
</w:document>
"""
        comments_xml = """<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<w:comments xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'>
  <w:comment w:id='0'>
    <w:p><w:r><w:t>Remember to compare training and validation error.</w:t></w:r></w:p>
  </w:comment>
</w:comments>
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            doc_path = Path(temp_dir) / "Chapter 3 Stats notes.docx"
            with zipfile.ZipFile(doc_path, "w") as archive:
                archive.writestr("word/document.xml", document_xml)
                archive.writestr("word/comments.xml", comments_xml)
            text, metadata = extract_docx_text(doc_path)
        self.assertIn("Word document: Chapter 3: Regression Review", text)
        self.assertIn("Linear models estimate relationships between predictors and outcomes.", text)
        self.assertIn("Remember to compare training and validation error.", text)
        self.assertTrue(metadata["docx_extracted"])
        self.assertEqual(metadata["suggested_title"], "Chapter 3: Regression Review")


class SearchTests(unittest.TestCase):
    def test_search_ranks_relevant_article_first(self) -> None:
        articles = [
            WikiArticle(
                title="Spotify Hit Project",
                slug="spotify-hit-project",
                source_id="spotify-hit-project",
                source_type="article",
                category="spotify_hit_project",
                source_path="spotify_hit_project/README.md",
                raw_text_path="knowledge_base/raw/source_docs/spotify.txt",
                summary="This project predicts hit songs and uses grouped leakage-safe evaluation.",
                evidence=["Balanced accuracy is the primary metric."],
                concepts=["spotify", "leakage", "evaluation"],
                related_titles=[],
                related_slugs=[],
                word_count=120,
                compiled_at="2026-04-04T12:00:00",
            ),
            WikiArticle(
                title="EDM Case Study",
                slug="edm-case-study",
                source_id="edm-case-study",
                source_type="article",
                category="edm_case_study",
                source_path="edm_case_study/README.md",
                raw_text_path="knowledge_base/raw/source_docs/edm.txt",
                summary="This project classifies EDM genres from audio features.",
                evidence=["The provided train/test split is authoritative."],
                concepts=["edm", "audio", "classification"],
                related_titles=[],
                related_slugs=[],
                word_count=120,
                compiled_at="2026-04-04T12:00:00",
            ),
        ]
        search_index = build_search_payload(articles)
        hits = search_articles("spotify leakage", articles=articles, search_index=search_index)
        self.assertTrue(hits)
        self.assertEqual(hits[0].slug, "spotify-hit-project")

    def test_attach_related_articles_adds_inbound_link_for_orphaned_note(self) -> None:
        articles = [
            WikiArticle(
                title="Alpha",
                slug="alpha",
                source_id="alpha",
                source_type="article",
                category="docs",
                source_path="docs/alpha.md",
                raw_text_path="knowledge_base/raw/source_docs/alpha.txt",
                summary="Alpha summary",
                evidence=["Alpha evidence"],
                concepts=["alpha-only"],
                related_titles=[],
                related_slugs=[],
                word_count=100,
                compiled_at="2026-04-08T12:00:00",
            ),
            WikiArticle(
                title="Beta",
                slug="beta",
                source_id="beta",
                source_type="article",
                category="docs",
                source_path="docs/beta.md",
                raw_text_path="knowledge_base/raw/source_docs/beta.txt",
                summary="Beta summary",
                evidence=["Beta evidence"],
                concepts=["beta-only"],
                related_titles=[],
                related_slugs=[],
                word_count=100,
                compiled_at="2026-04-08T12:00:00",
            ),
            WikiArticle(
                title="Gamma",
                slug="gamma",
                source_id="gamma",
                source_type="article",
                category="docs",
                source_path="docs/gamma.md",
                raw_text_path="knowledge_base/raw/source_docs/gamma.txt",
                summary="Gamma summary",
                evidence=["Gamma evidence"],
                concepts=["gamma-only"],
                related_titles=[],
                related_slugs=[],
                word_count=100,
                compiled_at="2026-04-08T12:00:00",
            ),
        ]
        attach_related_articles(articles, max_related_links=1)
        inbound = {article.slug: 0 for article in articles}
        for article in articles:
            for slug in article.related_slugs:
                inbound[slug] += 1
        self.assertTrue(all(count >= 1 for count in inbound.values()))
        self.assertTrue(any(len(article.related_slugs) > 1 for article in articles))


class LLMTests(unittest.TestCase):
    def test_parse_json_object_handles_fenced_output(self) -> None:
        payload = parse_json_object("```json\n{\"answer\":\"ok\"}\n```")
        self.assertEqual(payload["answer"], "ok")

    def test_llm_status_reports_local_fallback_without_key(self) -> None:
        previous = os.environ.pop("OPENAI_API_KEY", None)
        try:
            config = load_config(Path("knowledge_pipeline.toml"))
            status = llm_status(config)
            self.assertEqual(status.backend, "local_fallback")
            self.assertFalse(status.api_key_present)
        finally:
            if previous is not None:
                os.environ["OPENAI_API_KEY"] = previous


class WorkspaceArtifactTests(unittest.TestCase):
    def write_temp_config(self, temp_dir: str) -> Path:
        config_path = Path(temp_dir) / "knowledge_pipeline.toml"
        config_path.write_text(
            "\n".join(
                [
                    "[project]",
                    'name = "Test Wiki"',
                    'workspace_root = "knowledge_base"',
                    "",
                    "[sources]",
                    "paths = []",
                    'include_extensions = [".md"]',
                    "exclude_patterns = []",
                    "",
                    "[compile]",
                    "summary_sentences = 4",
                    "evidence_sentences = 5",
                    "max_concepts = 8",
                    "max_related_links = 4",
                    "",
                    "[llm]",
                    'provider = "openai"',
                    "enabled = false",
                    'api_key_env_var = "OPENAI_API_KEY"',
                    'base_url = "https://api.openai.com/v1"',
                    "store = false",
                    "compile_with_llm = false",
                    "qa_with_llm = false",
                    'compile_model = "gpt-5.4-mini"',
                    'qa_model = "gpt-5.4"',
                    'compile_reasoning_effort = "none"',
                    'qa_reasoning_effort = "low"',
                    'compile_verbosity = "low"',
                    'qa_verbosity = "medium"',
                    "max_source_chars = 24000",
                    "max_context_chars = 18000",
                    "timeout_seconds = 90",
                    "",
                    "[outputs]",
                    "chart_top_n = 10",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return config_path

    def test_write_workspace_index_lists_articles_and_answers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = load_config(self.write_temp_config(temp_dir))
            ensure_workspace(config)
            (config.wiki_answers_dir / "20260408-example-answer.md").write_text(
                "# Q&A: Example Answer\n\n## Answer\nUseful summary.\n",
                encoding="utf-8",
            )
            articles = [
                WikiArticle(
                    title="Spotify Hit Project",
                    slug="spotify-hit-project",
                    source_id="spotify-hit-project",
                    source_type="article",
                    category="spotify_hit_project",
                    source_path="spotify_hit_project/README.md",
                    raw_text_path="knowledge_base/raw/source_docs/spotify.txt",
                    summary="This project predicts hit songs and uses grouped leakage-safe evaluation.",
                    evidence=["Balanced accuracy is the primary metric."],
                    concepts=["spotify", "evaluation", "leakage"],
                    related_titles=[],
                    related_slugs=[],
                    word_count=120,
                    compiled_at="2026-04-04T12:00:00",
                ),
                WikiArticle(
                    title="EDM Case Study",
                    slug="edm-case-study",
                    source_id="edm-case-study",
                    source_type="article",
                    category="edm_case_study",
                    source_path="edm_case_study/README.md",
                    raw_text_path="knowledge_base/raw/source_docs/edm.txt",
                    summary="This project evaluates EDM genre classification decisions.",
                    evidence=["The provided train/test split is authoritative."],
                    concepts=["edm", "evaluation", "classification"],
                    related_titles=[],
                    related_slugs=[],
                    word_count=120,
                    compiled_at="2026-04-04T12:00:00",
                ),
            ]
            write_workspace_index(config, articles)
            text = config.index_path.read_text(encoding="utf-8")
            self.assertIn("# Test Wiki Index", text)
            self.assertIn("[AGENTS.md](AGENTS.md)", text)
            self.assertIn("[Spotify Hit Project](wiki/articles/spotify-hit-project.md)", text)
            self.assertIn("[Evaluation](wiki/concepts/evaluation.md)", text)
            self.assertIn("[Q&A: Example Answer](wiki/answers/20260408-example-answer.md)", text)

    def test_append_log_entry_uses_parseable_heading(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = load_config(self.write_temp_config(temp_dir))
            ensure_workspace(config)
            append_log_entry(
                config,
                operation="query",
                title="What matters most?",
                bullets=["Relevant notes used: 2"],
                links=[("Filed answer", "wiki/answers/example.md")],
            )
            text = config.log_path.read_text(encoding="utf-8")
            self.assertIn("## [", text)
            self.assertIn("] query | What matters most?", text)
            self.assertIn("[Filed answer](wiki/answers/example.md)", text)

    def test_ingest_sources_honors_category_override(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "knowledge_pipeline.toml"
            source_path = Path(temp_dir) / "notes.txt"
            source_path.write_text("# Chapter 8\nPredictive Modeling notes.\n", encoding="utf-8")
            config_path.write_text(
                "\n".join(
                    [
                        "[project]",
                        'name = "Test Wiki"',
                        'workspace_root = "knowledge_base"',
                        "",
                        "[sources]",
                        f'paths = ["{source_path.as_posix()}"]',
                        'include_extensions = [".txt"]',
                        "exclude_patterns = []",
                        "",
                        "[sources.category_overrides]",
                        f'"{source_path.as_posix()}" = "Predictive modeling PDF"',
                        "",
                        "[compile]",
                        "summary_sentences = 4",
                        "evidence_sentences = 5",
                        "max_concepts = 8",
                        "max_related_links = 4",
                        "",
                        "[llm]",
                        'provider = "openai"',
                        "enabled = false",
                        'api_key_env_var = "OPENAI_API_KEY"',
                        'base_url = "https://api.openai.com/v1"',
                        "store = false",
                        "compile_with_llm = false",
                        "qa_with_llm = false",
                        'compile_model = "gpt-5.4-mini"',
                        'qa_model = "gpt-5.4"',
                        'compile_reasoning_effort = "none"',
                        'qa_reasoning_effort = "low"',
                        'compile_verbosity = "low"',
                        'qa_verbosity = "medium"',
                        "max_source_chars = 24000",
                        "max_context_chars = 18000",
                        "timeout_seconds = 90",
                        "",
                        "[outputs]",
                        "chart_top_n = 10",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            config = load_config(config_path)
            ensure_workspace(config)
            records = ingest_sources(config)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].category, "Predictive modeling PDF")


if __name__ == "__main__":
    unittest.main()
