from __future__ import annotations

import csv
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

from living_knowledge_pipeline.text_utils import normalize_whitespace, pretty_label


TEXT_EXTENSIONS = {".md", ".txt", ".py", ".r", ".toml", ".yaml", ".yml"}
DATA_EXTENSIONS = {".csv", ".tsv", ".json"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
TABLEAU_EXTENSIONS = {".twb", ".twbx"}
PRESENTATION_EXTENSIONS = {".pptx"}
DOCUMENT_EXTENSIONS = {".docx"}
WINDOWS_DRIVE_PATTERN = re.compile(r"^[a-zA-Z]:$")
PDF_CHAPTER_PATTERN = re.compile(r"^chapter\s+\d+\b", re.IGNORECASE)
TRAILING_NUMBER_SUFFIX_PATTERN = re.compile(r"(?:[-_ ]\d+)+$")
TRAILING_PAREN_NUMBER_PATTERN = re.compile(r"(?:\s*\(\d+\))+$")
GENERIC_PRESENTATION_TITLES = {
    "powerpoint presentation",
    "presentation",
    "microsoft powerpoint presentation",
}
MODULE_FILENAME_PATTERN = re.compile(r"^module\s+\d+$", re.IGNORECASE)
WEEK_DAY_FILENAME_PATTERN = re.compile(r"^week\s*(\d+)[ _-]*day\s*(\d+)$", re.IGNORECASE)
CAMEL_BOUNDARY_PATTERN = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
DEEP_LEARNING_FILENAME_HINTS = ("xai", "bert", "llm")


def infer_source_type(path: Path) -> str:
    suffix = path.suffix.lower()
    lowered_parts = {part.lower() for part in path.parts}
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in TABLEAU_EXTENSIONS:
        return "workbook"
    if suffix in PRESENTATION_EXTENSIONS:
        return "slides"
    if suffix == ".pdf":
        return "paper"
    if suffix in DATA_EXTENSIONS or "data" in lowered_parts:
        return "dataset"
    if suffix in {".py", ".r", ".ipynb", ".js", ".ts", ".tsx"}:
        return "repo"
    return "article"


def infer_category(relative_path: str, source_type: str) -> str:
    normalized = relative_path.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    if not parts:
        return source_type
    is_absolute = normalized.startswith("/") or WINDOWS_DRIVE_PATTERN.fullmatch(parts[0]) is not None
    filename = parts[-1].lower() if parts else ""
    stem = Path(filename).stem
    if filename.startswith("module ") and filename.endswith(".pptx"):
        return "R course"
    if WEEK_DAY_FILENAME_PATTERN.match(stem):
        return "Market Driven Decisions"
    if any(hint in stem for hint in DEEP_LEARNING_FILENAME_HINTS):
        return "Deep Learning Course"
    if "python_virtual_course" in filename:
        return "Python course"
    if is_absolute:
        return parts[-2] if len(parts) >= 2 else source_type
    if len(parts) == 1:
        return "root"
    return parts[0]


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def fallback_source_title(path: Path) -> str:
    cleaned_stem = TRAILING_PAREN_NUMBER_PATTERN.sub("", path.stem)
    cleaned_stem = TRAILING_NUMBER_SUFFIX_PATTERN.sub("", cleaned_stem).strip(" -_")
    normalized = CAMEL_BOUNDARY_PATTERN.sub(" ", cleaned_stem or path.stem).replace("_", " ").replace("-", " ")
    tokens = [token for token in normalized.split() if token]
    if not tokens:
        return pretty_label(path.stem)
    merged_tokens: list[str] = []
    index = 0
    while index < len(tokens):
        current = tokens[index]
        following = tokens[index + 1] if index + 1 < len(tokens) else ""
        if (
            len(current) == 1
            and current.isupper()
            and following[:1].isupper()
            and following[1:].islower()
        ):
            merged_tokens.append(current + following.lower())
            index += 2
            continue
        merged_tokens.append(current)
        index += 1
    formatted: list[str] = []
    for token in merged_tokens:
        if token.isdigit():
            formatted.append(token)
        elif token.isupper() and len(token) <= 8:
            formatted.append(token)
        else:
            formatted.append(token.capitalize())
    return " ".join(formatted)


def extract_csv_text(path: Path) -> tuple[str, dict[str, object]]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        rows = [row for _, row in zip(range(6), reader)]
    if not rows:
        return "Empty tabular file.", {"rows_previewed": 0}
    headers = rows[0]
    sample_rows = rows[1:]
    preview_lines = [
        f"Dataset file: {path.name}",
        f"Columns ({len(headers)}): {', '.join(headers[:12]) or 'n/a'}",
        f"Preview rows: {len(sample_rows)}",
    ]
    for row in sample_rows[:5]:
        preview_lines.append("- " + " | ".join(cell[:40] for cell in row[:12]))
    return "\n".join(preview_lines), {"rows_previewed": len(sample_rows), "columns": headers}


def extract_json_text(path: Path) -> tuple[str, dict[str, object]]:
    try:
        payload = json.loads(read_text_file(path))
    except json.JSONDecodeError:
        raw = read_text_file(path)
        return raw[:4000], {"json_valid": False}
    if isinstance(payload, dict):
        keys = list(payload.keys())
        summary = [
            f"JSON file: {path.name}",
            f"Top-level keys ({len(keys)}): {', '.join(keys[:20]) or 'n/a'}",
            json.dumps(payload, indent=2)[:3000],
        ]
        return "\n".join(summary), {"json_valid": True, "keys": keys[:50]}
    if isinstance(payload, list):
        summary = [
            f"JSON list file: {path.name}",
            f"Items: {len(payload)}",
            json.dumps(payload[:3], indent=2)[:3000],
        ]
        return "\n".join(summary), {"json_valid": True, "items": len(payload)}
    return str(payload), {"json_valid": True}


def extract_pdf_text(path: Path) -> tuple[str, dict[str, object]]:
    try:
        from pypdf import PdfReader
    except ImportError:
        return "PDF support requires the optional pypdf package.", {
            "pdf_extracted": False,
            "suggested_title": fallback_source_title(path),
        }
    try:
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        combined = "\n".join(page.strip() for page in pages if page.strip())
        metadata: dict[str, object] = {
            "pdf_extracted": True,
            "pages": len(reader.pages),
        }
        title_hint = suggest_pdf_title(combined)
        metadata["suggested_title"] = title_hint or fallback_source_title(path)
        return combined or "PDF contained no extractable text.", metadata
    except Exception as exc:  # pragma: no cover
        return f"Failed to extract PDF text: {exc}", {
            "pdf_extracted": False,
            "error": str(exc),
            "suggested_title": fallback_source_title(path),
        }


def suggest_pdf_title(text: str) -> str | None:
    for raw_line in text.splitlines()[:40]:
        line = normalize_whitespace(raw_line)
        if not line:
            continue
        if PDF_CHAPTER_PATTERN.match(line):
            return line
    return None


def unique_items(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        cleaned = normalize_whitespace(value)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        ordered.append(cleaned)
    return ordered


def xml_text_runs(root: ET.Element) -> list[str]:
    return unique_items(
        [
            element.text or ""
            for element in root.iter()
            if element.tag.endswith("}t") or element.tag == "t"
        ]
    )


def xml_paragraph_runs(root: ET.Element) -> list[str]:
    paragraphs: list[str] = []
    for element in root.iter():
        if not (element.tag.endswith("}p") or element.tag == "p"):
            continue
        pieces = [
            node.text or ""
            for node in element.iter()
            if node.tag.endswith("}t") or node.tag == "t"
        ]
        paragraph = normalize_whitespace("".join(pieces))
        if paragraph:
            paragraphs.append(paragraph)
    return unique_items(paragraphs)


def archive_numeric_sort_key(path_name: str) -> tuple[int, str]:
    match = re.search(r"(\d+)", Path(path_name).stem)
    return (int(match.group(1)) if match else 0, path_name)


def presentation_prefix(path: Path) -> str | None:
    module_title = pretty_label(path.stem)
    if MODULE_FILENAME_PATTERN.match(module_title):
        return module_title
    week_day = WEEK_DAY_FILENAME_PATTERN.match(path.stem)
    if week_day:
        return f"Week {week_day.group(1)} Day {week_day.group(2)}"
    return None


def is_week_day_deck(path: Path) -> bool:
    return WEEK_DAY_FILENAME_PATTERN.match(path.stem) is not None


def suggest_presentation_title(path: Path, core_title: str | None, slide_texts: list[list[str]]) -> str:
    fallback = fallback_source_title(path)
    prefix = presentation_prefix(path)
    if core_title:
        cleaned = normalize_whitespace(core_title)
        if cleaned and cleaned.lower() not in GENERIC_PRESENTATION_TITLES:
            if is_week_day_deck(path) and prefix and cleaned.lower() != prefix.lower():
                return f"{prefix} - {cleaned}"
            return cleaned
    slide_title: str | None = None
    for slide in slide_texts:
        for line in slide:
            cleaned = normalize_whitespace(line)
            if cleaned:
                slide_title = cleaned
                break
        if slide_title:
            break
    if slide_title:
        if prefix and slide_title.lower() != prefix.lower():
            return f"{prefix} - {slide_title}"
        return slide_title
    return fallback


def extract_presentation_text(path: Path) -> tuple[str, dict[str, object]]:
    try:
        with zipfile.ZipFile(path) as archive:
            slide_names = sorted(
                [name for name in archive.namelist() if name.startswith("ppt/slides/slide") and name.endswith(".xml")],
                key=archive_numeric_sort_key,
            )
            notes_names = sorted(
                [
                    name
                    for name in archive.namelist()
                    if name.startswith("ppt/notesSlides/notesSlide") and name.endswith(".xml")
                ],
                key=archive_numeric_sort_key,
            )
            core_title: str | None = None
            if "docProps/core.xml" in archive.namelist():
                try:
                    core_root = ET.fromstring(archive.read("docProps/core.xml"))
                    for element in core_root.iter():
                        if element.tag.endswith("}title") or element.tag == "title":
                            value = normalize_whitespace(element.text or "")
                            if value:
                                core_title = value
                                break
                except ET.ParseError:
                    core_title = None

            slide_texts: list[list[str]] = []
            slide_lines: list[str] = []
            slide_titles: list[str] = []
            for index, slide_name in enumerate(slide_names, start=1):
                root = ET.fromstring(archive.read(slide_name))
                texts = xml_text_runs(root)
                if not texts:
                    continue
                slide_texts.append(texts)
                slide_titles.append(texts[0])
                slide_lines.append(f"Slide {index}: {texts[0]}")
                for item in texts[1:12]:
                    slide_lines.append(f"- {item}")

            notes_lines: list[str] = []
            for index, notes_name in enumerate(notes_names, start=1):
                root = ET.fromstring(archive.read(notes_name))
                texts = xml_text_runs(root)
                if not texts:
                    continue
                notes_lines.append(f"Notes {index}:")
                for item in texts[:10]:
                    notes_lines.append(f"- {item}")

    except (OSError, zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
        return f"Failed to extract presentation text: {exc}", {
            "presentation_extracted": False,
            "error": str(exc),
            "suggested_title": fallback_source_title(path),
        }

    suggested_title = suggest_presentation_title(path, core_title, slide_texts)
    lines = [
        f"Presentation deck: {suggested_title}",
        f"Presentation file: {path.name}",
        f"Slides: {len(slide_titles)}",
    ]
    if slide_titles:
        lines.append(f"Slide titles: {', '.join(slide_titles[:12])}")
    lines.extend(["", "## Slide Content", *slide_lines] if slide_lines else ["", "No slide text extracted."])
    if notes_lines:
        lines.extend(["", "## Speaker Notes", *notes_lines])
    return "\n".join(lines), {
        "presentation_extracted": True,
        "slides": len(slide_titles),
        "slide_titles": slide_titles[:50],
        "suggested_title": suggested_title,
        "notes_slides": len(notes_names),
    }


def suggest_docx_title(path: Path, core_title: str | None, paragraphs: list[str]) -> str:
    if core_title:
        cleaned = normalize_whitespace(core_title)
        if cleaned:
            return cleaned
    for paragraph in paragraphs[:8]:
        if PDF_CHAPTER_PATTERN.match(paragraph):
            return paragraph
    return fallback_source_title(path)


def extract_docx_text(path: Path) -> tuple[str, dict[str, object]]:
    try:
        with zipfile.ZipFile(path) as archive:
            if "word/document.xml" not in archive.namelist():
                return "Word document did not contain document.xml.", {
                    "docx_extracted": False,
                    "suggested_title": fallback_source_title(path),
                }
            document_root = ET.fromstring(archive.read("word/document.xml"))
            paragraphs = xml_paragraph_runs(document_root)

            comments: list[str] = []
            if "word/comments.xml" in archive.namelist():
                try:
                    comments_root = ET.fromstring(archive.read("word/comments.xml"))
                    comments = xml_paragraph_runs(comments_root)
                except ET.ParseError:
                    comments = []

            core_title: str | None = None
            if "docProps/core.xml" in archive.namelist():
                try:
                    core_root = ET.fromstring(archive.read("docProps/core.xml"))
                    for element in core_root.iter():
                        if element.tag.endswith("}title") or element.tag == "title":
                            value = normalize_whitespace(element.text or "")
                            if value:
                                core_title = value
                                break
                except ET.ParseError:
                    core_title = None
    except (OSError, zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
        return f"Failed to extract Word document text: {exc}", {
            "docx_extracted": False,
            "error": str(exc),
            "suggested_title": fallback_source_title(path),
        }

    suggested_title = suggest_docx_title(path, core_title, paragraphs)
    lines = [
        f"Word document: {suggested_title}",
        f"Document file: {path.name}",
        f"Paragraphs: {len(paragraphs)}",
    ]
    if paragraphs:
        lines.extend(["", "## Content", *paragraphs])
    else:
        lines.extend(["", "No document text extracted."])
    if comments:
        lines.extend(["", "## Comments", *comments])
    return "\n".join(lines), {
        "docx_extracted": True,
        "paragraphs": len(paragraphs),
        "comments": comments[:50],
        "suggested_title": suggested_title,
    }


def tableau_connection_label(connection: ET.Element) -> str | None:
    filename = connection.get("filename")
    directory = connection.get("directory")
    if filename and directory:
        return f"{directory.rstrip('/\\')}/{filename}"
    if filename:
        return filename
    return connection.get("server")


def extract_tableau_text(path: Path) -> tuple[str, dict[str, object]]:
    packaged_assets: list[str] = []
    try:
        if path.suffix.lower() == ".twb":
            xml_bytes = path.read_bytes()
            workbook_name = path.name
        else:
            with zipfile.ZipFile(path) as archive:
                workbook_name = next(
                    (name for name in archive.namelist() if name.lower().endswith(".twb")),
                    "",
                )
                if not workbook_name:
                    return "Packaged Tableau workbook did not contain a .twb file.", {
                        "tableau_extracted": False,
                        "suggested_title": fallback_source_title(path),
                    }
                xml_bytes = archive.read(workbook_name)
                packaged_assets = [
                    name
                    for name in archive.namelist()
                    if not name.endswith("/") and name != workbook_name
                ]
    except (OSError, zipfile.BadZipFile) as exc:
        return f"Failed to open Tableau workbook: {exc}", {
            "tableau_extracted": False,
            "error": str(exc),
            "suggested_title": fallback_source_title(path),
        }

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        return f"Failed to parse Tableau workbook XML: {exc}", {
            "tableau_extracted": False,
            "error": str(exc),
            "suggested_title": fallback_source_title(path),
        }

    worksheets = unique_items([item.get("name", "") for item in root.findall(".//worksheet")])
    dashboards = unique_items([item.get("name", "") for item in root.findall(".//dashboard")])
    datasources = unique_items(
        [item.get("caption") or item.get("name", "") for item in root.findall(".//datasource")]
    )
    connections = unique_items(
        [
            label
            for item in root.findall(".//connection")
            if (label := tableau_connection_label(item))
        ]
    )
    fields = unique_items(
        [
            (item.get("caption") or item.get("name", "")).strip("[]")
            for item in root.findall(".//column")
            if item.get("caption") or item.get("name")
        ]
    )

    lines = [
        f"Tableau workbook: {pretty_label(path.stem)}",
        f"Workbook file: {workbook_name}",
        f"Tableau version: {root.get('source-build') or root.get('version') or 'unknown'}",
        f"Worksheets ({len(worksheets)}): {', '.join(worksheets[:12]) or 'n/a'}",
        f"Dashboards ({len(dashboards)}): {', '.join(dashboards[:12]) or 'n/a'}",
        f"Datasources ({len(datasources)}): {', '.join(datasources[:10]) or 'n/a'}",
    ]
    if connections:
        lines.append(f"Connections ({len(connections)}): {', '.join(connections[:8])}")
    if fields:
        lines.append(f"Fields preview ({len(fields)}): {', '.join(fields[:20])}")
    if packaged_assets:
        lines.append(f"Packaged assets ({len(packaged_assets)}): {', '.join(packaged_assets[:8])}")

    return "\n".join(lines), {
        "tableau_extracted": True,
        "tableau_version": root.get("source-build") or root.get("version") or "unknown",
        "worksheets": worksheets[:50],
        "dashboards": dashboards[:50],
        "datasources": datasources[:50],
        "connections": connections[:50],
        "packaged_assets": packaged_assets[:50],
        "suggested_title": fallback_source_title(path),
    }


def extract_image_text(path: Path) -> tuple[str, dict[str, object]]:
    try:
        from PIL import Image
    except ImportError:
        return f"Image asset: {path.name}", {"image_metadata": False}
    with Image.open(path) as image:
        details = {
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
            "format": image.format,
        }
    text = (
        f"Image asset: {path.name}\n"
        f"Dimensions: {details['width']}x{details['height']}\n"
        f"Mode: {details['mode']}\n"
        f"Format: {details['format']}"
    )
    return text, details


def extract_content(path: Path) -> tuple[str, dict[str, object]]:
    suffix = path.suffix.lower()
    metadata: dict[str, object] = {
        "file_size_bytes": path.stat().st_size,
        "source_type": infer_source_type(path),
    }
    if suffix in TEXT_EXTENSIONS:
        return read_text_file(path), metadata
    if suffix in {".csv", ".tsv"}:
        text, extra = extract_csv_text(path)
        metadata.update(extra)
        return text, metadata
    if suffix == ".json":
        text, extra = extract_json_text(path)
        metadata.update(extra)
        return text, metadata
    if suffix == ".pdf":
        text, extra = extract_pdf_text(path)
        metadata.update(extra)
        return text, metadata
    if suffix in DOCUMENT_EXTENSIONS:
        text, extra = extract_docx_text(path)
        metadata.update(extra)
        return text, metadata
    if suffix in PRESENTATION_EXTENSIONS:
        text, extra = extract_presentation_text(path)
        metadata.update(extra)
        return text, metadata
    if suffix in TABLEAU_EXTENSIONS:
        text, extra = extract_tableau_text(path)
        metadata.update(extra)
        return text, metadata
    if suffix in IMAGE_EXTENSIONS:
        text, extra = extract_image_text(path)
        metadata.update(extra)
        return text, metadata
    fallback = normalize_whitespace(read_text_file(path))
    return fallback[:5000], metadata
