from __future__ import annotations

import json
from pathlib import Path

from living_knowledge_pipeline.config import WorkspaceConfig, ensure_workspace
from living_knowledge_pipeline.extractors import extract_content, infer_category, infer_source_type
from living_knowledge_pipeline.models import SourceRecord
from living_knowledge_pipeline.text_utils import extract_title, slugify, tokenize


def should_skip(path: Path, config: WorkspaceConfig) -> bool:
    resolved = path.resolve()
    if config.workspace_root.resolve() == resolved or config.workspace_root.resolve() in resolved.parents:
        return True
    lowered_parts = {part.lower() for part in resolved.parts}
    return any(pattern.lower() in lowered_parts for pattern in config.exclude_patterns)


def iter_source_files(config: WorkspaceConfig, source_overrides: list[str] | None = None) -> list[Path]:
    source_values = source_overrides or config.source_paths
    files: list[Path] = []
    seen: set[Path] = set()
    for value in source_values:
        candidate = (config.base_dir / value).resolve()
        if not candidate.exists():
            continue
        if candidate.is_file():
            if not should_skip(candidate, config) and candidate.resolve() not in seen:
                files.append(candidate)
                seen.add(candidate.resolve())
            continue
        for path in sorted(candidate.rglob("*")):
            if not path.is_file():
                continue
            if should_skip(path, config):
                continue
            if path.suffix.lower() not in config.include_extensions:
                continue
            if path.resolve() not in seen:
                files.append(path)
                seen.add(path.resolve())
    return sorted(files)


def write_catalog(config: WorkspaceConfig, records: list[SourceRecord]) -> None:
    lines = [
        f"# {config.project_name} Raw Catalog",
        "",
        f"- Sources ingested: {len(records)}",
        "",
        "| Title | Type | Category | Words | Path |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for record in records:
        lines.append(
            f"| {record.title} | {record.source_type} | {record.category} | "
            f"{record.word_count} | `{record.relative_path}` |"
        )
    (config.raw_dir / "catalog.md").write_text("\n".join(lines), encoding="utf-8")


def ingest_sources(config: WorkspaceConfig, source_overrides: list[str] | None = None) -> list[SourceRecord]:
    ensure_workspace(config)
    records: list[SourceRecord] = []
    for path in iter_source_files(config, source_overrides):
        relative_path = config.relative_display(path)
        normalized_path = str(path.resolve()).replace("\\", "/")
        content, metadata = extract_content(path)
        title_hint = str(metadata.get("suggested_title", "")).strip()
        title = title_hint or extract_title(content, path.stem)
        source_id = slugify(relative_path)
        raw_text_path = config.source_docs_dir / f"{source_id}.txt"
        raw_text_path.write_text(content.strip() + "\n", encoding="utf-8")
        tokens = tokenize(content)
        source_type = infer_source_type(path)
        category = (
            config.category_overrides.get(normalized_path)
            or config.category_overrides.get(relative_path)
            or infer_category(relative_path, source_type)
        )
        record = SourceRecord(
            source_id=source_id,
            title=title,
            source_type=source_type,
            category=category,
            relative_path=relative_path,
            raw_text_path=config.relative_display(raw_text_path),
            extension=path.suffix.lower(),
            word_count=len(tokens),
            char_count=len(content),
            metadata=metadata,
        )
        records.append(record)
    manifest_path = config.raw_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps([record.to_dict() for record in records], indent=2),
        encoding="utf-8",
    )
    write_catalog(config, records)
    return records


def load_manifest(config: WorkspaceConfig) -> list[SourceRecord]:
    payload = json.loads((config.raw_dir / "manifest.json").read_text(encoding="utf-8"))
    return [SourceRecord.from_dict(item) for item in payload]
