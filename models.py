from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(slots=True)
class SourceRecord:
    source_id: str
    title: str
    source_type: str
    category: str
    relative_path: str
    raw_text_path: str
    extension: str
    word_count: int
    char_count: int
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "SourceRecord":
        return cls(
            source_id=str(payload["source_id"]),
            title=str(payload["title"]),
            source_type=str(payload["source_type"]),
            category=str(payload["category"]),
            relative_path=str(payload["relative_path"]),
            raw_text_path=str(payload["raw_text_path"]),
            extension=str(payload["extension"]),
            word_count=int(payload["word_count"]),
            char_count=int(payload["char_count"]),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(slots=True)
class WikiArticle:
    title: str
    slug: str
    source_id: str
    source_type: str
    category: str
    source_path: str
    raw_text_path: str
    summary: str
    evidence: list[str]
    concepts: list[str]
    related_titles: list[str]
    related_slugs: list[str]
    word_count: int
    compiled_at: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "WikiArticle":
        return cls(
            title=str(payload["title"]),
            slug=str(payload["slug"]),
            source_id=str(payload["source_id"]),
            source_type=str(payload["source_type"]),
            category=str(payload["category"]),
            source_path=str(payload["source_path"]),
            raw_text_path=str(payload["raw_text_path"]),
            summary=str(payload["summary"]),
            evidence=list(payload.get("evidence", [])),
            concepts=list(payload.get("concepts", [])),
            related_titles=list(payload.get("related_titles", [])),
            related_slugs=list(payload.get("related_slugs", [])),
            word_count=int(payload["word_count"]),
            compiled_at=str(payload["compiled_at"]),
        )


@dataclass(slots=True)
class SearchHit:
    slug: str
    title: str
    score: float
    excerpt: str


@dataclass(slots=True)
class LintIssue:
    severity: str
    article_slug: str
    title: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class AnswerResult:
    question: str
    answer: str
    evidence: list[str]
    hits: list[SearchHit]
    note_path: str | None = None
