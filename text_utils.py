from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter


STOPWORDS = {
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "also",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "course",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "vs",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "with",
    "would",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
}

GENERIC_TERMS = {
    "article",
    "articles",
    "best",
    "change",
    "changed",
    "changes",
    "concept",
    "date",
    "dates",
    "file",
    "files",
    "folder",
    "folders",
    "function",
    "functions",
    "goal",
    "impact",
    "latest",
    "metric",
    "note",
    "notes",
    "output",
    "outputs",
    "page",
    "pages",
    "ran",
    "result",
    "results",
    "run",
    "runs",
    "script",
    "scripts",
    "team",
    "teammates",
    "used",
    "using",
    "workflow",
}


TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_'-]{1,}")
LINK_PATTERN = re.compile(r"\[\[([^\]]+)\]\]")


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def slugify(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    lowered = normalized.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    return slug or "note"


def pretty_label(token: str) -> str:
    return normalize_whitespace(token.replace("-", " ").replace("_", " ")).title()


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


def content_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS and not token.isdigit()]


def split_sentences(text: str) -> list[str]:
    cleaned = text.replace("\r", "\n")
    chunks = re.split(r"(?<=[.!?])\s+|\n{2,}|\n(?=[#*\-])", cleaned)
    sentences = [normalize_whitespace(chunk) for chunk in chunks]
    return [sentence for sentence in sentences if sentence]


def clean_sentence(sentence: str) -> str:
    return re.sub(r"^[-*]\s+", "", normalize_whitespace(sentence))


def extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            candidate = stripped.lstrip("#").strip()
            if candidate and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate):
                return candidate
    for line in text.splitlines():
        stripped = normalize_whitespace(line)
        if stripped.startswith(("#", "-", "*")):
            continue
        if 4 <= len(stripped) <= 100 and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", stripped):
            return stripped
    return pretty_label(fallback)


def top_terms(text: str, limit: int = 8, banned: set[str] | None = None) -> list[str]:
    banned = {item.lower() for item in banned or set()}
    counts = Counter(
        token
        for token in content_tokens(text)
        if token not in banned and token not in GENERIC_TERMS and len(token) > 2
    )
    return [term for term, _ in counts.most_common(limit)]


def sentence_score(sentence: str, frequency: Counter[str], query_terms: set[str] | None = None) -> float:
    tokens = content_tokens(sentence)
    if not tokens:
        return 0.0
    unique_tokens = set(tokens)
    score = sum(frequency[token] for token in unique_tokens) / math.sqrt(len(unique_tokens))
    if query_terms:
        score += 3.0 * len(unique_tokens.intersection(query_terms))
    if sentence.startswith(("-", "*")):
        score += 1.0
    return score


def extractive_summary(text: str, sentence_count: int = 4, query: str | None = None) -> list[str]:
    sentences = split_sentences(text)
    if not sentences:
        return []
    frequency = Counter(content_tokens(text))
    query_terms = set(content_tokens(query or ""))
    scored: list[tuple[int, float, str]] = []
    for index, sentence in enumerate(sentences):
        if len(sentence) < 30:
            continue
        scored.append((index, sentence_score(sentence, frequency, query_terms), sentence))
    if not scored:
        return [clean_sentence(sentence) for sentence in sentences[:sentence_count]]
    ranked = sorted(scored, key=lambda item: item[1], reverse=True)[:sentence_count]
    selected = sorted(ranked, key=lambda item: item[0])
    return [clean_sentence(sentence) for _, _, sentence in selected]


def best_excerpt(text: str, query: str | None = None, fallback_chars: int = 220) -> str:
    summary = extractive_summary(text, sentence_count=1, query=query)
    if summary:
        excerpt = summary[0]
        if len(excerpt) <= fallback_chars:
            return excerpt
        return excerpt[:fallback_chars].rstrip() + "..."
    return normalize_whitespace(text)[:fallback_chars]


def jaccard_similarity(left: list[str], right: list[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set or not right_set:
        return 0.0
    return len(left_set.intersection(right_set)) / len(left_set.union(right_set))


def wiki_links_from_text(text: str) -> list[str]:
    targets: list[str] = []
    for match in LINK_PATTERN.finditer(text):
        raw_target = match.group(1).split("|", 1)[0].strip()
        if raw_target:
            targets.append(raw_target)
    return targets
