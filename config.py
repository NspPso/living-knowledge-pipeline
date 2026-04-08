from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib


DEFAULT_CONFIG = """[project]
name = "Living Knowledge Base"
workspace_root = "knowledge_base"

[sources]
paths = [
  "docs",
  "program.md",
  "edm_case_study/README.md",
  "edm_case_study/docs",
  "edm_case_study/slides/speaker_notes.md",
  "spotify_hit_project/README.md",
  "spotify_hit_project/artifacts/workflow_summary.md",
  "outputs/run_summary.md",
  "outputs/team_comparison_brief.md",
]
include_extensions = [".md", ".txt", ".pdf", ".docx", ".pptx", ".png", ".jpg", ".jpeg", ".csv", ".json", ".py", ".r", ".twb", ".twbx"]
exclude_patterns = [".git", "__pycache__", ".autoagent", "agent_output", "autoagent_upstream", "knowledge_base"]

[compile]
summary_sentences = 4
evidence_sentences = 5
max_concepts = 8
max_related_links = 4

[llm]
provider = "openai"
enabled = true
api_key_env_var = "OPENAI_API_KEY"
base_url = "https://api.openai.com/v1"
store = false
compile_with_llm = true
qa_with_llm = true
compile_model = "gpt-5.4-mini"
qa_model = "gpt-5.4"
compile_reasoning_effort = "none"
qa_reasoning_effort = "low"
compile_verbosity = "low"
qa_verbosity = "medium"
max_source_chars = 24000
max_context_chars = 18000
timeout_seconds = 90

[outputs]
chart_top_n = 10
"""


@dataclass(slots=True)
class WorkspaceConfig:
    base_dir: Path
    config_path: Path
    project_name: str
    workspace_root: Path
    source_paths: list[str]
    category_overrides: dict[str, str]
    include_extensions: list[str]
    exclude_patterns: list[str]
    summary_sentences: int
    evidence_sentences: int
    max_concepts: int
    max_related_links: int
    llm_provider: str
    llm_enabled: bool
    llm_api_key_env_var: str
    llm_base_url: str
    llm_store: bool
    llm_compile_enabled: bool
    llm_qa_enabled: bool
    llm_compile_model: str
    llm_qa_model: str
    llm_compile_reasoning_effort: str
    llm_qa_reasoning_effort: str
    llm_compile_verbosity: str
    llm_qa_verbosity: str
    llm_max_source_chars: int
    llm_max_context_chars: int
    llm_timeout_seconds: int
    chart_top_n: int

    @property
    def raw_dir(self) -> Path:
        return self.workspace_root / "raw"

    @property
    def source_docs_dir(self) -> Path:
        return self.raw_dir / "source_docs"

    @property
    def wiki_dir(self) -> Path:
        return self.workspace_root / "wiki"

    @property
    def schema_path(self) -> Path:
        return self.workspace_root / "AGENTS.md"

    @property
    def index_path(self) -> Path:
        return self.workspace_root / "index.md"

    @property
    def log_path(self) -> Path:
        return self.workspace_root / "log.md"

    @property
    def wiki_articles_dir(self) -> Path:
        return self.wiki_dir / "articles"

    @property
    def wiki_categories_dir(self) -> Path:
        return self.wiki_dir / "categories"

    @property
    def wiki_concepts_dir(self) -> Path:
        return self.wiki_dir / "concepts"

    @property
    def wiki_answers_dir(self) -> Path:
        return self.wiki_dir / "answers"

    @property
    def indexes_dir(self) -> Path:
        return self.workspace_root / "indexes"

    @property
    def reports_dir(self) -> Path:
        return self.workspace_root / "reports"

    @property
    def outputs_dir(self) -> Path:
        return self.workspace_root / "outputs"

    def relative_display(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.base_dir.resolve())).replace("\\", "/")
        except ValueError:
            return str(path.resolve()).replace("\\", "/")

    def workspace_relative_display(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.workspace_root.resolve())).replace("\\", "/")
        except ValueError:
            return self.relative_display(path)


def write_default_config(config_path: Path) -> None:
    config_path.write_text(DEFAULT_CONFIG, encoding="utf-8")


def load_config(config_path: Path) -> WorkspaceConfig:
    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    project = payload["project"]
    sources = payload["sources"]
    compile_settings = payload["compile"]
    llm = payload.get("llm", {})
    outputs = payload["outputs"]
    base_dir = config_path.resolve().parent
    workspace_root = (base_dir / project["workspace_root"]).resolve()
    return WorkspaceConfig(
        base_dir=base_dir,
        config_path=config_path.resolve(),
        project_name=str(project["name"]),
        workspace_root=workspace_root,
        source_paths=[str(item) for item in sources["paths"]],
        category_overrides={
            str(key).replace("\\", "/"): str(value)
            for key, value in dict(sources.get("category_overrides", {})).items()
        },
        include_extensions=[str(item).lower() for item in sources["include_extensions"]],
        exclude_patterns=[str(item) for item in sources["exclude_patterns"]],
        summary_sentences=int(compile_settings["summary_sentences"]),
        evidence_sentences=int(compile_settings["evidence_sentences"]),
        max_concepts=int(compile_settings["max_concepts"]),
        max_related_links=int(compile_settings["max_related_links"]),
        llm_provider=str(llm.get("provider", "openai")),
        llm_enabled=bool(llm.get("enabled", True)),
        llm_api_key_env_var=str(llm.get("api_key_env_var", "OPENAI_API_KEY")),
        llm_base_url=str(llm.get("base_url", "https://api.openai.com/v1")),
        llm_store=bool(llm.get("store", False)),
        llm_compile_enabled=bool(llm.get("compile_with_llm", True)),
        llm_qa_enabled=bool(llm.get("qa_with_llm", True)),
        llm_compile_model=str(llm.get("compile_model", "gpt-5.4-mini")),
        llm_qa_model=str(llm.get("qa_model", "gpt-5.4")),
        llm_compile_reasoning_effort=str(llm.get("compile_reasoning_effort", "none")),
        llm_qa_reasoning_effort=str(llm.get("qa_reasoning_effort", "low")),
        llm_compile_verbosity=str(llm.get("compile_verbosity", "low")),
        llm_qa_verbosity=str(llm.get("qa_verbosity", "medium")),
        llm_max_source_chars=int(llm.get("max_source_chars", 24000)),
        llm_max_context_chars=int(llm.get("max_context_chars", 18000)),
        llm_timeout_seconds=int(llm.get("timeout_seconds", 90)),
        chart_top_n=int(outputs["chart_top_n"]),
    )


def ensure_workspace(config: WorkspaceConfig) -> None:
    for path in [
        config.workspace_root,
        config.source_docs_dir,
        config.wiki_articles_dir,
        config.wiki_categories_dir,
        config.wiki_concepts_dir,
        config.wiki_answers_dir,
        config.indexes_dir,
        config.reports_dir,
        config.outputs_dir / "articles",
        config.outputs_dir / "slides",
        config.outputs_dir / "charts",
    ]:
        path.mkdir(parents=True, exist_ok=True)
