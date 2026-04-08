from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from typing import Any
from urllib import error, request

from living_knowledge_pipeline.config import WorkspaceConfig


@dataclass(slots=True)
class LLMStatus:
    configured: bool
    backend: str
    provider: str
    api_key_env_var: str
    api_key_present: bool
    sdk_installed: bool
    compile_model: str
    qa_model: str


def sdk_installed() -> bool:
    return importlib.util.find_spec("openai") is not None


def api_key(config: WorkspaceConfig) -> str | None:
    return os.getenv(config.llm_api_key_env_var)


def llm_status(config: WorkspaceConfig) -> LLMStatus:
    provider = config.llm_provider.lower()
    key_present = bool(api_key(config))
    sdk_present = sdk_installed()
    configured = config.llm_enabled and provider == "openai" and key_present
    if not config.llm_enabled:
        backend = "disabled"
    elif provider != "openai":
        backend = "unsupported"
    elif not key_present:
        backend = "local_fallback"
    elif sdk_present:
        backend = "openai_sdk"
    else:
        backend = "openai_http"
    return LLMStatus(
        configured=configured,
        backend=backend,
        provider=provider,
        api_key_env_var=config.llm_api_key_env_var,
        api_key_present=key_present,
        sdk_installed=sdk_present,
        compile_model=config.llm_compile_model,
        qa_model=config.llm_qa_model,
    )


def trim_for_context(text: str, max_chars: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    head = max_chars * 3 // 4
    tail = max_chars - head - len("\n\n[...truncated...]\n\n")
    return cleaned[:head].rstrip() + "\n\n[...truncated...]\n\n" + cleaned[-tail:].lstrip()


def extract_output_text(payload: Any) -> str:
    if isinstance(payload, dict):
        if isinstance(payload.get("output_text"), str) and payload["output_text"].strip():
            return payload["output_text"].strip()
        chunks: list[str] = []
        for item in payload.get("output", []):
            if not isinstance(item, dict):
                continue
            for content in item.get("content", []):
                if not isinstance(content, dict):
                    continue
                text = content.get("text")
                if isinstance(text, str):
                    chunks.append(text)
                elif isinstance(text, dict) and isinstance(text.get("value"), str):
                    chunks.append(text["value"])
                elif isinstance(content.get("output_text"), str):
                    chunks.append(content["output_text"])
        return "\n".join(chunk.strip() for chunk in chunks if chunk and chunk.strip()).strip()
    return ""


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Model response did not contain a JSON object.")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Model response JSON was not an object.")
    return parsed


def call_openai(
    *,
    config: WorkspaceConfig,
    model: str,
    instructions: str,
    prompt: str,
    reasoning_effort: str,
    verbosity: str,
) -> str:
    key = api_key(config)
    if not key:
        raise RuntimeError(f"Missing {config.llm_api_key_env_var}.")
    payload: dict[str, Any] = {
        "model": model,
        "instructions": instructions,
        "input": prompt,
        "store": config.llm_store,
        "text": {"verbosity": verbosity},
        "reasoning": {"effort": reasoning_effort},
    }
    if sdk_installed():
        from openai import OpenAI

        client = OpenAI(api_key=key, base_url=config.llm_base_url)
        response = client.responses.create(**payload)
        output_text = getattr(response, "output_text", None)
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()
        dumped = response.model_dump() if hasattr(response, "model_dump") else {}
        extracted = extract_output_text(dumped)
        if extracted:
            return extracted
        raise RuntimeError("Responses API returned no text.")
    body = json.dumps(payload).encode("utf-8")
    endpoint = config.llm_base_url.rstrip("/") + "/responses"
    req = request.Request(
        endpoint,
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=config.llm_timeout_seconds) as response:
            response_payload = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"OpenAI API request failed: {exc.code} {detail}") from exc
    extracted = extract_output_text(response_payload)
    if extracted:
        return extracted
    raise RuntimeError("Responses API returned no text.")


def llm_ready(config: WorkspaceConfig) -> bool:
    return llm_status(config).configured


def live_doctor_check(config: WorkspaceConfig) -> str:
    output = call_openai(
        config=config,
        model=config.llm_qa_model,
        instructions="Reply with a short JSON object only.",
        prompt='Return {"status":"ok","provider":"openai"}',
        reasoning_effort=config.llm_qa_reasoning_effort,
        verbosity="low",
    )
    parsed = parse_json_object(output)
    return str(parsed.get("status", "unknown"))
