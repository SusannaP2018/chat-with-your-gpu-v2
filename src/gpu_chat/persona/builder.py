"""Renders Ollama Modelfiles from `CharacterProfile` objects and registers models via Ollama API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional
from venv import logger

import httpx
from jinja2 import Environment, FileSystemLoader, select_autoescape

from gpu_chat.config import CONFIG
from gpu_chat.persona.quirks import CharacterProfile

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _create_jinja_env(templates_dir: Path = TEMPLATES_DIR) -> Environment:
    return Environment(
        loader=FileSystemLoader(str(templates_dir)),
        autoescape=select_autoescape(enabled_extensions=(), default_for_string=False),
        keep_trailing_newline=True,
    )


def render_modelfile(
    profile: CharacterProfile,
    base_model: str,
    temperature: float = 0.75,
    templates_dir: Path = TEMPLATES_DIR,
) -> str:
    """Render an Ollama `Modelfile` string for a character profile."""
    if not base_model or not base_model.strip():
        raise ValueError("base_model must be a non-empty Ollama model tag.")

    env = _create_jinja_env(templates_dir=templates_dir)
    template = env.get_template("modelfile.j2")
    return template.render(
        base_model=base_model.strip(),
        temperature=temperature,
        system_prompt=profile.system_prompt,
        few_shot_examples=profile.few_shot_examples,
    )


def create_ollama_character_model(
    profile: CharacterProfile,
    base_model: str,
    ollama_host: str = CONFIG.ollama_upstream_url,
    temperature: float = 0.75,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Register a custom character model in Ollama via `/api/create` using structured fields."""
    if not base_model or not base_model.strip():
        raise ValueError("base_model must be a non-empty Ollama model tag.")

    messages: list[dict[str, str]] = []
    for user_msg, assistant_msg in profile.few_shot_examples:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})

    url = f"{ollama_host.rstrip('/')}/api/create"
    payload: dict[str, Any] = {
        "model": profile.model_tag,
        "from": base_model.strip(),
        "system": profile.system_prompt,
        "parameters": {
            "temperature": temperature,
        },
        "stream": False,
    }
    if messages:
        payload["messages"] = messages

    with httpx.Client(timeout=timeout_sec) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()

    try:
        data = response.json()
    except json.JSONDecodeError:
        data = {"raw_text": response.text}

    return {
        "model": profile.model_tag,
        "base_model": base_model,
        "character_name": profile.character_name,
        "ollama_response": data,
    }


def make_model_tag(gpu_index: int, gpu_name: str, prefix: str = "gpu") -> str:
    """Build a clean, lowercase Ollama-safe tag such as `gpu-0-rtx-4090`."""
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in (gpu_name or ""))
    slug = "-".join(part for part in cleaned.split("-") if part)[:32] or "card"
    return f"{prefix}-{gpu_index}-{slug}"


def write_modelfile_preview(profile: CharacterProfile, base_model: str, out_path: Path) -> Path:
    """Write a rendered Modelfile to disk for inspection or debugging."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    content = render_modelfile(profile=profile, base_model=base_model)
    out_path.write_text(content, encoding="utf-8")
    return out_path