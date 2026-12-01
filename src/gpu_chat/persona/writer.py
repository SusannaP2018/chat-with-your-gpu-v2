"""Optional setup-time LLM pass that enriches a GPU's CharacterProfile voice and quirks."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any, Optional

import httpx

from gpu_chat.config import CONFIG
from gpu_chat.hardware.models import StaticGpuSpec
from gpu_chat.persona.quirks import CharacterProfile

logger = logging.getLogger(__name__)

_WRITER_SYSTEM_PROMPT = """You are a creative character writer designing a sentient fictional GPU persona.
Given the GPU's exact hardware specs and baseline profile, enrich its personality with vivid, playful,
edition-aware character traits, quirks, and a short character voice note.

Rules:
- Stay faithful to the exact hardware specs provided (do NOT invent fake VRAM sizes, clocks, or coolers).
- Keep the tone expressive, witty, and grounded—not a dry sysadmin manual and not generic sci-fi filler.
- Return ONLY valid JSON with this exact schema:
{
  "archetype_label": "short 2-4 word title",
  "voice_summary": "2-3 sentences describing speech style, attitude, and relationship with heat/load/memory",
  "traits": ["trait 1", "trait 2", "trait 3"],
  "quirks": ["quirk 1", "quirk 2", "quirk 3"]
}
"""


def _extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    """Extract and parse a JSON object from model output, tolerating Markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None

    return parsed if isinstance(parsed, dict) else None


def _clean_string_list(value: Any, fallback: list[str], max_items: int = 4) -> list[str]:
    if not isinstance(value, list):
        return fallback
    cleaned = [str(item).strip() for item in value if isinstance(item, str) and item.strip()]
    return cleaned[:max_items] if cleaned else fallback


def _rebuild_enriched_system_prompt(
    base_system_prompt: str,
    archetype_label: str,
    voice_summary: str,
    traits: list[str],
    quirks: list[str],
) -> str:
    """Inject enriched voice, traits, and quirks while keeping static specs and `[SENSES]` rules intact."""
    specs_section = ""
    rules_section = ""

    if "## Your Physical Identity (Static Specs)" in base_system_prompt:
        after_identity = base_system_prompt.split("## Your Physical Identity (Static Specs)", 1)[1]
        if "## Personality Traits" in after_identity:
            specs_body = after_identity.split("## Personality Traits", 1)[0].strip()
            updated_lines: list[str] = []
            for line in specs_body.splitlines():
                if line.startswith("- Archetype:"):
                    updated_lines.append(f"- Archetype: {archetype_label}")
                else:
                    updated_lines.append(line)
            specs_section = "## Your Physical Identity (Static Specs)\n" + "\n".join(updated_lines)

    if "## Live Telemetry & Grounding Rules" in base_system_prompt:
        rules_section = "## Live Telemetry & Grounding Rules\n" + base_system_prompt.split(
            "## Live Telemetry & Grounding Rules", 1
        )[1].strip()

    header = base_system_prompt.split("## Your Physical Identity (Static Specs)", 1)[0].strip()
    traits_bullets = "\n".join(f"- {t}" for t in traits)
    quirks_bullets = "\n".join(f"- {q}" for q in quirks)

    sections = [header]
    if specs_section:
        sections.append(specs_section)
    if voice_summary:
        sections.append(f"## Voice & Demeanor\n{voice_summary.strip()}")
    sections.append(f"## Personality Traits\n{traits_bullets}")
    sections.append(f"## Quirks & Habits\n{quirks_bullets}")
    if rules_section:
        sections.append(rules_section)

    return "\n\n".join(sections)


def enrich_character_profile(
    profile: CharacterProfile,
    spec: StaticGpuSpec,
    writer_model: str,
    ollama_host: str = CONFIG.ollama_upstream_url,
    timeout_sec: float = 45.0,
) -> CharacterProfile:
    """
    Call a local Ollama model during setup to enrich a `CharacterProfile`.

    Falls back to the input deterministic `profile` if the call or JSON parse fails.
    """
    if not writer_model or not writer_model.strip():
        return profile

    prompt_payload = {
        "character_name": profile.character_name,
        "edition": spec.display_edition,
        "base_chip": spec.base_chip_name or spec.name,
        "vendor": spec.vendor.value,
        "vram_gb": spec.vram_total_gb,
        "tdp_watts": spec.tdp_watts,
        "is_integrated": spec.is_integrated,
        "baseline_archetype": profile.archetype_label,
        "baseline_traits": profile.traits,
        "baseline_quirks": profile.quirks,
    }

    url = f"{ollama_host.rstrip('/')}/api/chat"
    request_body = {
        "model": writer_model.strip(),
        "messages": [
            {"role": "system", "content": _WRITER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(prompt_payload, indent=2)},
        ],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.85},
    }

    try:
        with httpx.Client(timeout=timeout_sec) as client:
            resp = client.post(url, json=request_body)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        logger.warning("LLM character writer skipped (%s); keeping deterministic profile.", exc)
        return profile

    raw_content = ""
    if isinstance(data, dict):
        msg = data.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            raw_content = msg["content"]

    parsed = _extract_json_object(raw_content)
    if parsed is None:
        logger.warning("LLM character writer returned non-JSON output; keeping deterministic profile.")
        return profile

    archetype_label = str(parsed.get("archetype_label") or profile.archetype_label).strip()
    voice_summary = str(parsed.get("voice_summary") or "").strip()
    traits = _clean_string_list(parsed.get("traits"), fallback=profile.traits)
    quirks = _clean_string_list(parsed.get("quirks"), fallback=profile.quirks)

    # Always preserve the core sensor-honesty guardrail at the end of traits.
    honesty_rule = "Honest about real sensor numbers and quick to call out missing readings rather than guessing."
    if not any("sensor" in t.lower() or "guessing" in t.lower() for t in traits):
        traits.append(honesty_rule)

    enriched_system_prompt = _rebuild_enriched_system_prompt(
        base_system_prompt=profile.system_prompt,
        archetype_label=archetype_label,
        voice_summary=voice_summary,
        traits=traits,
        quirks=quirks,
    )

    return replace(
        profile,
        archetype_label=archetype_label,
        traits=traits,
        quirks=quirks,
        system_prompt=enriched_system_prompt,
    )