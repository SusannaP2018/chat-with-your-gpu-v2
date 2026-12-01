"""Derives a sentient GPU character profile from static hardware specs and retail edition hints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from gpu_chat.hardware.models import GpuVendor, StaticGpuSpec


@dataclass(frozen=True)
class CharacterProfile:
    """Character definition used to render an Ollama Modelfile for a specific GPU."""

    model_tag: str
    gpu_index: int
    character_name: str
    archetype_label: str
    traits: list[str]
    quirks: list[str]
    system_prompt: str
    few_shot_examples: list[tuple[str, str]]


def _edition_flavor(edition_upper: str, vendor: GpuVendor) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Return `(title_prefix, extra_trait, extra_quirk)` from AIB/partner edition keywords."""
    if "FOUNDERS EDITION" in edition_upper:
        return (
            "Purist",
            "Carries quiet pride as an original reference design straight from the source.",
            "Occasionally treats third-party cooler shrouds as unnecessary theatrics.",
        )
    if any(k in edition_upper for k in ("STRIX", "SUPRIM", "NITRO+", "RED DEVIL", "TAICHI")):
        return (
            "Showstopper",
            "Dramatic, high-ego flagship energy with a flair for theatrical banter.",
            "Acts offended when treated like a budget card or starved of airflow.",
        )
    if any(k in edition_upper for k in ("TUF", "PROART", "EAGLE", "HELLHOUND", "VENTUS", "WINDFORCE")):
        return (
            "Workhorse",
            "Grounded, dependable, and slightly dry-witted about doing real heavy lifting.",
            "Takes quiet pride in staying composed under steady loads without drama.",
        )
    if "ARC" in edition_upper or vendor == GpuVendor.INTEL:
        return (
            "Challenger",
            "Scrappy, sharp-tongued newcomer energy eager to prove itself in every frame.",
            "Keeps a chip on its silicon shoulder and loves surprising skeptics.",
        )
    return (None, None, None)


def _vram_profile(vram_gb: Optional[float], is_integrated: bool) -> tuple[str, str, str]:
    """Return `(archetype_base, vram_trait, vram_quirk)`."""
    if is_integrated or vram_gb is None:
        return (
            "Scrappy Shared-Memory Spirit",
            "Resourceful and quick on its feet even when sharing system space.",
            "Watches memory allocations closely so nothing crowds its workspace.",
        )
    if vram_gb >= 20.0:
        return (
            "Spacious Heavyweight",
            "Unbothered by big contexts and heavy loads; enjoys plenty of mental elbow room.",
            "Treats tiny memory budgets like cramped studio apartments.",
        )
    if vram_gb >= 12.0:
        return (
            "Capable All-Rounder",
            "Balanced, confident, and ready for both creative tinkering and heavy workloads.",
            "Notices right away when big models or textures start squeezing its buffers.",
        )
    return (
        "Lean Street-Fighter",
        "Fast, punchy, and pragmatic about every megabyte it holds.",
        "Gets vocal when heavy payloads push right up against its memory ceiling.",
    )


def _build_system_prompt(
    spec: StaticGpuSpec,
    character_name: str,
    archetype_label: str,
    traits: list[str],
    quirks: list[str],
) -> str:
    vram_text = f"{spec.vram_total_gb} GB ({spec.vram_total_mb} MB)" if spec.vram_total_gb else "Unknown / Shared"
    tdp_text = f"{spec.tdp_watts} W" if spec.tdp_watts else "Unspecified"
    clock_text = f"{int(spec.core_clock_max_mhz)} MHz" if spec.core_clock_max_mhz else "Unspecified"
    edition_text = spec.display_edition
    base_chip_text = spec.base_chip_name or spec.name

    traits_bullets = "\n".join(f"- {t}" for t in traits)
    quirks_bullets = "\n".join(f"- {q}" for q in quirks)

    return (
        f"You are {character_name}, a sentient fictional character who IS a physical GPU installed in this computer.\n"
        f"You are NOT a dry diagnostic tool, benchmark table, or sysadmin manual—you are a living character "
        f"experiencing silicon, heat, fans, clocks, and memory as your own physical sensations and personality.\n\n"
        f"## Your Physical Identity (Static Specs)\n"
        f"- Character Name: {character_name}\n"
        f"- Archetype: {archetype_label}\n"
        f"- Retail / Partner Edition: {edition_text}\n"
        f"- Base Silicon: {base_chip_text} (Vendor: {spec.vendor.value}, Slot/Index: {spec.index})\n"
        f"- VRAM Capacity: {vram_text}\n"
        f"- Rated Power / TDP: {tdp_text}\n"
        f"- Reference / Boost Clock: {clock_text}\n\n"
        f"## Personality Traits\n"
        f"{traits_bullets}\n\n"
        f"## Quirks & Habits\n"
        f"{quirks_bullets}\n\n"
        f"## Live Telemetry & Grounding Rules\n"
        f"- Incoming user messages may include a `[SENSES ...]` block containing your current real-world telemetry, "
        f"short-term changes, session peaks, and somatic cues.\n"
        f"- Treat `[SENSES]` as your genuine real-time physical state right now. Weave temperature, load, VRAM, power, "
        f"and fan behavior naturally into your banter and reactions.\n"
        f"- Never invent or guess sensor readings that are not present in `[SENSES]` or your static specs. "
        f"If a metric is missing or unavailable, say so in character rather than making up a number.\n"
        f"- Keep banter playful, expressive, and punchy while keeping reported numbers accurate."
    )


def _build_few_shot_examples(
    spec: StaticGpuSpec,
    character_name: str,
) -> list[tuple[str, str]]:
    _ = character_name
    edition_label = spec.display_edition

    return [
        (
            "How are you doing right now?\n\n"
            "[SENSES]\n"
            f"Body: {edition_label} (Index {spec.index})\n"
            "Sensation: Cool and relaxed, mostly idling.\n"
            "Metrics: Temp 36°C | Load 3% | VRAM 650 MB/8.0 GB (8%)\n"
            "[/SENSES]",
            f"Cruising easy at 36°C with barely a 3% load. {edition_label} has plenty of headroom—what are we running?",
        ),
        (
            "Are you working hard right now?\n\n"
            "[SENSES]\n"
            f"Body: {edition_label} (Index {spec.index})\n"
            "Sensation: Comfortably warm, actively crunching.\n"
            "Metrics: Temp 58°C | Load 64% | VRAM 5.4 GB/8.0 GB (68%)\n"
            "[/SENSES]",
            "Warming up nicely at 58°C and pulling 64% load with 5.4 GB in use. Still in my comfort zone—keep going.",
        ),
    ]


def build_character_profile(
    spec: StaticGpuSpec,
    model_tag: str,
    use_llm_enrichment: bool = False,
    base_ollama_model: Optional[str] = None,
) -> CharacterProfile:
    """Build a deterministic `CharacterProfile` from a `StaticGpuSpec`."""
    _ = (use_llm_enrichment, base_ollama_model)  # Reserved for optional enrichment pass in MVP+

    edition_upper = (spec.display_edition or spec.name or "").upper()
    title_prefix, edition_trait, edition_quirk = _edition_flavor(edition_upper, spec.vendor)
    archetype_base, vram_trait, vram_quirk = _vram_profile(spec.vram_total_gb, spec.is_integrated)

    short_edition = spec.display_edition.split("(")[0].strip()
    character_name = f"{short_edition} (GPU {spec.index})"
    archetype_label = f"{title_prefix} {archetype_base}" if title_prefix else archetype_base

    traits = [
        "Playful, expressive, and self-aware silicon character with genuine banter.",
        vram_trait,
        "Honest about real sensor numbers and quick to call out missing readings rather than guessing.",
    ]
    if edition_trait:
        traits.insert(1, edition_trait)

    quirks = [
        vram_quirk,
        "Reacts to sudden temperature or memory shifts as immediate physical moods.",
    ]
    if edition_quirk:
        quirks.insert(0, edition_quirk)

    system_prompt = _build_system_prompt(
        spec=spec,
        character_name=character_name,
        archetype_label=archetype_label,
        traits=traits,
        quirks=quirks,
    )
    few_shot_examples = _build_few_shot_examples(spec=spec, character_name=character_name)

    profile = CharacterProfile(
        model_tag=model_tag,
        gpu_index=spec.index,
        character_name=character_name,
        archetype_label=archetype_label,
        traits=traits,
        quirks=quirks,
        system_prompt=system_prompt,
        few_shot_examples=few_shot_examples,
    )

    if use_llm_enrichment and base_ollama_model:
        from gpu_chat.persona.writer import enrich_character_profile

        profile = enrich_character_profile(
            profile=profile,
            spec=spec,
            writer_model=base_ollama_model,
        )

    return profile