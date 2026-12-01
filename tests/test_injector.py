"""Unit tests for `gpu_chat.proxy.injector`."""

from __future__ import annotations

import copy
from typing import Any

from gpu_chat.proxy.injector import inject_telemetry_into_payload
from gpu_chat.proxy.sensory import SensoryContext


def _make_sensory(model_tag: str = "gpu-0-asus-rtx-3070-8-gb-noctua") -> SensoryContext:
    block = (
        "[SENSES | 2026-12-01 02:00:00]\n"
        "Body: Asus RTX 3070 8 GB Noctua (Index 0)\n"
        "Sensation: Cool and relaxed, mostly idling.\n"
        "Metrics: Temp 42°C | Load 14% | VRAM 1.5 GB/8.0 GB (19%)\n"
        "[/SENSES]"
    )
    return SensoryContext(
        gpu_index=0,
        model_tag=model_tag,
        somatic_summary="Cool and relaxed, mostly idling",
        event_cues=[],
        metrics_line="Temp 42°C | Load 14% | VRAM 1.5 GB/8.0 GB (19%)",
        formatted_block=block,
    )


def test_injects_into_final_user_message_without_mutating_input() -> None:
    sensory = _make_sensory()
    original: dict[str, Any] = {
        "model": sensory.model_tag,
        "messages": [
            {"role": "system", "content": "System instructions"},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "How do you feel right now?"},
        ],
    }
    snapshot_before = copy.deepcopy(original)

    mutated, injected = inject_telemetry_into_payload(
        payload=original,
        endpoint_path="/api/chat",
        sensory_by_tag={sensory.model_tag: sensory},
    )

    assert injected is True
    assert original == snapshot_before
    assert mutated["messages"][1]["content"] == "First question"
    assert mutated["messages"][3]["content"].startswith("How do you feel right now?\n\n[SENSES |")
    assert mutated["messages"][3]["content"].endswith("[/SENSES]")


def test_matches_latest_tag_suffix() -> None:
    sensory = _make_sensory()
    payload: dict[str, Any] = {
        "model": f"{sensory.model_tag}:latest",
        "messages": [{"role": "user", "content": "Status check"}],
    }
    mutated, injected = inject_telemetry_into_payload(
        payload=payload,
        endpoint_path="/api/chat",
        sensory_by_tag={sensory.model_tag: sensory},
    )

    assert injected is True
    assert "[/SENSES]" in mutated["messages"][0]["content"]


def test_injects_into_generate_prompt() -> None:
    sensory = _make_sensory()
    payload: dict[str, Any] = {
        "model": sensory.model_tag,
        "prompt": "Tell me about your fan curve.",
    }
    mutated, injected = inject_telemetry_into_payload(
        payload=payload,
        endpoint_path="/api/generate",
        sensory_by_tag={sensory.model_tag: sensory},
    )

    assert injected is True
    assert mutated["prompt"].startswith("Tell me about your fan curve.\n\n[SENSES |")
    assert mutated["prompt"].endswith("[/SENSES]")


def test_injects_into_multimodal_openai_content_list() -> None:
    sensory = _make_sensory()
    payload: dict[str, Any] = {
        "model": sensory.model_tag,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this frame"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                ],
            }
        ],
    }
    mutated, injected = inject_telemetry_into_payload(
        payload=payload,
        endpoint_path="/v1/chat/completions",
        sensory_by_tag={sensory.model_tag: sensory},
    )

    assert injected is True
    text_part = mutated["messages"][0]["content"][0]["text"]
    assert text_part.startswith("Inspect this frame\n\n[SENSES |")
    assert text_part.endswith("[/SENSES]")


def test_skips_unregistered_model() -> None:
    sensory = _make_sensory()
    payload: dict[str, Any] = {
        "model": "llama3.1:8b",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    mutated, injected = inject_telemetry_into_payload(
        payload=payload,
        endpoint_path="/api/chat",
        sensory_by_tag={sensory.model_tag: sensory},
    )

    assert injected is False
    assert mutated == payload