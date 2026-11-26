"""Ephemeral prompt injector that appends `[SENSES]` to the final user turn without mutating history."""

from __future__ import annotations

import copy
from typing import Any

from gpu_chat.proxy.sensory import SensoryContext


def _append_to_content(content: Any, block: str) -> tuple[Any, bool]:
    """Append `block` to either a string or an OpenAI-style multimodal content list."""
    if isinstance(content, str):
        separator = "\n\n" if content.strip() else ""
        return f"{content}{separator}{block}", True

    if isinstance(content, list):
        updated_list = list(content)
        for i in range(len(updated_list) - 1, -1, -1):
            item = updated_list[i]
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                item_copy = dict(item)
                sep = "\n\n" if item_copy["text"].strip() else ""
                item_copy["text"] = f"{item_copy['text']}{sep}{block}"
                updated_list[i] = item_copy
                return updated_list, True

        updated_list.append({"type": "text", "text": block})
        return updated_list, True

    return content, False


def _inject_messages_payload(mutated: dict[str, Any], block: str) -> bool:
    """Handle `/api/chat` and `/v1/chat/completions` payloads containing a `messages` list."""
    messages = mutated.get("messages")
    if not isinstance(messages, list) or not messages:
        return False

    new_messages = [dict(m) if isinstance(m, dict) else m for m in messages]

    for idx in range(len(new_messages) - 1, -1, -1):
        msg = new_messages[idx]
        if isinstance(msg, dict) and msg.get("role") == "user":
            updated_content, ok = _append_to_content(msg.get("content"), block)
            if ok:
                msg["content"] = updated_content
                mutated["messages"] = new_messages
                return True

    return False


def _inject_generate_payload(mutated: dict[str, Any], block: str) -> bool:
    """Handle `/api/generate` payloads containing a `prompt` string."""
    prompt = mutated.get("prompt")
    if not isinstance(prompt, str):
        return False

    sep = "\n\n" if prompt.strip() else ""
    mutated["prompt"] = f"{prompt}{sep}{block}"
    return True


def inject_telemetry_into_payload(
    payload: dict[str, Any],
    endpoint_path: str,
    sensory_by_tag: dict[str, SensoryContext],
) -> tuple[dict[str, Any], bool]:
    """
    Clone incoming chat request JSON and append `[SENSES]` to the final user turn
    when `payload["model"]` matches a registered GPU character tag.

    Returns `(mutated_payload, was_injected)`. Never mutates the input payload or
    stored session state.
    """
    mutated = copy.deepcopy(payload)
    model_name = mutated.get("model")
    if not isinstance(model_name, str) or not model_name.strip():
        return mutated, False

    raw_model = model_name.strip()
    sensory = sensory_by_tag.get(raw_model)
    if sensory is None and raw_model.endswith(":latest"):
        sensory = sensory_by_tag.get(raw_model[: -len(":latest")])
    if sensory is None:
        return mutated, False

    block = sensory.formatted_block
    normalized_path = "/" + endpoint_path.lstrip("/")

    if normalized_path == "/api/generate" and "messages" not in mutated:
        injected = _inject_generate_payload(mutated=mutated, block=block)
        return mutated, injected

    injected = _inject_messages_payload(mutated=mutated, block=block)
    if not injected and "prompt" in mutated:
        injected = _inject_generate_payload(mutated=mutated, block=block)

    return mutated, injected