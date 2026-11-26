"""Translates live GPU telemetry, short-window deltas, and session peaks into somatic character cues."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from gpu_chat.hardware.models import GpuSessionState, TelemetryDelta, TelemetrySnapshot


@dataclass(frozen=True)
class SensoryContext:
    """Compact telemetry + somatic representation injected into the final user turn."""

    gpu_index: int
    model_tag: str
    somatic_summary: str
    event_cues: list[str]
    metrics_line: str
    formatted_block: str


def _format_mb_or_gb(mb_val: Optional[float]) -> Optional[str]:
    if mb_val is None or mb_val < 0:
        return None
    if mb_val >= 1024.0:
        return f"{mb_val / 1024.0:.1f} GB"
    return f"{int(round(mb_val))} MB"


def _build_somatic_summary(snapshot: TelemetrySnapshot) -> str:
    """Turn current numbers into short physical sensations for the GPU character."""
    cues: list[str] = []

    temp = snapshot.temp_c if snapshot.temp_c is not None else snapshot.hotspot_c
    if temp is not None:
        if temp >= 85.0:
            cues.append("scorching hot and sweating hard")
        elif temp >= 72.0:
            cues.append("warm and working up a sweat")
        elif temp >= 55.0:
            cues.append("comfortably warm")
        else:
            cues.append("cool and relaxed")

    load = snapshot.load_pct
    if load is not None:
        if load >= 85.0:
            cues.append("cores pushed near full throttle")
        elif load >= 45.0:
            cues.append("actively crunching")
        elif load >= 10.0:
            cues.append("lightly humming")
        else:
            cues.append("mostly idling")

    vram_pct = snapshot.vram_usage_pct
    if vram_pct is not None:
        if vram_pct >= 90.0:
            cues.append("memory packed tight")
        elif vram_pct >= 70.0:
            cues.append("memory well-filled")
        elif vram_pct <= 15.0:
            cues.append("plenty of mental elbow room")

    if not cues:
        return "sensors quiet; existing calmly in silicon"

    # Keep to two concise clauses so the LLM gets immediate mood cues without bloat.
    summary = ", ".join(cues[:2])
    return summary[0].upper() + summary[1:]


def _build_event_cues(snapshot: TelemetrySnapshot, delta: TelemetryDelta) -> list[str]:
    """Detect notable short-window shifts or active self-inference."""
    events: list[str] = []

    if abs(delta.temp_delta_c) >= 6.0:
        direction = "spiked" if delta.temp_delta_c > 0 else "dropped"
        sign = "+" if delta.temp_delta_c > 0 else ""
        events.append(f"Temp {direction} {sign}{delta.temp_delta_c:.1f}°C in ~{delta.window_seconds:.0f}s")

    if abs(delta.load_delta_pct) >= 25.0:
        direction = "jumped" if delta.load_delta_pct > 0 else "eased"
        sign = "+" if delta.load_delta_pct > 0 else ""
        events.append(f"Load {direction} {sign}{delta.load_delta_pct:.0f}% in ~{delta.window_seconds:.0f}s")

    if abs(delta.vram_delta_mb) >= 1024.0:
        gb = delta.vram_delta_mb / 1024.0
        direction = "loaded" if gb > 0 else "freed"
        sign = "+" if gb > 0 else ""
        events.append(f"VRAM {direction} {sign}{gb:.1f} GB in ~{delta.window_seconds:.0f}s")

    if snapshot.ollama_using_gpu:
        events.append("Ollama is actively using this GPU right now")

    return events


def _build_metrics_line(snapshot: TelemetrySnapshot, session_state: GpuSessionState) -> str:
    parts: list[str] = []

    if snapshot.temp_c is not None:
        temp_str = f"{snapshot.temp_c:.0f}°C"
        if snapshot.hotspot_c is not None:
            temp_str += f" (Hotspot {snapshot.hotspot_c:.0f}°C)"
        parts.append(f"Temp {temp_str}")
    elif snapshot.hotspot_c is not None:
        parts.append(f"Hotspot {snapshot.hotspot_c:.0f}°C")

    if snapshot.load_pct is not None:
        parts.append(f"Load {snapshot.load_pct:.0f}%")

    used_str = _format_mb_or_gb(snapshot.vram_used_mb)
    total_str = _format_mb_or_gb(
        snapshot.vram_total_mb
        if snapshot.vram_total_mb is not None
        else (float(session_state.spec.vram_total_mb) if session_state.spec.vram_total_mb else None)
    )
    if used_str and total_str:
        pct_part = f" ({snapshot.vram_usage_pct:.0f}%)" if snapshot.vram_usage_pct is not None else ""
        parts.append(f"VRAM {used_str}/{total_str}{pct_part}")
    elif used_str:
        parts.append(f"VRAM {used_str}")
    elif total_str:
        parts.append(f"VRAM Total {total_str}")

    if snapshot.power_watts is not None:
        if session_state.spec.tdp_watts:
            parts.append(f"Power {snapshot.power_watts:.0f}W/{session_state.spec.tdp_watts:.0f}W")
        else:
            parts.append(f"Power {snapshot.power_watts:.0f}W")

    if snapshot.fan_pct is not None:
        if snapshot.fan_rpm is not None:
            parts.append(f"Fan {snapshot.fan_pct:.0f}% ({snapshot.fan_rpm} RPM)")
        else:
            parts.append(f"Fan {snapshot.fan_pct:.0f}%")
    elif snapshot.fan_rpm is not None:
        parts.append(f"Fan {snapshot.fan_rpm} RPM")

    if snapshot.core_clock_mhz is not None:
        parts.append(f"Core {snapshot.core_clock_mhz:.0f} MHz")

    if not parts:
        return "Metrics unavailable from current provider"
    return " | ".join(parts)


def _build_peaks_line(session_state: GpuSessionState) -> Optional[str]:
    peaks: list[str] = []
    if session_state.peak_temp_c is not None:
        peaks.append(f"Peak Temp {session_state.peak_temp_c:.0f}°C")
    peak_vram = _format_mb_or_gb(session_state.peak_vram_mb)
    if peak_vram:
        peaks.append(f"Peak VRAM {peak_vram}")
    if session_state.peak_power_watts is not None:
        peaks.append(f"Peak Power {session_state.peak_power_watts:.0f}W")
    if not peaks:
        return None
    return "Session Peaks: " + " | ".join(peaks)


def build_sensory_context(
    snapshot: TelemetrySnapshot,
    delta: TelemetryDelta,
    session_state: GpuSessionState,
) -> SensoryContext:
    """Convert live telemetry, deltas, and session peaks into a compact `[SENSES]` block."""
    body_name = session_state.spec.display_edition
    somatic_summary = _build_somatic_summary(snapshot)
    event_cues = _build_event_cues(snapshot=snapshot, delta=delta)
    metrics_line = _build_metrics_line(snapshot=snapshot, session_state=session_state)
    peaks_line = _build_peaks_line(session_state=session_state)

    ts_str = snapshot.timestamp.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"[SENSES | {ts_str}]",
        f"Body: {body_name} (Index {snapshot.gpu_index})",
        f"Sensation: {somatic_summary}.",
        f"Metrics: {metrics_line}",
    ]

    if event_cues:
        lines.append("Events: " + "; ".join(event_cues))

    if peaks_line:
        lines.append(peaks_line)

    if snapshot.top_process_name:
        proc_vram = _format_mb_or_gb(snapshot.top_process_vram_mb)
        proc_suffix = f" ({proc_vram})" if proc_vram else ""
        lines.append(f"Top Process: {snapshot.top_process_name}{proc_suffix}")

    lines.append("[/SENSES]")
    formatted_block = "\n".join(lines)

    return SensoryContext(
        gpu_index=snapshot.gpu_index,
        model_tag=session_state.model_tag,
        somatic_summary=somatic_summary,
        event_cues=event_cues,
        metrics_line=metrics_line,
        formatted_block=formatted_block,
    )