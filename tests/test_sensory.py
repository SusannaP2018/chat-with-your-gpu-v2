"""Unit tests for `gpu_chat.proxy.sensory`."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from gpu_chat.hardware.models import GpuSessionState, StaticGpuSpec, TelemetryDelta, TelemetrySnapshot
from gpu_chat.proxy.sensory import build_sensory_context


def _make_spec() -> StaticGpuSpec:
    return StaticGpuSpec(
        index=0,
        device_id="PCI\\VEN_10DE&DEV_2484",
        name="NVIDIA GeForce RTX 3070",
        vendor="NVIDIA",
        vram_total_mb=8192,
        tdp_watts=220.0,
        core_clock_max_mhz=1725.0,
        mem_clock_max_mhz=1750.0,
        is_integrated=False,
        edition_name="Asus RTX 3070 8 GB Noctua",
        base_chip_name="GA104 [GeForce RTX 3070]",
        resolved_via="TechPowerUp",
    )


def _make_snapshot(ts: datetime | None = None) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        gpu_index=0,
        timestamp=ts or datetime(2026, 12, 1, 1, 0, 0, tzinfo=timezone.utc),
        temp_c=42.0,
        hotspot_c=51.0,
        load_pct=14.0,
        vram_used_mb=1536.0,
        vram_total_mb=8192.0,
        power_watts=38.0,
        fan_pct=25.0,
        fan_rpm=950,
        core_clock_mhz=1350.0,
        mem_clock_mhz=7000.0,
        ollama_using_gpu=False,
        top_process_name="ollama.exe",
        top_process_vram_mb=1200.0,
    )


def _make_session(spec: StaticGpuSpec, snap: TelemetrySnapshot) -> GpuSessionState:
    earlier = TelemetrySnapshot(
        gpu_index=spec.index,
        timestamp=snap.timestamp - timedelta(seconds=5),
        temp_c=40.0,
        load_pct=10.0,
        vram_used_mb=1024.0,
        vram_total_mb=8192.0,
        power_watts=30.0,
    )
    session = GpuSessionState(
        model_tag="gpu-0-asus-rtx-3070-8-gb-noctua",
        spec=spec,
        peak_temp_c=68.0,
        peak_vram_mb=6144.0,
        peak_power_watts=185.0,
    )
    session.record_snapshot(earlier)
    session.record_snapshot(snap)
    return session


def test_build_sensory_context_includes_body_metrics_peaks_and_process() -> None:
    spec = _make_spec()
    snap = _make_snapshot()
    session = _make_session(spec, snap)

    ctx = build_sensory_context(
        snapshot=snap,
        delta=TelemetryDelta(window_seconds=5.0),
        session_state=session,
    )

    assert ctx.formatted_block.startswith("[SENSES |")
    assert ctx.formatted_block.endswith("[/SENSES]")
    assert "Body: Asus RTX 3070 8 GB Noctua (Index 0)" in ctx.formatted_block
    assert "Temp 42°C (Hotspot 51°C)" in ctx.metrics_line
    assert "Load 14%" in ctx.metrics_line
    assert "VRAM 1.5 GB/8.0 GB (19%)" in ctx.metrics_line
    assert "Session Peaks: Peak Temp 68°C | Peak VRAM 6.0 GB | Peak Power 185W" in ctx.formatted_block
    assert "Top Process: ollama.exe (1.2 GB)" in ctx.formatted_block


def test_event_cues_trigger_on_spikes_and_active_ollama() -> None:
    spec = _make_spec()
    snap = TelemetrySnapshot(
        gpu_index=0,
        timestamp=datetime(2026, 12, 1, 1, 5, 0, tzinfo=timezone.utc),
        temp_c=86.0,
        load_pct=96.0,
        vram_used_mb=7400.0,
        vram_total_mb=8192.0,
        ollama_using_gpu=True,
    )
    delta = TelemetryDelta(
        temp_delta_c=14.0,
        load_delta_pct=65.0,
        vram_delta_mb=2048.0,
        power_delta_watts=110.0,
        window_seconds=4.0,
    )
    session = GpuSessionState(model_tag="gpu-0-test", spec=spec)

    ctx = build_sensory_context(snapshot=snap, delta=delta, session_state=session)

    assert "scorching hot" in ctx.somatic_summary.lower()
    assert any("Temp spiked +14.0°C" in ev for ev in ctx.event_cues)
    assert any("Load jumped +65%" in ev for ev in ctx.event_cues)
    assert any("VRAM loaded +2.0 GB" in ev for ev in ctx.event_cues)
    assert any("Ollama is actively using this GPU" in ev for ev in ctx.event_cues)
    assert "Events:" in ctx.formatted_block


def test_missing_sensors_do_not_crash_or_invent_numbers() -> None:
    spec = _make_spec()
    sparse_snap = TelemetrySnapshot(
        gpu_index=0,
        timestamp=datetime(2026, 12, 1, 1, 10, 0, tzinfo=timezone.utc),
    )
    session = GpuSessionState(model_tag="gpu-0-test", spec=spec)

    ctx = build_sensory_context(
        snapshot=sparse_snap,
        delta=TelemetryDelta(window_seconds=5.0),
        session_state=session,
    )

    assert ctx.event_cues == []
    assert "Session Peaks:" not in ctx.formatted_block
    assert "Top Process:" not in ctx.formatted_block
    assert ctx.formatted_block.endswith("[/SENSES]")