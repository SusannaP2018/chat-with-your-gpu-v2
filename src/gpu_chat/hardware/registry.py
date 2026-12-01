"""Telemetry registry managing state persistence, background polling, deltas, and session peaks."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Protocol

from gpu_chat.config import CONFIG, AppConfig
from gpu_chat.hardware.models import (
    GpuSessionState,
    GpuVendor,
    StaticGpuSpec,
    TelemetryDelta,
    TelemetrySnapshot,
)
from gpu_chat.hardware.nvidia_provider import NvidiaTelemetryProvider
from gpu_chat.hardware.windows_lhm import LibreHardwareMonitorProvider

logger = logging.getLogger(__name__)


class TelemetryProvider(Protocol):
    def get_snapshot(self, spec: StaticGpuSpec) -> TelemetrySnapshot: ...


class _FallbackTelemetryProvider:
    """Lightweight fallback when a GPU lacks a dedicated NVML provider."""

    def get_snapshot(self, spec: StaticGpuSpec) -> TelemetrySnapshot:
        return TelemetrySnapshot(
            gpu_index=spec.index,
            timestamp=datetime.now(timezone.utc),
            vram_total_mb=float(spec.vram_total_mb) if spec.vram_total_mb else None,
        )


def _spec_from_dict(data: dict) -> StaticGpuSpec:
    raw_vendor = str(data.get("vendor") or "UNKNOWN").upper()
    try:
        vendor = GpuVendor(raw_vendor)
    except ValueError:
        vendor = GpuVendor.UNKNOWN

    return StaticGpuSpec(
        index=int(data["index"]),
        device_id=str(data.get("device_id") or f"GPU_{data['index']}"),
        name=str(data.get("name") or f"GPU {data['index']}"),
        vendor=vendor,
        vram_total_mb=data.get("vram_total_mb"),
        tdp_watts=data.get("tdp_watts"),
        core_clock_max_mhz=data.get("core_clock_max_mhz"),
        mem_clock_max_mhz=data.get("mem_clock_max_mhz"),
        is_integrated=bool(data.get("is_integrated", False)),
        edition_name=data.get("edition_name"),
        base_chip_name=data.get("base_chip_name"),
        hardware_id=data.get("hardware_id"),
        resolved_via=data.get("resolved_via"),
    )


def _spec_to_dict(spec: StaticGpuSpec) -> dict:
    return {
        "index": spec.index,
        "device_id": spec.device_id,
        "name": spec.name,
        "vendor": spec.vendor.value,
        "vram_total_mb": spec.vram_total_mb,
        "tdp_watts": spec.tdp_watts,
        "core_clock_max_mhz": spec.core_clock_max_mhz,
        "mem_clock_max_mhz": spec.mem_clock_max_mhz,
        "is_integrated": spec.is_integrated,
        "edition_name": spec.edition_name,
        "base_chip_name": spec.base_chip_name,
        "hardware_id": spec.hardware_id,
        "resolved_via": spec.resolved_via,
    }


class TelemetryRegistry:
    """Holds registered GPU character sessions, polls live metrics in background, and computes deltas."""

    def __init__(
        self,
        config: AppConfig = CONFIG,
        nvidia_provider: Optional[TelemetryProvider] = None,
        lhm_provider: Optional[TelemetryProvider] = None,
        fallback_provider: Optional[TelemetryProvider] = None,
    ) -> None:
        self.config = config
        self._nvidia_provider: TelemetryProvider = nvidia_provider or NvidiaTelemetryProvider()
        self._lhm_provider: TelemetryProvider = lhm_provider or LibreHardwareMonitorProvider()
        self._fallback_provider: TelemetryProvider = fallback_provider or _FallbackTelemetryProvider()
        self._sessions_by_tag: dict[str, GpuSessionState] = {}
        self._latest_snapshot_by_index: dict[int, TelemetrySnapshot] = {}
        self._poll_task: Optional[asyncio.Task[None]] = None
        self._stop_event = asyncio.Event()

    def load_state(self, state_path: Optional[Path] = None) -> dict[str, GpuSessionState]:
        path = state_path or self.config.state_path
        if not path.is_file():
            self._sessions_by_tag = {}
            return self._sessions_by_tag

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read state file %s: %s", path, exc)
            self._sessions_by_tag = {}
            return self._sessions_by_tag

        entries = raw.get("models", raw) if isinstance(raw, dict) else {}
        loaded: dict[str, GpuSessionState] = {}
        if isinstance(entries, dict):
            for tag, entry in entries.items():
                if not isinstance(entry, dict) or "spec" not in entry:
                    continue
                try:
                    spec = _spec_from_dict(entry["spec"])
                    session = GpuSessionState(
                        model_tag=str(tag),
                        spec=spec,
                        peak_temp_c=entry.get("peak_temp_c"),
                        peak_vram_mb=entry.get("peak_vram_mb"),
                        peak_power_watts=entry.get("peak_power_watts"),
                    )
                    loaded[str(tag)] = session
                except Exception as exc:
                    logger.warning("Skipping invalid state entry for tag %s: %s", tag, exc)

        self._sessions_by_tag = loaded
        return self._sessions_by_tag

    def save_state(self, state_path: Optional[Path] = None) -> None:
        path = state_path or self.config.state_path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "models": {
                tag: {
                    "model_tag": session.model_tag,
                    "spec": _spec_to_dict(session.spec),
                    "peak_temp_c": session.peak_temp_c,
                    "peak_vram_mb": session.peak_vram_mb,
                    "peak_power_watts": session.peak_power_watts,
                }
                for tag, session in self._sessions_by_tag.items()
            }
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def register_model(self, model_tag: str, spec: StaticGpuSpec, persist: bool = True) -> GpuSessionState:
        existing = self._sessions_by_tag.get(model_tag)
        if existing is not None:
            existing.spec = spec
            session = existing
        else:
            session = GpuSessionState(model_tag=model_tag, spec=spec)
            self._sessions_by_tag[model_tag] = session

        if persist:
            self.save_state()
        return session

    def _provider_for_spec(self, spec: StaticGpuSpec) -> TelemetryProvider:
        if spec.vendor == GpuVendor.NVIDIA:
            return self._nvidia_provider
        if spec.vendor in (GpuVendor.AMD, GpuVendor.INTEL):
            return self._lhm_provider
        return self._fallback_provider

    def poll_once(self) -> dict[int, TelemetrySnapshot]:
        """Poll each unique GPU index once, update session state, and cache snapshots."""
        unique_specs_by_index: dict[int, StaticGpuSpec] = {}
        for session in self._sessions_by_tag.values():
            unique_specs_by_index[session.spec.index] = session.spec

        for gpu_index, spec in unique_specs_by_index.items():
            provider = self._provider_for_spec(spec)
            try:
                snap = provider.get_snapshot(spec)
            except Exception as exc:
                logger.warning("Telemetry poll failed for GPU %s: %s", gpu_index, exc)
                snap = TelemetrySnapshot(
                    gpu_index=gpu_index,
                    timestamp=datetime.now(timezone.utc),
                    vram_total_mb=float(spec.vram_total_mb) if spec.vram_total_mb else None,
                )

            self._latest_snapshot_by_index[gpu_index] = snap
            for session in self._sessions_by_tag.values():
                if session.spec.index == gpu_index:
                    session.record_snapshot(snap)

        return dict(self._latest_snapshot_by_index)

    async def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.to_thread(self.poll_once)
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=max(0.1, self.config.poll_interval_sec)
                )
            except asyncio.TimeoutError:
                continue

    async def start(self) -> None:
        self.load_state()
        await asyncio.to_thread(self.poll_once)
        if self._poll_task is None or self._poll_task.done():
            self._stop_event.clear()
            self._poll_task = asyncio.create_task(self._poll_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._poll_task is not None:
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None
        shutdown_fn = getattr(self._nvidia_provider, "shutdown", None)
        if callable(shutdown_fn):
            await asyncio.to_thread(shutdown_fn)
        close_lhm_fn = getattr(self._lhm_provider, "close", None)
        if callable(close_lhm_fn):
            await asyncio.to_thread(close_lhm_fn)

    def get_session_by_tag(self, model_tag: str) -> Optional[GpuSessionState]:
        return self._sessions_by_tag.get(model_tag)

    def get_latest_snapshot(self, gpu_index: int) -> Optional[TelemetrySnapshot]:
        snap = self._latest_snapshot_by_index.get(gpu_index)
        if snap is not None:
            return snap
        for session in self._sessions_by_tag.values():
            if session.spec.index == gpu_index and session.recent_snapshots:
                return session.recent_snapshots[-1]
        return None

    def compute_delta(
        self, session: GpuSessionState, window_seconds: Optional[float] = None
    ) -> TelemetryDelta:
        win = window_seconds if window_seconds is not None else self.config.delta_window_sec
        snaps = session.recent_snapshots
        if len(snaps) < 2:
            return TelemetryDelta(window_seconds=win)

        latest = snaps[-1]
        cutoff_ts = latest.timestamp.timestamp() - win
        anchor = snaps[0]
        for candidate in snaps[:-1]:
            if candidate.timestamp.timestamp() >= cutoff_ts:
                anchor = candidate
                break

        elapsed = max(0.1, latest.timestamp.timestamp() - anchor.timestamp.timestamp())
        temp_delta = (
            round((latest.temp_c or 0.0) - (anchor.temp_c or 0.0), 1)
            if latest.temp_c is not None and anchor.temp_c is not None
            else 0.0
        )
        load_delta = (
            round((latest.load_pct or 0.0) - (anchor.load_pct or 0.0), 1)
            if latest.load_pct is not None and anchor.load_pct is not None
            else 0.0
        )
        vram_delta = (
            round((latest.vram_used_mb or 0.0) - (anchor.vram_used_mb or 0.0), 1)
            if latest.vram_used_mb is not None and anchor.vram_used_mb is not None
            else 0.0
        )
        power_delta = (
            round((latest.power_watts or 0.0) - (anchor.power_watts or 0.0), 1)
            if latest.power_watts is not None and anchor.power_watts is not None
            else 0.0
        )

        return TelemetryDelta(
            temp_delta_c=temp_delta,
            load_delta_pct=load_delta,
            vram_delta_mb=vram_delta,
            power_delta_watts=power_delta,
            window_seconds=round(elapsed, 1),
        )

    @property
    def tracked_gpu_indices(self) -> list[int]:
        return sorted({session.spec.index for session in self._sessions_by_tag.values()})