"""Data models for static GPU specifications, live telemetry snapshots, deltas, and session state."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class GpuVendor(str, Enum):
    NVIDIA = "NVIDIA"
    AMD = "AMD"
    INTEL = "INTEL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class StaticGpuSpec:
    """Hardware identity and capabilities resolved during GPU discovery."""

    index: int
    device_id: str
    name: str
    vendor: GpuVendor
    vram_total_mb: Optional[int] = None
    tdp_watts: Optional[float] = None
    core_clock_max_mhz: Optional[float] = None
    mem_clock_max_mhz: Optional[float] = None
    is_integrated: bool = False
    edition_name: Optional[str] = None
    base_chip_name: Optional[str] = None
    hardware_id: Optional[str] = None
    resolved_via: Optional[str] = None

    @property
    def vram_total_gb(self) -> Optional[float]:
        if self.vram_total_mb is None or self.vram_total_mb <= 0:
            return None
        return round(self.vram_total_mb / 1024.0, 2)

    @property
    def display_edition(self) -> str:
        return (self.edition_name or self.name).strip()


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Point-in-time hardware sensor reading for a single GPU."""

    gpu_index: int
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    temp_c: Optional[float] = None
    hotspot_c: Optional[float] = None
    load_pct: Optional[float] = None
    vram_used_mb: Optional[float] = None
    vram_total_mb: Optional[float] = None
    power_watts: Optional[float] = None
    fan_pct: Optional[float] = None
    fan_rpm: Optional[int] = None
    core_clock_mhz: Optional[float] = None
    mem_clock_mhz: Optional[float] = None
    ollama_using_gpu: bool = False
    top_process_name: Optional[str] = None
    top_process_vram_mb: Optional[float] = None

    @property
    def vram_used_gb(self) -> Optional[float]:
        if self.vram_used_mb is None:
            return None
        return round(self.vram_used_mb / 1024.0, 2)

    @property
    def vram_total_gb(self) -> Optional[float]:
        if self.vram_total_mb is None or self.vram_total_mb <= 0:
            return None
        return round(self.vram_total_mb / 1024.0, 2)

    @property
    def vram_usage_pct(self) -> Optional[float]:
        if self.vram_used_mb is None or self.vram_total_mb is None or self.vram_total_mb <= 0:
            return None
        pct = (self.vram_used_mb / self.vram_total_mb) * 100.0
        return round(max(0.0, min(100.0, pct)), 1)


@dataclass(frozen=True)
class TelemetryDelta:
    """Change in key metrics over a short rolling observation window."""

    temp_delta_c: float = 0.0
    load_delta_pct: float = 0.0
    vram_delta_mb: float = 0.0
    power_delta_watts: float = 0.0
    window_seconds: float = 10.0


@dataclass
class GpuSessionState:
    """Tracks historical peaks and recent samples for a bound GPU character."""

    model_tag: str
    spec: StaticGpuSpec
    peak_temp_c: Optional[float] = None
    peak_vram_mb: Optional[float] = None
    peak_power_watts: Optional[float] = None
    recent_snapshots: list[TelemetrySnapshot] = field(default_factory=list)

    def record_snapshot(self, snapshot: TelemetrySnapshot, max_history: int = 30) -> None:
        """Append a snapshot, trim rolling history, and update session peaks."""
        self.recent_snapshots.append(snapshot)
        if len(self.recent_snapshots) > max_history:
            self.recent_snapshots = self.recent_snapshots[-max_history:]

        if snapshot.temp_c is not None:
            self.peak_temp_c = (
                snapshot.temp_c
                if self.peak_temp_c is None
                else max(self.peak_temp_c, snapshot.temp_c)
            )

        if snapshot.vram_used_mb is not None:
            self.peak_vram_mb = (
                snapshot.vram_used_mb
                if self.peak_vram_mb is None
                else max(self.peak_vram_mb, snapshot.vram_used_mb)
            )

        if snapshot.power_watts is not None:
            self.peak_power_watts = (
                snapshot.power_watts
                if self.peak_power_watts is None
                else max(self.peak_power_watts, snapshot.power_watts)
            )