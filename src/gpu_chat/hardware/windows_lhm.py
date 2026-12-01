"""Windows GPU telemetry provider backed by LibreHardwareMonitor (DLL via pythonnet or HTTP JSON)."""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

from gpu_chat.hardware.models import GpuVendor, StaticGpuSpec, TelemetrySnapshot

logger = logging.getLogger(__name__)

# Common install / extraction locations on Windows for LibreHardwareMonitorLib.dll
DEFAULT_LHM_DLL_CANDIDATES = (
    Path(os.environ.get("LHM_DLL_PATH", "")) if os.environ.get("LHM_DLL_PATH") else None,
    Path(r"C:\Program Files\LibreHardwareMonitor\LibreHardwareMonitorLib.dll"),
    Path(r"C:\Program Files (x86)\LibreHardwareMonitor\LibreHardwareMonitorLib.dll"),
    Path.home() / "scoop" / "apps" / "librehardwaremonitor" / "current" / "LibreHardwareMonitorLib.dll",
    Path.cwd() / "LibreHardwareMonitorLib.dll",
)


def _find_lhm_dll(explicit_path: Optional[Path] = None) -> Optional[Path]:
    candidates = [explicit_path, *DEFAULT_LHM_DLL_CANDIDATES]
    for path in candidates:
        if path and path.is_file():
            return path
    return None


def _vendor_from_lhm_type(hw_type_str: str, name: str) -> GpuVendor:
    combined = f"{hw_type_str} {name}".upper()
    if "NVIDIA" in combined or "GEFORCE" in combined or "RTX" in combined or "GTX" in combined:
        return GpuVendor.NVIDIA
    if "AMD" in combined or "RADEON" in combined or "ATI" in combined:
        return GpuVendor.AMD
    if "INTEL" in combined or "ARC" in combined or "IRIS" in combined or "UHD" in combined:
        return GpuVendor.INTEL
    return GpuVendor.UNKNOWN


def _normalize_vram_mb(raw_value: float, unit_hint: str = "") -> float:
    """Convert GB values to MB when LibreHardwareMonitor reports memory sensors in GB."""
    unit = unit_hint.strip().upper()
    if unit == "GB" or (not unit and 0 < raw_value <= 64.0):
        return round(raw_value * 1024.0, 1)
    return round(raw_value, 1)


def _parse_float_from_text(val_text: str) -> tuple[Optional[float], str]:
    """Parse values like `'64.5 °C'` or `'3.2 GB'` from LHM's HTTP JSON `Value` strings."""
    if not val_text or not isinstance(val_text, str):
        return None, ""
    cleaned = val_text.strip().replace(",", ".")
    parts = cleaned.split()
    if not parts:
        return None, ""
    try:
        num = float(parts[0])
    except ValueError:
        return None, ""
    unit = parts[1] if len(parts) > 1 else ""
    return num, unit


class LibreHardwareMonitorProvider:
    """
    Collects live GPU telemetry on Windows via LibreHardwareMonitor.

    Supports two backends automatically:
      1. Direct `LibreHardwareMonitorLib.dll` via `pythonnet` (`clr`), when available.
      2. LibreHardwareMonitor's built-in Remote Web Server (`http://127.0.0.1:8085/data.json`),
         which works even when the Python proxy runs without Administrator elevation.
    """

    def __init__(
        self,
        dll_path: Optional[Path] = None,
        web_server_url: str = "http://127.0.0.1:8085/data.json",
        http_timeout_sec: float = 1.5,
    ) -> None:
        self._dll_path = _find_lhm_dll(dll_path)
        self._web_server_url = web_server_url
        self._http_timeout_sec = http_timeout_sec
        self._computer: Any = None
        self._dll_initialized = False
        self._dll_failed = False

    @property
    def is_available(self) -> bool:
        """Return True if either `LibreHardwareMonitorLib.dll` or the local LHM web endpoint responds."""
        if sys.platform != "win32":
            return False
        if self._ensure_dll_computer():
            return True
        return self._fetch_web_tree() is not None

    def _ensure_dll_computer(self) -> bool:
        if self._dll_initialized and self._computer is not None:
            return True
        if self._dll_failed or sys.platform != "win32" or self._dll_path is None:
            return False

        try:
            import clr  # type: ignore[import-not-found]

            sys.path.append(str(self._dll_path.parent))
            clr.AddReference(str(self._dll_path))
            from LibreHardwareMonitor.Hardware import Computer  # type: ignore[import-not-found]

            comp = Computer()
            comp.IsGpuEnabled = True
            comp.Open()
            self._computer = comp
            self._dll_initialized = True
            logger.info("Initialized LibreHardwareMonitorLib.dll from %s", self._dll_path)
            return True
        except Exception as exc:
            self._dll_failed = True
            logger.debug("LibreHardwareMonitorLib.dll unavailable (%s); will try HTTP JSON fallback.", exc)
            return False

    def _fetch_web_tree(self) -> Optional[dict[str, Any]]:
        try:
            with httpx.Client(timeout=self._http_timeout_sec) as client:
                resp = client.get(self._web_server_url)
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _poll_via_dll(self) -> list[dict[str, Any]]:
        if not self._ensure_dll_computer():
            return []

        gpu_readings: list[dict[str, Any]] = []
        try:
            for hw in self._computer.Hardware:
                hw_type = str(hw.HardwareType)
                if "Gpu" not in hw_type:
                    continue
                hw.Update()
                for sub in hw.SubHardware:
                    sub.Update()

                sensors: list[dict[str, Any]] = []
                for sensor in hw.Sensors:
                    val = sensor.Value
                    if val is None:
                        continue
                    sensors.append(
                        {
                            "sensor_type": str(sensor.SensorType),
                            "name": str(sensor.Name),
                            "value": float(val),
                            "unit": "",
                        }
                    )

                gpu_readings.append(
                    {
                        "name": str(hw.Name),
                        "hw_type": hw_type,
                        "sensors": sensors,
                    }
                )
        except Exception as exc:
            logger.warning("Error polling LibreHardwareMonitorLib.dll: %s", exc)
            return []

        return gpu_readings

    def _poll_via_web_json(self) -> list[dict[str, Any]]:
        root = self._fetch_web_tree()
        if root is None:
            return []

        gpu_readings: list[dict[str, Any]] = []

        def _collect_sensors(node: dict[str, Any], current_category: str, out: list[dict[str, Any]]) -> None:
            text = str(node.get("Text", ""))
            children = node.get("Children") or []
            val_str = node.get("Value")

            # Category nodes in LHM JSON have labels like "Temperatures", "Load", "Clocks", "Fans", "Power", "Data"
            if children and not val_str:
                next_cat = text or current_category
                for child in children:
                    if isinstance(child, dict):
                        _collect_sensors(child, next_cat, out)
                return

            if isinstance(val_str, str) and val_str.strip():
                num, unit = _parse_float_from_text(val_str)
                if num is not None:
                    out.append(
                        {
                            "sensor_type": current_category,
                            "name": text,
                            "value": num,
                            "unit": unit,
                        }
                    )

            for child in children:
                if isinstance(child, dict):
                    _collect_sensors(child, current_category, out)

        def _walk_hardware(node: dict[str, Any]) -> None:
            image_url = str(node.get("ImageURL", "")).lower()
            text = str(node.get("Text", ""))
            is_gpu = (
                "nvidia" in image_url
                or "ati" in image_url
                or "amd" in image_url
                or "intel" in image_url
                or any(k in text.upper() for k in ("RADEON", "GEFORCE", "RTX", "GTX", "ARC ", "IRIS", "UHD GRAPHICS"))
            )
            if is_gpu and node.get("Children"):
                sensors: list[dict[str, Any]] = []
                for child in node.get("Children", []):
                    if isinstance(child, dict):
                        _collect_sensors(child, "", sensors)
                if sensors:
                    gpu_readings.append(
                        {
                            "name": text,
                            "hw_type": image_url,
                            "sensors": sensors,
                        }
                    )
                    return

            for child in node.get("Children") or []:
                if isinstance(child, dict):
                    _walk_hardware(child)

        _walk_hardware(root)
        return gpu_readings

    def _build_snapshot(
        self,
        gpu_index: int,
        raw_gpu: dict[str, Any],
        spec: Optional[StaticGpuSpec] = None,
    ) -> TelemetrySnapshot:
        temp_c: Optional[float] = None
        hotspot_c: Optional[float] = None
        load_pct: Optional[float] = None
        vram_used_mb: Optional[float] = None
        vram_total_mb: Optional[float] = (
            float(spec.vram_total_mb) if spec and spec.vram_total_mb is not None else None
        )
        power_watts: Optional[float] = None
        fan_pct: Optional[float] = None
        fan_rpm: Optional[int] = None
        core_clock_mhz: Optional[float] = None
        mem_clock_mhz: Optional[float] = None

        for s in raw_gpu.get("sensors", []):
            stype = str(s.get("sensor_type", "")).lower()
            sname = str(s.get("name", "")).lower()
            val = float(s["value"])
            unit = str(s.get("unit", ""))

            if "temp" in stype:
                if "hot spot" in sname or "hotspot" in sname or "junction" in sname:
                    hotspot_c = val
                elif "core" in sname or "gpu" in sname or temp_c is None:
                    temp_c = val

            elif "load" in stype:
                if "core" in sname or "d3d 3d" in sname or (sname == "gpu" and load_pct is None):
                    load_pct = val
                elif load_pct is None and "memory" not in sname:
                    load_pct = val

            elif "data" in stype or "smalldata" in stype:
                if "gpu memory used" in sname or "d3d dedicated memory used" in sname:
                    vram_used_mb = _normalize_vram_mb(val, unit)
                elif "gpu memory total" in sname:
                    vram_total_mb = _normalize_vram_mb(val, unit)

            elif "power" in stype:
                if "package" in sname or "core" in sname or "gpu" in sname or power_watts is None:
                    power_watts = val

            elif "fan" in stype:
                if "rpm" in unit.lower() or val > 100.0:
                    fan_rpm = int(round(val))
                elif fan_pct is None:
                    fan_pct = val

            elif "control" in stype and "fan" in sname and fan_pct is None:
                fan_pct = val

            elif "clock" in stype:
                if "core" in sname or "graphics" in sname:
                    core_clock_mhz = val
                elif "memory" in sname:
                    mem_clock_mhz = val

        vendor = spec.vendor if spec else _vendor_from_lhm_type(raw_gpu.get("hw_type", ""), raw_gpu.get("name", ""))

        return TelemetrySnapshot(
            gpu_index=gpu_index,
            timestamp=datetime.now(timezone.utc),
            vendor=vendor,
            provider_name="LibreHardwareMonitor",
            temp_c=temp_c,
            hotspot_c=hotspot_c,
            load_pct=load_pct,
            vram_used_mb=vram_used_mb,
            vram_total_mb=vram_total_mb,
            power_watts=power_watts,
            fan_pct=fan_pct,
            fan_rpm=fan_rpm,
            core_clock_mhz=core_clock_mhz,
            mem_clock_mhz=mem_clock_mhz,
        )

    def poll_all(self, specs_by_index: Optional[dict[int, StaticGpuSpec]] = None) -> dict[int, TelemetrySnapshot]:
        """Poll all GPUs exposed by LibreHardwareMonitor, keyed by GPU index."""
        raw_gpus = self._poll_via_dll()
        if not raw_gpus:
            raw_gpus = self._poll_via_web_json()
        if not raw_gpus:
            return {}

        snapshots: dict[int, TelemetrySnapshot] = {}
        specs = specs_by_index or {}

        for fallback_idx, raw_gpu in enumerate(raw_gpus):
            raw_name = str(raw_gpu.get("name", "")).lower()
            matched_idx = fallback_idx

            for idx, spec in specs.items():
                if idx in snapshots:
                    continue
                chip = (spec.base_chip_name or spec.name or "").lower()
                if chip and (chip in raw_name or raw_name in chip):
                    matched_idx = idx
                    break

            snapshots[matched_idx] = self._build_snapshot(
                gpu_index=matched_idx,
                raw_gpu=raw_gpu,
                spec=specs.get(matched_idx),
            )

        return snapshots

    def get_snapshot(self, spec: StaticGpuSpec) -> TelemetrySnapshot:
        """Implement `TelemetryProvider.get_snapshot` for a single GPU spec."""
        snapshots = self.poll_all(specs_by_index={spec.index: spec})
        snap = snapshots.get(spec.index)
        if snap is not None:
            return snap

        return TelemetrySnapshot(
            gpu_index=spec.index,
            timestamp=datetime.now(timezone.utc),
            vram_total_mb=float(spec.vram_total_mb) if spec.vram_total_mb else None,
        )

    def close(self) -> None:
        if self._computer is not None:
            try:
                self._computer.Close()
            except Exception:
                pass
            self._computer = None
            self._dll_initialized = False