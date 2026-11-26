"""NVML telemetry provider for NVIDIA GPUs on Windows."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from gpu_chat.hardware.models import GpuVendor, StaticGpuSpec, TelemetrySnapshot

logger = logging.getLogger(__name__)

try:
    import pynvml  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional when running without NVML
    pynvml = None  # type: ignore[assignment]


class NvidiaTelemetryProvider:
    """Reads live telemetry via NVML (`nvidia-ml-py`) and tracks whether `ollama.exe` uses the GPU."""

    def __init__(self) -> None:
        self._initialized: bool = False
        self._init_failed: bool = False

    def _ensure_initialized(self) -> bool:
        if self._initialized:
            return True
        if self._init_failed or pynvml is None:
            return False

        try:
            pynvml.nvmlInit()
            self._initialized = True
            return True
        except Exception as exc:
            self._init_failed = True
            logger.warning("Failed to initialize NVML: %s", exc)
            return False

    def shutdown(self) -> None:
        if not self._initialized or pynvml is None:
            return
        try:
            pynvml.nvmlShutdown()
        except Exception as exc:
            logger.debug("NVML shutdown error: %s", exc)
        finally:
            self._initialized = False

    def _resolve_handle(self, spec: StaticGpuSpec) -> Optional[object]:
        if not self._ensure_initialized() or pynvml is None:
            return None

        try:
            count = pynvml.nvmlDeviceGetCount()
        except Exception:
            return None

        # Prefer matching by PCI/device UUID or PCI bus ID if device_id contains one.
        target_id = (spec.device_id or "").strip().upper()
        if target_id.startswith("GPU-") or target_id.startswith("0000"):
            for i in range(count):
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    uuid = str(pynvml.nvmlDeviceGetUUID(handle) or "").strip().upper()
                    pci = pynvml.nvmlDeviceGetPciInfo(handle)
                    bus_id = str(getattr(pci, "busId", "") or "").strip().upper()
                    if target_id in {uuid, bus_id}:
                        return handle
                except Exception:
                    continue

        if 0 <= spec.index < count:
            try:
                return pynvml.nvmlDeviceGetHandleByIndex(spec.index)
            except Exception as exc:
                logger.debug("Unable to open NVML handle for index %s: %s", spec.index, exc)
        return None

    def _inspect_processes(self, handle: object) -> tuple[bool, Optional[str], Optional[float]]:
        """Return `(ollama_using_gpu, top_process_name, top_process_vram_mb)`."""
        if pynvml is None:
            return False, None, None

        procs: list[object] = []
        for fn_name in ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses"):
            fn = getattr(pynvml, fn_name, None)
            if callable(fn):
                try:
                    procs = list(fn(handle) or [])
                    break
                except Exception:
                    continue

        ollama_active = False
        top_name: Optional[str] = None
        top_vram_mb: Optional[float] = None

        for p in procs:
            pid = getattr(p, "pid", None)
            used_bytes = getattr(p, "usedGpuMemory", None)
            used_mb: Optional[float] = None
            if isinstance(used_bytes, (int, float)) and used_bytes > 0:
                used_mb = round(float(used_bytes) / (1024.0 * 1024.0), 1)

            proc_name: Optional[str] = None
            if isinstance(pid, int) and pid > 0:
                try:
                    raw_name = pynvml.nvmlSystemGetProcessName(pid)
                    if isinstance(raw_name, bytes):
                        proc_name = raw_name.decode("utf-8", errors="replace")
                    elif raw_name is not None:
                        proc_name = str(raw_name)
                except Exception:
                    proc_name = None

            clean_name = (proc_name or "").rsplit("\\", 1)[-1].rsplit("/", 1)[-1].strip() or f"pid:{pid}"
            if "ollama" in clean_name.lower():
                ollama_active = True

            if used_mb is not None and (top_vram_mb is None or used_mb > top_vram_mb):
                top_vram_mb = used_mb
                top_name = clean_name

        return ollama_active, top_name, top_vram_mb

    def get_snapshot(self, spec: StaticGpuSpec) -> TelemetrySnapshot:
        """Collect current live telemetry for an NVIDIA GPU spec."""
        now = datetime.now(timezone.utc)
        if spec.vendor != GpuVendor.NVIDIA:
            return TelemetrySnapshot(gpu_index=spec.index, timestamp=now)

        handle = self._resolve_handle(spec)
        if handle is None or pynvml is None:
            return TelemetrySnapshot(
                gpu_index=spec.index,
                timestamp=now,
                vram_total_mb=float(spec.vram_total_mb) if spec.vram_total_mb else None,
            )

        temp_c: Optional[float] = None
        load_pct: Optional[float] = None
        vram_used_mb: Optional[float] = None
        vram_total_mb: Optional[float] = (
            float(spec.vram_total_mb) if spec.vram_total_mb is not None else None
        )
        power_watts: Optional[float] = None
        fan_pct: Optional[float] = None
        core_clock_mhz: Optional[float] = None
        mem_clock_mhz: Optional[float] = None

        try:
            temp_c = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        except Exception:
            pass

        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            load_pct = float(util.gpu)
        except Exception:
            pass

        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            vram_used_mb = round(float(mem.used) / (1024.0 * 1024.0), 1)
            vram_total_mb = round(float(mem.total) / (1024.0 * 1024.0), 1)
        except Exception:
            pass

        try:
            power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
            power_watts = round(float(power_mw) / 1000.0, 1)
        except Exception:
            pass

        try:
            fan_pct = float(pynvml.nvmlDeviceGetFanSpeed(handle))
        except Exception:
            pass

        try:
            core_clock_mhz = float(
                pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)
            )
        except Exception:
            pass

        try:
            mem_clock_mhz = float(
                pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
            )
        except Exception:
            pass

        ollama_using_gpu, top_proc, top_proc_vram = self._inspect_processes(handle)

        return TelemetrySnapshot(
            gpu_index=spec.index,
            timestamp=now,
            temp_c=temp_c,
            hotspot_c=None,
            load_pct=load_pct,
            vram_used_mb=vram_used_mb,
            vram_total_mb=vram_total_mb,
            power_watts=power_watts,
            fan_pct=fan_pct,
            fan_rpm=None,
            core_clock_mhz=core_clock_mhz,
            mem_clock_mhz=mem_clock_mhz,
            ollama_using_gpu=ollama_using_gpu,
            top_process_name=top_proc,
            top_process_vram_mb=top_proc_vram,
        )