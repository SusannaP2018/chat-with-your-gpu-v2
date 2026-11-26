"""Windows GPU detector that resolves retail/AIB editions via PowerShell with resilient fallbacks."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

from gpu_chat.hardware.models import GpuVendor, StaticGpuSpec

logger = logging.getLogger(__name__)

PS1_SCRIPT_PATH = Path(__file__).resolve().parent / "ps1" / "resolve_gpu_editions.ps1"


def _parse_vendor(raw_vendor: Optional[str], name: str = "") -> GpuVendor:
    token = (raw_vendor or "").strip().upper()
    if token in {"NVIDIA", "10DE"}:
        return GpuVendor.NVIDIA
    if token in {"AMD", "ATI", "1002"}:
        return GpuVendor.AMD
    if token in {"INTEL", "8086"}:
        return GpuVendor.INTEL

    upper_name = name.upper()
    if "NVIDIA" in upper_name or "GEFORCE" in upper_name or "QUADRO" in upper_name or "RTX" in upper_name:
        return GpuVendor.NVIDIA
    if "AMD" in upper_name or "RADEON" in upper_name:
        return GpuVendor.AMD
    if "INTEL" in upper_name or "ARC" in upper_name or "IRIS" in upper_name or "UHD" in upper_name:
        return GpuVendor.INTEL
    return GpuVendor.UNKNOWN


def _is_integrated_gpu(vendor: GpuVendor, name: str, vram_total_mb: Optional[int]) -> bool:
    upper = name.upper()
    if vendor == GpuVendor.INTEL and "ARC" not in upper:
        return True
    if any(marker in upper for marker in ("UHD GRAPHICS", "IRIS XE", "RADEON(TM) GRAPHICS", "APU")):
        if vram_total_mb is not None and vram_total_mb <= 1024:
            return True
    return False


def _find_powershell_executable() -> Optional[str]:
    for candidate in ("pwsh.exe", "pwsh", "powershell.exe", "powershell"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _run_ps1_resolver(
    script_path: Path,
    include_integrated: bool = False,
    skip_network: bool = False,
    timeout_sec: int = 25,
) -> Optional[list[dict[str, Any]]]:
    shell = _find_powershell_executable()
    if not shell or not script_path.is_file():
        return None

    cmd = [
        shell,
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script_path),
        "-AsJson",
        "-TimeoutSec",
        str(max(5, timeout_sec - 5)),
    ]
    if include_integrated:
        cmd.append("-IncludeIntegrated")
    if skip_network:
        cmd.append("-SkipNetwork")

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("PowerShell GPU resolver invocation failed: %s", exc)
        return None

    if proc.returncode != 0:
        stderr_snippet = (proc.stderr or "").strip()[:300]
        logger.warning("PowerShell GPU resolver exited with code %s: %s", proc.returncode, stderr_snippet)
        return None

    raw_out = (proc.stdout or "").strip()
    if not raw_out:
        return []

    try:
        parsed = json.loads(raw_out)
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse JSON from PowerShell GPU resolver: %s", exc)
        return None

    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    return []


def _fallback_cim_detection(include_integrated: bool = False) -> list[dict[str, Any]]:
    """Pure PowerShell CIM fallback when online/edition lookup is skipped or unavailable."""
    shell = _find_powershell_executable()
    if not shell:
        return []

    cim_cmd = (
        "Get-CimInstance -ClassName Win32_VideoController | "
        "Select-Object Name, PNPDeviceID, AdapterRAM | ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            [shell, "-NoProfile", "-NonInteractive", "-Command", cim_cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        data = json.loads(proc.stdout.strip())
        controllers = [data] if isinstance(data, dict) else data
    except Exception as exc:
        logger.warning("Fallback CIM GPU detection failed: %s", exc)
        return []

    records: list[dict[str, Any]] = []
    idx = 0
    for ctrl in controllers:
        if not isinstance(ctrl, dict):
            continue
        name = str(ctrl.get("Name") or "Unknown GPU").strip()
        pnp = str(ctrl.get("PNPDeviceID") or "").strip()
        vendor = _parse_vendor(None, name)
        ram_bytes = ctrl.get("AdapterRAM")
        vram_mb = round(int(ram_bytes) / (1024 * 1024)) if isinstance(ram_bytes, (int, float)) and ram_bytes > 0 else None

        if not include_integrated and _is_integrated_gpu(vendor, name, vram_mb):
            continue

        records.append(
            {
                "Index": idx,
                "Vendor": vendor.value,
                "WindowsName": name,
                "BaseChip": name,
                "DerivedEdition": name,
                "ResolvedVia": "Fallback CIM",
                "HardwareId": pnp or f"GPU_{idx}",
                "AdapterRamMb": vram_mb,
                "LiveClockMhz": None,
            }
        )
        idx += 1

    return records


def _record_to_spec(row: dict[str, Any], fallback_index: int) -> StaticGpuSpec:
    raw_idx = row.get("Index", fallback_index)
    try:
        gpu_index = int(raw_idx)
    except (TypeError, ValueError):
        gpu_index = fallback_index

    windows_name = str(row.get("WindowsName") or row.get("BaseChip") or f"GPU {gpu_index}").strip()
    base_chip = str(row.get("BaseChip") or windows_name).strip()
    derived_edition = str(row.get("DerivedEdition") or base_chip).strip()
    resolved_via = row.get("ResolvedVia")
    hardware_id = str(row.get("HardwareId") or f"GPU_{gpu_index}").strip()
    vendor = _parse_vendor(row.get("Vendor"), f"{windows_name} {base_chip}")

    ram_raw = row.get("AdapterRamMb")
    vram_total_mb: Optional[int] = None
    if isinstance(ram_raw, (int, float)) and ram_raw > 0:
        vram_total_mb = int(round(ram_raw))

    clk_raw = row.get("LiveClockMhz")
    core_clock_max_mhz: Optional[float] = None
    if isinstance(clk_raw, (int, float)) and clk_raw > 0:
        core_clock_max_mhz = float(clk_raw)

    # Display name favors the resolved retail/AIB edition when distinct from the base chip.
    display_name = derived_edition if derived_edition else windows_name

    spec_kwargs: dict[str, Any] = {
        "index": gpu_index,
        "device_id": hardware_id,
        "name": display_name,
        "vendor": vendor,
        "vram_total_mb": vram_total_mb,
        "core_clock_max_mhz": core_clock_max_mhz,
        "is_integrated": _is_integrated_gpu(vendor, f"{windows_name} {base_chip}", vram_total_mb),
    }

    # Populate optional edition metadata fields if present on StaticGpuSpec.
    for field_name, val in (
        ("edition_name", derived_edition),
        ("base_chip_name", base_chip),
        ("hardware_id", hardware_id),
        ("resolved_via", str(resolved_via) if resolved_via else None),
    ):
        if field_name in StaticGpuSpec.__dataclass_fields__:
            spec_kwargs[field_name] = val

    return StaticGpuSpec(**spec_kwargs)


def detect_gpus(
    include_integrated: bool = False,
    skip_network: bool = False,
    script_path: Path = PS1_SCRIPT_PATH,
) -> list[StaticGpuSpec]:
    """Enumerate Windows GPUs and return normalized `StaticGpuSpec` entries."""
    rows: Optional[list[dict[str, Any]]] = None

    if not skip_network:
        rows = _run_ps1_resolver(
            script_path=script_path,
            include_integrated=include_integrated,
            skip_network=False,
            timeout_sec=25,
        )

    if rows is None:
        logger.info("Falling back to offline PowerShell edition lookup (-SkipNetwork).")
        rows = _run_ps1_resolver(
            script_path=script_path,
            include_integrated=include_integrated,
            skip_network=True,
            timeout_sec=12,
        )

    if rows is None:
        logger.info("Falling back to direct CIM GPU enumeration.")
        rows = _fallback_cim_detection(include_integrated=include_integrated)

    if not rows:
        return []

    specs = [_record_to_spec(row, idx) for idx, row in enumerate(rows)]
    specs.sort(key=lambda s: s.index)
    return specs