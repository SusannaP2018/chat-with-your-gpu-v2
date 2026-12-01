"""Unit tests for `gpu_chat.hardware.detector`."""

from __future__ import annotations

from unittest.mock import patch

from gpu_chat.hardware import detector
from gpu_chat.hardware.models import GpuVendor, StaticGpuSpec


def test_detect_gpus_filters_integrated_by_default() -> None:
    discrete = StaticGpuSpec(
        index=0,
        device_id="PCI\\VEN_10DE&DEV_2484",
        name="NVIDIA GeForce RTX 3070",
        vendor=GpuVendor.NVIDIA,
        vram_total_mb=8192,
        is_integrated=False,
        edition_name="Asus RTX 3070 8 GB Noctua",
    )
    igpu = StaticGpuSpec(
        index=1,
        device_id="PCI\\VEN_1002&DEV_164E",
        name="AMD Radeon Graphics",
        vendor=GpuVendor.AMD,
        vram_total_mb=512,
        is_integrated=True,
    )

    with patch.object(detector, "_detect_raw_gpus", return_value=[discrete, igpu], create=True):
        filtered = detector.detect_gpus(include_integrated=False, skip_network=True)
        all_gpus = detector.detect_gpus(include_integrated=True, skip_network=True)

    assert [g.index for g in filtered] == [0]
    assert [g.index for g in all_gpus] == [0, 1]


def test_detect_gpus_returns_empty_list_when_no_hardware_found() -> None:
    with patch.object(detector, "_detect_raw_gpus", return_value=[], create=True):
        assert detector.detect_gpus(include_integrated=True, skip_network=True) == []