"""Central runtime configuration for the GPU character proxy and setup CLI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Project root: .../chat-with-your-gpu/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_STATE_PATH = DEFAULT_DATA_DIR / "state.json"
DEFAULT_LIBS_DIR = PROJECT_ROOT / "libs"


@dataclass(frozen=True)
class AppConfig:
    ollama_upstream_url: str = "http://127.0.0.1:11434"
    proxy_host: str = "127.0.0.1"
    proxy_port: int = 11435
    poll_interval_sec: float = 1.0
    delta_window_sec: float = 10.0
    default_base_model: str = "llama3.1:8b"
    data_dir: Path = DEFAULT_DATA_DIR
    state_path: Path = DEFAULT_STATE_PATH
    libs_dir: Path = DEFAULT_LIBS_DIR
    request_timeout_sec: float = 300.0

    @classmethod
    def from_env(cls) -> AppConfig:
        data_dir = Path(os.getenv("GPU_CHAT_DATA_DIR", str(DEFAULT_DATA_DIR))).resolve()
        state_path = Path(
            os.getenv("GPU_CHAT_STATE_PATH", str(data_dir / "state.json"))
        ).resolve()
        libs_dir = Path(os.getenv("GPU_CHAT_LIBS_DIR", str(DEFAULT_LIBS_DIR))).resolve()

        return cls(
            ollama_upstream_url=os.getenv(
                "GPU_CHAT_OLLAMA_URL", "http://127.0.0.1:11434"
            ).rstrip("/"),
            proxy_host=os.getenv("GPU_CHAT_PROXY_HOST", "127.0.0.1"),
            proxy_port=int(os.getenv("GPU_CHAT_PROXY_PORT", "11435")),
            poll_interval_sec=float(os.getenv("GPU_CHAT_POLL_INTERVAL", "1.0")),
            delta_window_sec=float(os.getenv("GPU_CHAT_DELTA_WINDOW", "10.0")),
            default_base_model=os.getenv("GPU_CHAT_DEFAULT_BASE_MODEL", "llama3.1:8b"),
            data_dir=data_dir,
            state_path=state_path,
            libs_dir=libs_dir,
            request_timeout_sec=float(os.getenv("GPU_CHAT_REQUEST_TIMEOUT", "300.0")),
        )


CONFIG = AppConfig.from_env()