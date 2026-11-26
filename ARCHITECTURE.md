chat-with-your-gpu/
├── pyproject.toml                   # Project metadata, Python version (>=3.11), and runtime/dev dependencies
├── README.md                        # Setup guide, Open WebUI port routing, and PowerShell CLI usage
├── bin/
│   └── gpu-chat.ps1                 # Launches `ollama run <tag>` with OLLAMA_HOST pointed at the proxy port
├── libs/
│   └── LibreHardwareMonitorLib.dll  # Bundled Windows sensor library for cross-vendor GPU telemetry
├── data/
│   ├── state.json                        # Persisted tag -> GPU mapping, specs (including edition), and session peaks
│   └── pci_ids_cache.json                # Optional cached pci.ids lookup if offline or rate-limited
├── src/
│   └── gpu_chat/
│       ├── __init__.py              # Package marker and version export
│       ├── config.py                # Host/port settings, poll interval, and default base Ollama model
│       ├── hardware/
│       │   ├── __init__.py
│       │   ├── models.py                 # StaticGpuSpec (with edition/hardware_id fields), TelemetrySnapshot, etc.
│       │   ├── detector.py               # Invokes PS1 edition resolver, normalizes specs, handles offline fallback
│       │   ├── nvidia_provider.py        # Fast NVML live telemetry collector
│       │   ├── windows_lhm.py            # LibreHardwareMonitorLib / Windows fallback telemetry collector
│       │   ├── registry.py               # 1s background poller, 10s deltas, and session peaks
│       │   └── ps1/
│       │       └── resolve_gpu_editions.ps1  # Your PowerShell AIB/partner edition resolver script
│       ├── persona/
│       │   ├── __init__.py          # Persona subpackage exports
│           ├── quirks.py            # Uses chip + retail edition + specs for character traits & quirks
│       │   ├── writer.py            # Optional setup-time LLM pass generating character lore and few-shot dialogue pairs
│       │   ├── builder.py           # Renders Modelfile template and registers the custom model via Ollama `/api/create`
│       │   └── templates/
│       │       └── modelfile.j2     # Jinja2 Modelfile template containing SYSTEM prompt and baked few-shot turns
│       ├── proxy/
│       │   ├── __init__.py          # Proxy subpackage exports
│       │   ├── app.py               # FastAPI app lifecycle managing background telemetry poller and async HTTP client
│       │   ├── routes.py            # Proxy routes forwarding non-chat endpoints and streaming chat endpoints
│       │   ├── sensory.py           # Converts live telemetry, deltas, and session peaks into somatic cues and metrics
│       │   └── injector.py          # Mutates outbound chat payloads with `[SENSES]` blocks without altering client history
│       └── cli/
│           ├── __init__.py          # CLI subpackage exports
│           └── setup.py             # Interactive terminal setup for GPU selection, base model choice, and persona creation
└── tests/
    ├── test_detector.py             # Unit tests for GPU discovery and static spec normalization
    ├── test_sensory.py              # Unit tests for sensory cues, delta spikes, and session peak tracking
    └── test_injector.py             # Unit tests for Ollama and OpenAI chat payload injection without history pollution
