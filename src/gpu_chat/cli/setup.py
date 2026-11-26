"""Interactive setup CLI for GPU detection, character model creation, and state registration."""

from __future__ import annotations

import logging
from typing import Optional
from urllib import response

import httpx
import questionary
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from gpu_chat.config import CONFIG, AppConfig
from gpu_chat.hardware.detector import detect_gpus
from gpu_chat.hardware.models import StaticGpuSpec
from gpu_chat.hardware.registry import TelemetryRegistry
from gpu_chat.persona.builder import create_ollama_character_model, make_model_tag
from gpu_chat.persona.quirks import build_character_profile

console = Console()
logger = logging.getLogger(__name__)


def _list_ollama_models(ollama_url: str, timeout_sec: float = 5.0) -> list[str]:
    """Fetch installed model names from Ollama `/api/tags`, returning a clean fallback list on error."""
    try:
        with httpx.Client(timeout=timeout_sec) as client:
            resp = client.get(f"{ollama_url.rstrip('/')}/api/tags")
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        logger.debug("Could not query Ollama /api/tags: %s", exc)
        return []

    models: list[str] = []
    for item in data.get("models", []) if isinstance(data, dict) else []:
        if isinstance(item, dict):
            name = item.get("name") or item.get("model")
            if isinstance(name, str) and name.strip():
                models.append(name.strip())
    return models


def _render_gpu_table(specs: list[StaticGpuSpec]) -> None:
    table = Table(title="Detected GPUs")
    table.add_column("Index", style="cyan", justify="right")
    table.add_column("Vendor", style="magenta")
    table.add_column("Edition / Name", style="bold white")
    table.add_column("VRAM", justify="right")
    table.add_column("Source", style="dim")

    for spec in specs:
        vram_str = f"{spec.vram_total_gb:.1f} GB" if spec.vram_total_gb else "Unknown"
        table.add_row(
            str(spec.index),
            spec.vendor.value,
            spec.display_edition,
            vram_str,
            spec.resolved_via or "Detector",
        )

    console.print(table)


def _select_gpus(specs: list[StaticGpuSpec], interactive: bool = True) -> list[StaticGpuSpec]:
    if len(specs) == 1:
        console.print(f"Auto-selected single GPU: [bold green]{specs[0].display_edition}[/bold green]")
        return specs

    if not interactive:
        return specs

    choices = [
        questionary.Choice(
            title=f"[{s.index}] {s.display_edition} ({s.vendor.value}, {s.vram_total_gb or '?'} GB)",
            value=s,
            checked=True,
        )
        for s in specs
    ]
    selected = questionary.checkbox(
        "Select which GPU(s) to turn into sentient chat characters:",
        choices=choices,
    ).ask()

    if not selected:
        return []
    return list(selected)


def _select_base_model(config: AppConfig, interactive: bool = True) -> str:
    installed = _list_ollama_models(config.ollama_upstream_url)
    if not interactive:
        return installed[0] if installed else config.default_base_model

    if installed:
        choices = list(dict.fromkeys(installed + [config.default_base_model, "Custom tag..."]))
        choice = questionary.select(
            "Choose the Ollama base model for the character(s):",
            choices=choices,
            default=installed[0],
        ).ask()
        if choice and choice != "Custom tag...":
            return choice

    custom = questionary.text(
        "Enter Ollama base model tag:",
        default=config.default_base_model,
    ).ask()
    return (custom or config.default_base_model).strip()


def run_setup(
    config: AppConfig = CONFIG,
    include_integrated: bool = False,
    skip_network: bool = False,
    interactive: bool = True,
) -> dict[str, str]:
    """Detect GPUs, build Ollama character models, and persist mappings to `state.json`."""
    console.print(
        Panel.fit(
            "[bold cyan]Chat With Your GPU[/bold cyan] — Character & Telemetry Setup",
            border_style="cyan",
        )
    )

    with console.status("Detecting GPUs and resolving retail/AIB editions..."):
        specs = detect_gpus(
            include_integrated=include_integrated,
            skip_network=skip_network,
        )

    if not specs:
        console.print("[bold red]No GPUs detected.[/bold red] Check drivers or pass --include-integrated.")
        return {}

    _render_gpu_table(specs)

    chosen_specs = _select_gpus(specs, interactive=interactive)
    if not chosen_specs:
        console.print("[yellow]No GPUs selected. Setup cancelled.[/yellow]")
        return {}

    base_model = _select_base_model(config=config, interactive=interactive)
    registry = TelemetryRegistry(config=config)
    registry.load_state()

    created_tags: dict[str, str] = {}
    for spec in chosen_specs:
        default_tag = make_model_tag(spec.index, spec.display_edition)
        if interactive:
            tag_input = questionary.text(
                f"Ollama model tag for GPU [{spec.index}] ({spec.display_edition}):",
                default=default_tag,
            ).ask()
            model_tag = (tag_input or default_tag).strip().lower()
        else:
            model_tag = default_tag

        profile = build_character_profile(spec=spec, model_tag=model_tag)

        with console.status(f"Creating Ollama model [bold]{model_tag}[/bold] from [bold]{base_model}[/bold]..."):
            try:
                create_ollama_character_model(
                    profile=profile,
                    base_model=base_model,
                    ollama_host=config.ollama_upstream_url,
                )
            except httpx.HTTPError as exc:
                resp_text = "" # TODO: remove
                if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
                    resp_text = exc.response.text
                console.print(
                    f"[bold red]Failed to create Ollama model '{model_tag}':[/bold red] {exc}"
                )
                if resp_text:
                    console.print(f"[yellow]Ollama error body:[/yellow] {resp_text}")
                    # to here
                console.print(
                    f"[bold red]Failed to create Ollama model '{model_tag}':[/bold red] {exc}"
                )
                continue

        registry.register_model(model_tag=model_tag, spec=spec, persist=False)
        created_tags[model_tag] = profile.character_name
        console.print(
            f"[green]Ready:[/green] [bold]{model_tag}[/bold] -> {profile.character_name} "
            f"([italic]{profile.archetype_label}[/italic])"
        )

    if created_tags:
        registry.save_state()
        console.print(
            f"\nSaved state to [cyan]{config.state_path}[/cyan].\n"
            f"Start proxy: [bold]uvicorn gpu_chat.proxy.app:app --host {config.proxy_host} --port {config.proxy_port}[/bold]\n"
            f"Point Open WebUI's Ollama URL to [bold]http://{config.proxy_host}:{config.proxy_port}[/bold]."
        )

    return created_tags


def main(argv: Optional[list[str]] = None) -> int:
    _ = argv
    run_setup(config=CONFIG, interactive=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())