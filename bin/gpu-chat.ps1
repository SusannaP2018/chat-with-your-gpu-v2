<#
.SYNOPSIS
    Launcher script for Chat With Your GPU (setup, proxy on port 11435, and Ollama chat).
.DESCRIPTION
    Supports running:
      - .\bin\gpu-chat.ps1 setup
      - .\bin\gpu-chat.ps1 proxy
      - .\bin\gpu-chat.ps1 chat [-Model <tag>]
      - .\bin\gpu-chat.ps1 status
    
    Common Commands
    Run interactive setup: .\bin\gpu-chat.ps1 setup
    Start the reverse proxy on port 11435: .\bin\gpu-chat.ps1 proxy (or .\bin\gpu-chat.ps1 proxy -Reload)
    Start an Ollama CLI chat session routed through the proxy: .\bin\gpu-chat.ps1 chat (auto-picks your registered GPU tag, or pass -Model gpu-0-asus-rtx-3070-8-gb-noctua)
    Check proxy health & registered models: .\bin\gpu-chat.ps1 status
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("setup", "proxy", "chat", "status")]
    [string]$Command = "proxy",

    [Parameter()]
    [string]$Model = "",

    [Parameter()]
    [string]$ProxyHost = "127.0.0.1",

    [Parameter()]
    [int]$ProxyPort = 11435,

    [Parameter()]
    [string]$PythonExe = "",

    [Parameter()]
    [switch]$Reload
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$SrcDir = Join-Path $RepoRoot "src"

function Resolve-Python {
    param([string]$ExplicitPath)

    if ($ExplicitPath -and (Test-Path $ExplicitPath)) {
        return $ExplicitPath
    }

    $venvCandidates = @(
        (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
        (Join-Path $RepoRoot "venv\Scripts\python.exe")
    )
    foreach ($candidate in $venvCandidates) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }

    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }

    throw "Could not find a Python executable. Activate your virtual environment or pass -PythonExe."
}

function Get-RegisteredModels {
    param([string]$PyExe)

    $script = @'
import json
from pathlib import Path
from gpu_chat.config import CONFIG

p = Path(CONFIG.state_path)
if not p.is_file():
    print("[]")
    raise SystemExit(0)

try:
    data = json.loads(p.read_text(encoding="utf-8"))
    models = sorted((data.get("models") or {}).keys())
    print(json.dumps(models))
except Exception:
    print("[]")
'@

    $rawJson = & $PyExe -c $script 2>$null
    if (-not $rawJson) {
        return @()
    }
    try {
        $parsed = $rawJson | ConvertFrom-Json
        return @($parsed)
    }
    catch {
        return @()
    }
}

$py = Resolve-Python -ExplicitPath $PythonExe

# Ensure src/ is importable even if editable install was skipped
if ($env:PYTHONPATH) {
    if ($env:PYTHONPATH -notlike "*$SrcDir*") {
        $env:PYTHONPATH = "$SrcDir;$env:PYTHONPATH"
    }
}
else {
    $env:PYTHONPATH = $SrcDir
}

$proxyUrl = "http://$ProxyHost`:$ProxyPort"

switch ($Command) {
    "setup" {
        Write-Host "Running Chat With Your GPU setup..." -ForegroundColor Cyan
        & $py -m gpu_chat.cli.setup
        exit $LASTEXITCODE
    }

    "proxy" {
        Write-Host "Starting GPU Chat proxy at $proxyUrl ..." -ForegroundColor Cyan
        Write-Host "Point Open WebUI / Ollama clients to $proxyUrl" -ForegroundColor DarkGray
        $uvicornArgs = @(
            "-m", "uvicorn",
            "gpu_chat.proxy.app:app",
            "--host", $ProxyHost,
            "--port", "$ProxyPort",
            "--log-level", "info"
        )
        if ($Reload) {
            $uvicornArgs += "--reload"
        }
        & $py @uvicornArgs
        exit $LASTEXITCODE
    }

    "status" {
        Write-Host "Checking proxy health at $proxyUrl/health ..." -ForegroundColor Cyan
        try {
            $health = Invoke-RestMethod -Uri "$proxyUrl/health" -TimeoutSec 3
            $health | ConvertTo-Json -Depth 5
        }
        catch {
            Write-Warning "Proxy is not reachable at $proxyUrl ($($_.Exception.Message))"
        }

        $models = Get-RegisteredModels -PyExe $py
        Write-Host "`nRegistered GPU character models:" -ForegroundColor Cyan
        if ($models.Count -eq 0) {
            Write-Host "  (none found — run '.\bin\gpu-chat.ps1 setup' first)" -ForegroundColor Yellow
        }
        else {
            foreach ($m in $models) {
                Write-Host "  - $m" -ForegroundColor Green
            }
        }
    }

    "chat" {
        $targetModel = $Model.Trim()
        if (-not $targetModel) {
            $registered = Get-RegisteredModels -PyExe $py
            if ($registered.Count -eq 0) {
                throw "No registered GPU character model found. Run '.\bin\gpu-chat.ps1 setup' or pass -Model <tag>."
            }
            if ($registered.Count -eq 1) {
                $targetModel = $registered[0]
            }
            else {
                Write-Host "Select a GPU character model:" -ForegroundColor Cyan
                for ($i = 0; $i -lt $registered.Count; $i++) {
                    Write-Host "  [$i] $($registered[$i])"
                }
                $selection = Read-Host "Enter number [0]"
                $idx = if ([string]::IsNullOrWhiteSpace($selection)) { 0 } else { [int]$selection }
                if ($idx -lt 0 -or $idx -ge $registered.Count) {
                    throw "Invalid selection index: $idx"
                }
                $targetModel = $registered[$idx]
            }
        }

        $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
        if (-not $ollamaCmd) {
            throw "Could not find 'ollama' in PATH. Install Ollama or add it to your PATH."
        }

        $env:OLLAMA_HOST = $proxyUrl
        Write-Host "Launching Ollama chat for '$targetModel' via proxy ($env:OLLAMA_HOST)..." -ForegroundColor Green
        & $ollamaCmd.Source run $targetModel
        exit $LASTEXITCODE
    }
}