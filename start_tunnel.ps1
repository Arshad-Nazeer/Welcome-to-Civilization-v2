<#
.SYNOPSIS
    Starts the local FastAPI backend (port 8000) and exposes it via Cloudflare Tunnel.
.DESCRIPTION
    - If a Named Tunnel config exists at ~/.cloudflared/config.yml (or -TunnelName is given),
      runs that named tunnel for a permanent custom hostname.
    - Otherwise runs a free Quick Tunnel (trycloudflare.com URL) against http://127.0.0.1:8000.
#>
param(
    [string]$TunnelName = ""
)

$ErrorActionPreference = "Stop"
$rootDir = $PSScriptRoot
$pythonPath = Join-Path $rootDir ".venv\Scripts\python.exe"

if (-not (Test-Path $pythonPath)) {
    Write-Host "Error: Python virtual environment not found at $pythonPath" -ForegroundColor Red
    exit 1
}

# Locate cloudflared.exe (PATH or standard Program Files install locations)
$cfCmd = Get-Command cloudflared -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $cfCmd) {
    $candidates = @(
        "C:\Program Files (x86)\cloudflared\cloudflared.exe",
        "C:\Program Files\cloudflared\cloudflared.exe",
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links\cloudflared.exe"
    )
    $cfCmd = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $cfCmd) {
    Write-Host "Error: cloudflared.exe not found. Install via: winget install --id Cloudflare.cloudflared -e" -ForegroundColor Red
    exit 1
}

Write-Host "[1/2] Launching FastAPI Backend on http://127.0.0.1:8000..." -ForegroundColor Yellow
$backendCmd = "cd '$rootDir'; `$Host.UI.RawUI.WindowTitle = 'WTC — FastAPI Backend (Port 8000)'; & '$pythonPath' -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $backendCmd

# Wait briefly for backend to begin initializing
Start-Sleep -Seconds 3

$cfConfig = Join-Path $env:USERPROFILE ".cloudflared\config.yml"
if ($TunnelName) {
    Write-Host "[2/2] Starting Cloudflare Named Tunnel '$TunnelName'..." -ForegroundColor Cyan
    & $cfCmd tunnel run $TunnelName
} elseif (Test-Path $cfConfig) {
    Write-Host "[2/2] Starting Cloudflare Named Tunnel using $cfConfig..." -ForegroundColor Cyan
    & $cfCmd tunnel --config $cfConfig run
} else {
    Write-Host "[2/2] Starting Cloudflare Quick Tunnel -> http://127.0.0.1:8000..." -ForegroundColor Cyan
    Write-Host "Copy the https://*.trycloudflare.com URL below into frontend/vercel.json." -ForegroundColor Green
    & $cfCmd tunnel --url http://127.0.0.1:8000
}
