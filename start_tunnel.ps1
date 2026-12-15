<#
.SYNOPSIS
    Starts the local FastAPI backend (port 8000) and exposes it via an HTTPS tunnel.
.DESCRIPTION
    - If a Cloudflare Named Tunnel config exists at ~/.cloudflared/config.yml (or -TunnelName is given),
      runs that named tunnel for a permanent custom hostname.
    - If -Mode ssh is passed (or cloudflared quick tunnel is blocked by your ISP),
      uses localhost.run over OpenSSH (`ssh -R 80:127.0.0.1:8000 nokey@localhost.run`).
    - Otherwise runs a Cloudflare Quick Tunnel (`cloudflared tunnel --url http://127.0.0.1:8000`).
#>
param(
    [string]$TunnelName = "",
    [ValidateSet("auto", "cloudflare", "ssh")]
    [string]$Mode = "auto"
)

$ErrorActionPreference = "Stop"
$rootDir = $PSScriptRoot
$pythonPath = Join-Path $rootDir ".venv\Scripts\python.exe"

if (-not (Test-Path $pythonPath)) {
    Write-Host "Error: Python virtual environment not found at $pythonPath" -ForegroundColor Red
    exit 1
}

Write-Host "[1/2] Launching FastAPI Backend on http://127.0.0.1:8000..." -ForegroundColor Yellow
$backendCmd = "cd '$rootDir'; `$Host.UI.RawUI.WindowTitle = 'WTC — FastAPI Backend (Port 8000)'; & '$pythonPath' -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $backendCmd

Start-Sleep -Seconds 3

if ($Mode -eq "ssh") {
    Write-Host "[2/2] Starting SSH HTTPS Tunnel (localhost.run) -> http://127.0.0.1:8000..." -ForegroundColor Cyan
    ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -R 80:127.0.0.1:8000 nokey@localhost.run
    exit $LASTEXITCODE
}

$cfCmd = Get-Command cloudflared -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $cfCmd) {
    $candidates = @(
        "C:\Program Files (x86)\cloudflared\cloudflared.exe",
        "C:\Program Files\cloudflared\cloudflared.exe",
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links\cloudflared.exe"
    )
    $cfCmd = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}

$cfConfig = Join-Path $env:USERPROFILE ".cloudflared\config.yml"
if ($TunnelName -and $cfCmd) {
    Write-Host "[2/2] Starting Cloudflare Named Tunnel '$TunnelName'..." -ForegroundColor Cyan
    & $cfCmd tunnel run $TunnelName
} elseif ((Test-Path $cfConfig) -and $cfCmd) {
    Write-Host "[2/2] Starting Cloudflare Named Tunnel using $cfConfig..." -ForegroundColor Cyan
    & $cfCmd tunnel --config $cfConfig run
} elseif ($Mode -eq "cloudflare" -and $cfCmd) {
    Write-Host "[2/2] Starting Cloudflare Quick Tunnel -> http://127.0.0.1:8000..." -ForegroundColor Cyan
    & $cfCmd tunnel --url http://127.0.0.1:8000
} else {
    Write-Host "[2/2] Starting free SSH HTTPS Tunnel (localhost.run) -> http://127.0.0.1:8000..." -ForegroundColor Cyan
    Write-Host "If your tunnel URL changes, update frontend/vercel.json and run: cd frontend; npx vercel --prod" -ForegroundColor Green
    ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -R 80:127.0.0.1:8000 nokey@localhost.run
}
