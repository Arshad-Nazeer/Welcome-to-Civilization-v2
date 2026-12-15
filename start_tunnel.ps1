<#
.SYNOPSIS
    One-step launcher for the live Vercel-connected backend:
    1. Ensures FastAPI (port 8000) is running locally (reuses existing instance if healthy).
    2. Opens a free HTTPS tunnel (SSH localhost.run by default, or Cloudflare Named/Quick tunnel).
    3. Automatically updates frontend/vercel.json with the new tunnel URL.
    4. Runs `vercel --prod` to point https://frontend-gold-omega-86.vercel.app to the live tunnel.
#>
param(
    [string]$TunnelName = "",
    [ValidateSet("auto", "ssh", "cloudflare")]
    [string]$Mode = "auto",
    [switch]$SkipVercelDeploy
)

$ErrorActionPreference = "Stop"
$rootDir = $PSScriptRoot
$pythonPath = Join-Path $rootDir ".venv\Scripts\python.exe"
$frontendDir = Join-Path $rootDir "frontend"
$vercelJsonPath = Join-Path $frontendDir "vercel.json"
$tunnelLog = Join-Path $env:TEMP "wtc_tunnel.log"

if (-not (Test-Path $pythonPath)) {
    Write-Host "Error: Python virtual environment not found at $pythonPath" -ForegroundColor Red
    exit 1
}

function Test-BackendHealthy {
    try {
        $h = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 2
        return ($h.models_available -gt 0)
    } catch {
        return $false
    }
}

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Welcome to Civilization — Live Backend + Tunnel Setup" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Start FastAPI backend if not already healthy
if (Test-BackendHealthy) {
    Write-Host "[1/4] FastAPI Backend is already running on http://127.0.0.1:8000" -ForegroundColor Green
} else {
    Write-Host "[1/4] Starting FastAPI Backend on http://127.0.0.1:8000..." -ForegroundColor Yellow
    $backendCmd = "cd '$rootDir'; `$Host.UI.RawUI.WindowTitle = 'WTC — FastAPI Backend (Port 8000)'; & '$pythonPath' -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
    Start-Process powershell -ArgumentList "-NoExit", "-Command", $backendCmd

    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 1
        if (Test-BackendHealthy) {
            $ready = $true
            break
        }
    }
    if (-not $ready) {
        Write-Host "Error: Backend did not become healthy within 60s. Check the Backend PowerShell window." -ForegroundColor Red
        exit 1
    }
    Write-Host "[1/4] FastAPI Backend ready (models loaded)." -ForegroundColor Green
}

# Locate cloudflared if present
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

# Named tunnel mode (permanent hostname, no vercel.json update needed unless changed)
if (($TunnelName -or (Test-Path $cfConfig)) -and $Mode -ne "ssh" -and $cfCmd) {
    Write-Host "[2/4] Starting Cloudflare Named Tunnel..." -ForegroundColor Cyan
    if ($TunnelName) {
        & $cfCmd tunnel run $TunnelName
    } else {
        & $cfCmd tunnel --config $cfConfig run
    }
    exit $LASTEXITCODE
}

# 2. Start tunnel process (SSH localhost.run by default, or cloudflared quick tunnel)
$tunnelErr = Join-Path $env:TEMP "wtc_tunnel_err.log"
if (Test-Path $tunnelLog) { Remove-Item $tunnelLog -Force -ErrorAction SilentlyContinue }
if (Test-Path $tunnelErr) { Remove-Item $tunnelErr -Force -ErrorAction SilentlyContinue }

$tunnelProc = $null
if ($Mode -eq "cloudflare" -and $cfCmd) {
    Write-Host "[2/4] Starting Cloudflare Quick Tunnel -> http://127.0.0.1:8000..." -ForegroundColor Yellow
    $tunnelProc = Start-Process -FilePath $cfCmd -ArgumentList "tunnel","--url","http://127.0.0.1:8000","--logfile",$tunnelLog -PassThru -NoNewWindow
} else {
    Write-Host "[2/4] Starting SSH HTTPS Tunnel (localhost.run) -> http://127.0.0.1:8000..." -ForegroundColor Yellow
    $tunnelProc = Start-Process -FilePath "ssh.exe" -ArgumentList "-o","StrictHostKeyChecking=no","-o","ServerAliveInterval=30","-R","80:127.0.0.1:8000","nokey@localhost.run" -RedirectStandardOutput $tunnelLog -RedirectStandardError $tunnelErr -PassThru -NoNewWindow
}

try {
    # 3. Wait for public HTTPS tunnel URL
    $tunnelUrl = $null
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        $outText = if (Test-Path $tunnelLog) { Get-Content $tunnelLog -Raw -ErrorAction SilentlyContinue } else { "" }
        $errText = if (Test-Path $tunnelErr) { Get-Content $tunnelErr -Raw -ErrorAction SilentlyContinue } else { "" }
        $content = "$outText`n$errText"
        if ($content -match '(https://[a-zA-Z0-9-]+\.(?:app\.lhr\.life|lhr\.life|trycloudflare\.com))') {
            $tunnelUrl = $matches[1]
            break
        }
        if ($tunnelProc.HasExited) {
            Write-Host "Error: Tunnel process exited unexpectedly. Check $tunnelLog and $tunnelErr" -ForegroundColor Red
            exit 1
        }
    }

    if (-not $tunnelUrl) {
        Write-Host "Error: Could not detect tunnel URL within 30s. Check $tunnelLog" -ForegroundColor Red
        exit 1
    }

    Write-Host "[2/4] Tunnel live at: $tunnelUrl" -ForegroundColor Green

    # 4. Update frontend/vercel.json (BOM-free UTF-8)
    Write-Host "[3/4] Updating frontend/vercel.json..." -ForegroundColor Yellow
    $vercelCfg = @{
        '$schema' = "https://openapi.vercel.sh/vercel.json"
        rewrites  = @(
            @{ source = "/api/(.*)";    destination = "$tunnelUrl/api/`$1" },
            @{ source = "/static/(.*)"; destination = "$tunnelUrl/static/`$1" },
            @{ source = "/(.*)";        destination = "/index.html" }
        )
    } | ConvertTo-Json -Depth 4
    [System.IO.File]::WriteAllText($vercelJsonPath, $vercelCfg + "`n", [System.Text.UTF8Encoding]::new($false))

    # 5. Redeploy Vercel production alias to point to the new tunnel URL
    if (-not $SkipVercelDeploy) {
        Write-Host "[4/4] Updating Vercel production proxy..." -ForegroundColor Yellow
        Push-Location $frontendDir
        try {
            & npx --yes vercel --prod --yes
            if ($LASTEXITCODE -ne 0) {
                throw "Vercel deploy exited with code $LASTEXITCODE"
            }
        } finally {
            Pop-Location
        }
    }

    Write-Host ""
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host "  READY! Keep this window open while using the web app." -ForegroundColor Green
    Write-Host "  Frontend URL: https://frontend-gold-omega-86.vercel.app" -ForegroundColor White
    Write-Host "  Tunnel URL:   $tunnelUrl" -ForegroundColor Gray
    Write-Host "  Local API:    http://127.0.0.1:8000" -ForegroundColor Gray
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host "Press Ctrl+C to stop the tunnel." -ForegroundColor DarkGray

    $tunnelProc.WaitForExit()
} finally {
    if ($tunnelProc -and -not $tunnelProc.HasExited) {
        Stop-Process -Id $tunnelProc.Id -Force -ErrorAction SilentlyContinue
    }
}
