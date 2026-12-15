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
Write-Host "  Welcome to Civilization - Live Backend + Tunnel Setup" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Start FastAPI backend if not already healthy
if (Test-BackendHealthy) {
    Write-Host "[1/4] FastAPI Backend is already running on http://127.0.0.1:8000" -ForegroundColor Green
} else {
    Write-Host "[1/4] Starting FastAPI Backend on http://127.0.0.1:8000..." -ForegroundColor Yellow
    $backendCmd = "cd '$rootDir'; `$Host.UI.RawUI.WindowTitle = 'WTC - FastAPI Backend (Port 8000)'; & '$pythonPath' -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"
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

# Named tunnel mode (permanent hostname)
if (($TunnelName -or (Test-Path $cfConfig)) -and $Mode -ne "ssh" -and $cfCmd) {
    Write-Host "[2/4] Starting Cloudflare Named Tunnel..." -ForegroundColor Cyan
    if ($TunnelName) {
        & $cfCmd tunnel run $TunnelName
    } else {
        & $cfCmd tunnel --config $cfConfig run
    }
    exit $LASTEXITCODE
}

# 2. Start tunnel process with direct stream reading (no file buffering)
$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.CreateNoWindow = $true

$useCloudflare = ($Mode -eq "cloudflare" -and $cfCmd)
if ($useCloudflare) {
    Write-Host "[2/4] Starting Cloudflare Quick Tunnel -> http://127.0.0.1:8000..." -ForegroundColor Yellow
    $psi.FileName = $cfCmd
    $psi.Arguments = "tunnel --url http://127.0.0.1:8000"
} else {
    Write-Host "[2/4] Starting SSH HTTPS Tunnel (localhost.run) -> http://127.0.0.1:8000..." -ForegroundColor Yellow
    $psi.FileName = "ssh.exe"
    $psi.Arguments = "-o StrictHostKeyChecking=no -o ServerAliveInterval=30 -R 80:127.0.0.1:8000 nokey@localhost.run -- --output json"
}

$tunnelProc = [System.Diagnostics.Process]::Start($psi)
$errQueue = [System.Collections.Concurrent.ConcurrentQueue[string]]::new()
$errSub = Register-ObjectEvent -InputObject $tunnelProc -EventName ErrorDataReceived -Action {
    if ($EventArgs.Data) { $Event.MessageData.Enqueue($EventArgs.Data) }
} -MessageData $errQueue
$tunnelProc.BeginErrorReadLine()

try {
    $tunnelUrl = $null
    $deadline = (Get-Date).AddSeconds(30)

    if ($useCloudflare) {
        while ((Get-Date) -lt $deadline -and -not $tunnelProc.HasExited) {
            $errLine = $null
            if ($errQueue.TryDequeue([ref]$errLine)) {
                if ($errLine -match '(https://[a-zA-Z0-9-]+\.trycloudflare\.com)') {
                    $tunnelUrl = $matches[1]
                    break
                }
            } else {
                Start-Sleep -Milliseconds 200
            }
        }
    } else {
        while ((Get-Date) -lt $deadline -and -not $tunnelProc.HasExited) {
            $line = $tunnelProc.StandardOutput.ReadLine()
            if ($null -eq $line) { break }
            try {
                $evt = $line | ConvertFrom-Json -ErrorAction Stop
                if ($evt.data -and $evt.data.address) {
                    $tunnelUrl = "https://$($evt.data.address)"
                    break
                }
            } catch {
                if ($line -match '(https://[a-zA-Z0-9-]+\.(?:app\.lhr\.life|lhr\.life))') {
                    $tunnelUrl = $matches[1]
                    break
                }
            }
        }
    }

    if (-not $tunnelUrl) {
        $errDump = @()
        $tmp = $null
        while ($errQueue.TryDequeue([ref]$tmp)) { $errDump += $tmp }
        Write-Host "Error: Could not detect tunnel URL." -ForegroundColor Red
        if ($errDump.Count -gt 0) {
            Write-Host ($errDump -join "`n") -ForegroundColor DarkRed
        }
        exit 1
    }

    Write-Host "[2/4] Tunnel live at: $tunnelUrl" -ForegroundColor Green

    # 3. Update frontend/vercel.json (BOM-free UTF-8)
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

    # 4. Redeploy Vercel production alias from repo root (matches rootDirectory=frontend)
    if (-not $SkipVercelDeploy) {
        Write-Host "[4/4] Updating Vercel production proxy..." -ForegroundColor Yellow
        Push-Location $rootDir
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

    # Drain stdout so SSH pipe never stalls while running
    while (-not $tunnelProc.HasExited) {
        $null = $tunnelProc.StandardOutput.ReadLine()
    }
} finally {
    Unregister-Event -SubscriptionId $errSub.Id -ErrorAction SilentlyContinue
    if ($tunnelProc -and -not $tunnelProc.HasExited) {
        $tunnelProc.Kill()
    }
}
