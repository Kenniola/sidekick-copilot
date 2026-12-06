# Sidekick — Windows Bootstrap Installer
# One-liner: irm https://raw.githubusercontent.com/Kenniola/sidekick-copilot/main/sidekick/install.ps1 | iex
#
# What this does:
#   1. Installs uv (fast Python package manager) if missing
#   2. Installs sidekick-copilot into an isolated uv tool environment
#   3. Runs `sidekick init` to scaffold config, register MCP, install VS Code extension

param(
    # Install extras: 'live' is the default (and only) feature set — local Whisper STT.
    # Azure Speech support was removed in v0.3.0 (see CHANGELOG).
    [ValidateSet('live')]
    [string]$Features = 'live'
)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "=== Sidekick Installer ===" -ForegroundColor Cyan
Write-Host ""

# --- ARM64 compatibility check ---
$arch = $env:PROCESSOR_ARCHITECTURE
$PythonFlag = @()  # extra args for uv tool install
if ($arch -eq 'ARM64') {
    # faster-whisper / CTranslate2 only ship x64 wheels. Windows ARM64 runs x64
    # apps via emulation, so we install with x64 Python.
    Write-Host "[i] ARM64 detected - installing with x64 Python for compatibility." -ForegroundColor Yellow
    $PythonFlag = @("--python", "cpython-3.11-windows-x86_64")
}

# --- Step 1: Ensure uv is installed ---
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    Write-Host "Installing uv (Python package manager)..." -ForegroundColor Yellow
    irm https://astral.sh/uv/install.ps1 | iex
    # Refresh PATH so uv is available immediately
    $env:PATH = [System.Environment]::GetEnvironmentVariable("PATH", "Machine") + ";" +
                 [System.Environment]::GetEnvironmentVariable("PATH", "User") + ";" +
                 "$env:USERPROFILE\.local\bin"
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $uvCmd) {
        Write-Host "[X] uv install failed. Install manually: https://docs.astral.sh/uv/" -ForegroundColor Red
        exit 1
    }
    Write-Host "[OK] uv installed" -ForegroundColor Green
} else {
    Write-Host "[OK] uv found: $(uv --version)" -ForegroundColor Green
}

# --- Step 2: Ensure GitHub CLI is installed ---
$ghCmd = Get-Command gh -ErrorAction SilentlyContinue
if (-not $ghCmd) {
    Write-Host "Installing GitHub CLI..." -ForegroundColor Yellow
    $hasWinget = Get-Command winget -ErrorAction SilentlyContinue
    if ($hasWinget) {
        winget install --id GitHub.cli --accept-package-agreements --accept-source-agreements
        # Refresh PATH
        $env:PATH = [System.Environment]::GetEnvironmentVariable("PATH", "Machine") + ";" +
                     [System.Environment]::GetEnvironmentVariable("PATH", "User")
        $ghCmd = Get-Command gh -ErrorAction SilentlyContinue
    }
    if (-not $ghCmd) {
        Write-Host "[X] Could not install GitHub CLI automatically." -ForegroundColor Red
        Write-Host "    Install from: https://cli.github.com" -ForegroundColor Yellow
        exit 1
    }
    Write-Host "[OK] GitHub CLI installed" -ForegroundColor Green
    Write-Host ""
    Write-Host "[!] Run 'gh auth login' now to authenticate, then re-run this installer." -ForegroundColor Yellow
    exit 0
} else {
    # Check if authenticated (guard PS 5.1: redirected native stderr triggers Stop)
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $ghToken = gh auth token 2>&1
        $ghExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEAP
    }
    if ($ghExit -ne 0) {
        Write-Host "[!] GitHub CLI found but not logged in." -ForegroundColor Yellow
        Write-Host "    Run 'gh auth login' first, then re-run this installer." -ForegroundColor Yellow
        exit 1
    }
    Write-Host "[OK] GitHub CLI authenticated" -ForegroundColor Green
}

# --- Step 2b: Auto-inherit corporate PyPI mirror from pip (if configured) ---
# On managed laptops where public PyPI (files.pythonhosted.org) is blocked,
# IT often deploys index-url into C:\ProgramData\pip\pip.ini (even when pip
# itself is not installed) or user pip config, while uv is unconfigured.
# Check pip.ini files first, then fall back to `pip config get`.
$uvToml = Join-Path $env:APPDATA "uv\uv.toml"
$hasUvIndex = [bool]$env:UV_INDEX_URL
if (-not $hasUvIndex -and (Test-Path $uvToml)) {
    if ((Get-Content $uvToml -Raw -ErrorAction SilentlyContinue) -match '(?m)^\s*index-url\s*=') {
        $hasUvIndex = $true
    }
}
if (-not $hasUvIndex) {
    $pipIndex = ""
    $pipIniPaths = @(
        (Join-Path $env:APPDATA "pip\pip.ini"),
        (Join-Path $env:USERPROFILE "pip\pip.ini"),
        (Join-Path $env:ProgramData "pip\pip.ini")
    )
    foreach ($ini in $pipIniPaths) {
        if ($ini -and (Test-Path $ini)) {
            $rawIni = Get-Content $ini -Raw -ErrorAction SilentlyContinue
            if ($rawIni -match '(?m)^\s*index-url\s*=\s*(\S+)') {
                $pipIndex = $Matches[1].Trim()
                break
            }
        }
    }
    if (-not $pipIndex -and (Get-Command pip -ErrorAction SilentlyContinue)) {
        $prevEAP = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $rawPipIndex = pip config get global.index-url 2>$null
            if ($LASTEXITCODE -eq 0 -and $rawPipIndex) {
                $pipIndex = ($rawPipIndex | Out-String).Trim()
            }
        } catch {
            $pipIndex = ""
        } finally {
            $ErrorActionPreference = $prevEAP
        }
    }
    if ($pipIndex -and $pipIndex -match '^https?://' -and $pipIndex -notmatch 'pypi\.org') {
        Write-Host "[i] Detected corporate PyPI mirror: $pipIndex" -ForegroundColor Yellow
        $env:UV_INDEX_URL = $pipIndex
        New-Item -ItemType Directory -Force -Path (Split-Path $uvToml) | Out-Null
        if (Test-Path $uvToml) {
            Add-Content -Path $uvToml -Value "`nindex-url = `"$pipIndex`"" -Encoding utf8
        } else {
            Set-Content -Path $uvToml -Value "index-url = `"$pipIndex`"" -Encoding utf8
        }
    }
}

# --- Step 3: Install sidekick via uv tool ---
# Distribution: public Git repo. Install needs an authenticated `git` (the
# GitHub CLI auth above covers HTTPS via the credential helper). Override with
# the SIDEKICK_REPO_URL env var if the repo location moves.
$RepoUrl = if ($env:SIDEKICK_REPO_URL) {
    $env:SIDEKICK_REPO_URL
} else {
    "git+https://github.com/Kenniola/sidekick-copilot.git#subdirectory=sidekick"
}

Write-Host "Installing sidekick-copilot[$Features]..."
$installPkg = "sidekick-copilot[$Features] @ $RepoUrl"
uv tool install $installPkg --force @PythonFlag
if ($LASTEXITCODE -ne 0) {
    Write-Host "[X] uv tool install failed" -ForegroundColor Red
    exit 1
}
Write-Host "[OK] sidekick-copilot installed" -ForegroundColor Green

# --- Step 4: Run sidekick init ---
Write-Host ""
sidekick init

# If VS Code is already running, its active Agent Host session won't know
# about newly added MCP configs until reloaded (otherwise clicking Start
# fails with "has no installed config to restart").
if (Get-Process -Name "Code" -ErrorAction SilentlyContinue) {
    Write-Host ""
    Write-Host "[!] VS Code is currently running." -ForegroundColor Yellow
    Write-Host "    Reload or restart VS Code (Ctrl+Shift+P -> 'Developer: Reload Window')" -ForegroundColor Yellow
    Write-Host "    and open a new chat so it auto-starts the Sidekick MCP server." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "=== Installation complete ===" -ForegroundColor Cyan
Write-Host ""
