<#
    Genesis - preflight check.

    Verifies everything the falsification test needs, and names the exact fix
    for anything missing.

    Endpoint discovery mirrors llm_text.discover_endpoint() exactly:
        GENESIS_LLM_URL  ->  .llm_endpoint marker  ->  probe known ports
    The previous version hardcoded port 8080 and llama-server's /props, so it
    reported failure against Ollama or LM Studio no matter what the user set.

    Model discovery mirrors llm_text.discover_model(): ask /v1/models rather
    than sending a placeholder name. Sending "local" is what silently failed
    61/61 extraction calls -- llama-server ignores the field, Ollama 404s.
#>

$ErrorActionPreference = 'Continue'
$ProgressPreference    = 'SilentlyContinue'

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$fail = $false

function Ok ([string]$m) { Write-Host "  [ok] $m" -ForegroundColor Green }
function Bad([string]$m) { Write-Host "  [X]  $m" -ForegroundColor Red; $script:fail = $true }
function Note([string]$m){ Write-Host "  [!]  $m" -ForegroundColor Yellow }
function Say ([string]$m){ Write-Host "       $m" -ForegroundColor DarkGray }

Write-Host ''
Write-Host '  ==========================================' -ForegroundColor Cyan
Write-Host '    GENESIS - PREFLIGHT' -ForegroundColor Cyan
Write-Host '  ==========================================' -ForegroundColor Cyan
Write-Host ''

# --- Python ---------------------------------------------------------------
try {
    $v = (& python --version 2>&1) -join ' '
    if ($LASTEXITCODE -ne 0) { throw }
    Ok $v
} catch {
    Bad 'Python not found.'
    Say 'Install 3.11+ from python.org and tick "Add Python to PATH".'
}

# --- backup ---------------------------------------------------------------
if (Test-Path (Join-Path $Root 'backups')) {
    $n = @(Get-ChildItem (Join-Path $Root 'backups') -Directory -ErrorAction SilentlyContinue).Count
    Ok "backups\ exists ($n snapshot(s))"
} else {
    Bad 'NO BACKUP FOUND.'
    Say 'Run backup_genesis_data.bat first, then copy backups\ off this machine.'
    Say 'data\ is gitignored - those databases exist nowhere else.'
}

# --- v1 database ----------------------------------------------------------
$db = Join-Path $Root 'project-genesis\data\genesis_memory.db'
if (Test-Path $db) {
    Ok ("genesis_memory.db present ({0:N1} MB) - --corpus live will work" -f ((Get-Item $db).Length/1MB))
} else {
    Note 'genesis_memory.db not found - the live corpus will be skipped.'
    Say 'The designed corpus still runs, but it only measures a ceiling.'
}

# --- endpoint discovery ---------------------------------------------------
function Test-Endpoint([string]$base) {
    try {
        $r = Invoke-RestMethod "$base/v1/models" -TimeoutSec 4
        $id = $null
        if ($r.data -and $r.data.Count -gt 0) { $id = $r.data[0].id }
        return @{ ok = $true; model = $id }
    } catch { return @{ ok = $false } }
}

$base = $null; $model = $null; $how = ''

if ($env:GENESIS_LLM_URL) {
    $cand = ($env:GENESIS_LLM_URL -replace '/v1/chat/completions$','' -replace '/v1$','').TrimEnd('/')
    $probe = Test-Endpoint $cand
    if ($probe.ok) { $base = $cand; $model = $probe.model; $how = 'GENESIS_LLM_URL' }
    else { Note "GENESIS_LLM_URL is set to $cand but nothing answers there." }
}

if (-not $base) {
    $marker = Join-Path $Root '.llm_endpoint'
    if (Test-Path $marker) {
        $cand = ((Get-Content $marker -Raw).Trim() -replace '/v1/chat/completions$','' -replace '/v1$','').TrimEnd('/')
        $probe = Test-Endpoint $cand
        if ($probe.ok) { $base = $cand; $model = $probe.model; $how = '.llm_endpoint' }
    }
}

if (-not $base) {
    foreach ($p in @(@{n='Ollama';port=11434}, @{n='llama.cpp';port=8080}, @{n='LM Studio';port=1234})) {
        $cand = "http://127.0.0.1:$($p.port)"
        $probe = Test-Endpoint $cand
        if ($probe.ok) { $base = $cand; $model = $probe.model; $how = "auto-detected $($p.n)"; break }
    }
}

if ($base) {
    Ok "server responding at $base  ($how)"
    if ($model) { Ok "model available: $model" }
    else {
        Note 'server is up but lists no models.'
        Say 'Pull one, e.g.  ollama pull qwen3:8b'
    }
} else {
    Bad 'No model server reachable on ports 11434, 8080 or 1234.'
    Say 'Run start_llm.bat - it installs and starts one automatically.'
}

# --- does it actually generate? -------------------------------------------
if ($base -and $model) {
    try {
        $body = @{
            model       = $model          # the REAL name; "local" 404s on Ollama
            messages    = @(@{ role = 'user'; content = 'Reply with the single word: ready' })
            max_tokens  = 8
            temperature = 0
        } | ConvertTo-Json -Depth 5

        $r = Invoke-RestMethod "$base/v1/chat/completions" -Method Post `
                -Body $body -ContentType 'application/json' -TimeoutSec 180
        Ok "generation works -> $($r.choices[0].message.content.Trim())"
    } catch {
        Bad "server is up but generation failed: $($_.Exception.Message)"
        Say 'If the model is still loading, wait a minute and re-run.'
    }
}

# --- result ---------------------------------------------------------------
Write-Host ''
if ($fail) {
    Write-Host '  ==========================================' -ForegroundColor Red
    Write-Host '    NOT READY - fix the [X] items above' -ForegroundColor Red
    Write-Host '  ==========================================' -ForegroundColor Red
    exit 1
}

Write-Host '  ==========================================' -ForegroundColor Green
Write-Host '    READY' -ForegroundColor Green
Write-Host '  ==========================================' -ForegroundColor Green
Write-Host ''
Write-Host '    cd project-genesis' -ForegroundColor Yellow
Write-Host '    python falsification_test.py --corpus both' -ForegroundColor Yellow
Write-Host ''
if ($base) {
    Say "The test auto-discovers $base - no environment variable needed."
}
Write-Host ''
