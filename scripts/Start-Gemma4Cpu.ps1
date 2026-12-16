[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)]
    [int]$Port = 8088,
    [ValidateRange(1, 256)]
    [int]$Threads = [Environment]::ProcessorCount,
    [ValidateRange(512, 131072)]
    [int]$ContextLength = 8192,
    [string]$ModelPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$projectRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
if (-not $ModelPath) {
    $ModelPath = Join-Path $projectRoot `
        'artifacts\models\gemma4-e2b-q4\gemma-4-E2B_q4_0-it.gguf'
}
$server = Join-Path $projectRoot `
    'artifacts\runtime\llama-cpp-b12894\llama-server.exe'
if (-not (Test-Path -LiteralPath $server -PathType Leaf) -or
    -not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
    throw 'Install Gemma 4 CPU assets with scripts\Install-PowerTorchModels.ps1 -Model Gemma4Cpu.'
}

$existing = Get-NetTCPConnection -LocalPort $Port -State Listen `
    -ErrorAction SilentlyContinue
if ($existing) {
    throw "Port $Port is already listening. Choose another -Port."
}

$logDirectory = Join-Path $projectRoot 'artifacts\logs'
New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
$stdout = Join-Path $logDirectory 'gemma4-llama-server.stdout.log'
$stderr = Join-Path $logDirectory 'gemma4-llama-server.stderr.log'
$arguments = @(
    '-m', ('"{0}"' -f (Resolve-Path -LiteralPath $ModelPath).Path),
    '--alias', 'gemma-4-E2B_q4_0-it',
    '--host', '127.0.0.1',
    '--port', $Port,
    '--ctx-size', $ContextLength,
    '--threads', $Threads,
    '--n-gpu-layers', 0,
    '--jinja',
    '--no-warmup'
)
$process = Start-Process -FilePath $server `
    -WindowStyle Hidden `
    -ArgumentList $arguments `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr `
    -PassThru

for ($attempt = 0; $attempt -lt 120; $attempt++) {
    Start-Sleep -Milliseconds 1000
    if ($process.HasExited) {
        throw "Gemma 4 server exited $($process.ExitCode). See $stderr."
    }
    try {
        $health = Invoke-RestMethod `
            -Uri "http://127.0.0.1:$Port/health" `
            -TimeoutSec 2
        if ($health.status -eq 'ok') {
            [pscustomobject]@{
                ProcessId = $process.Id
                Endpoint = "http://127.0.0.1:$Port"
                OpenAIBaseUrl = "http://127.0.0.1:$Port/v1"
                Alias = 'gemma-4-E2B_q4_0-it'
                Model = (Resolve-Path -LiteralPath $ModelPath).Path
                Threads = $Threads
                ContextLength = $ContextLength
                Stdout = $stdout
                Stderr = $stderr
            }
            return
        }
    }
    catch {
        # Startup is asynchronous; keep polling until the bounded timeout.
    }
}

Stop-Process -Id $process.Id -Force
throw "Gemma 4 server did not become healthy on port $Port. See $stderr."
