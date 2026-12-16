[CmdletBinding()]
param(
    [ValidateRange(128, 32768)]
    [int]$PromptTokens = 512,
    [ValidateRange(1, 4096)]
    [int]$GeneratedTokens = 64,
    [ValidateRange(1, 10)]
    [int]$Repetitions = 3,
    [ValidateRange(1, 256)]
    [int]$Threads = [Environment]::ProcessorCount,
    [string]$ModelPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$projectRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
if (-not $ModelPath) {
    $ModelPath = Join-Path $projectRoot `
        'artifacts\models\gemma4-e2b-q4\gemma-4-E2B_q4_0-it.gguf'
}
$bench = Join-Path $projectRoot `
    'artifacts\runtime\llama-cpp-b12894\llama-bench.exe'
if (-not (Test-Path -LiteralPath $bench -PathType Leaf) -or
    -not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
    throw 'Install Gemma 4 CPU assets before benchmarking.'
}

$reportDirectory = Join-Path $projectRoot 'artifacts\benchmarks'
New-Item -ItemType Directory -Path $reportDirectory -Force | Out-Null
$timestamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$jsonPath = Join-Path $reportDirectory "gemma4-e2b-cpu-$timestamp.json"
& $bench `
    --model $ModelPath `
    --threads $Threads `
    --n-gpu-layers 0 `
    --n-prompt $PromptTokens `
    --n-gen $GeneratedTokens `
    --repetitions $Repetitions `
    --output json |
    Set-Content -LiteralPath $jsonPath -Encoding utf8
if ($LASTEXITCODE -ne 0) {
    throw "llama-bench failed with exit code $LASTEXITCODE."
}
Get-Content -LiteralPath $jsonPath -Raw
