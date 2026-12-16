[CmdletBinding()]
param(
    [ValidateSet(
        'All',
        'RapidOcr',
        'FlorenceOnnx',
        'OmniParserFlorence',
        'OmniParserOnnx',
        'Gemma4Cpu')]
    [string]$Model = 'All',
    [switch]$ConvertFlorence31,
    [switch]$BuildOmniParserOnnx
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$projectRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
$manifest = Get-Content (Join-Path $projectRoot 'assets\models\model-manifest.json') -Raw |
    ConvertFrom-Json
$ids = switch ($Model) {
    'RapidOcr' { @('rapidocr-ppocrv6') }
    'FlorenceOnnx' { @('florence2-base-ft-q4') }
    'OmniParserFlorence' { @('omniparser-icon-caption-source') }
    'OmniParserOnnx' {
        @('omniparser-icon-caption-source', 'florence2-fp32-graph-source')
    }
    'Gemma4Cpu' {
        @('llama-cpp-win-cpu-x64', 'gemma4-e2b-q4')
    }
    default {
        @('rapidocr-ppocrv6', 'florence2-base-ft-q4', 'omniparser-icon-caption-source')
    }
}
if ($BuildOmniParserOnnx) {
    $ids = @($ids) + 'omniparser-icon-caption-source' + 'florence2-fp32-graph-source'
} elseif ($ConvertFlorence31) {
    $ids = @($ids) + 'omniparser-icon-caption-source'
}

foreach ($asset in $manifest.assets) {
    if ($ids -notcontains $asset.id) {
        continue
    }
    $path = Join-Path $projectRoot $asset.path
    if ((Test-Path -LiteralPath $path -PathType Leaf) -and
        (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -eq $asset.sha256) {
        Write-Output "verified $($asset.id) $path"
        continue
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $path) | Out-Null
    $temporary = $path + '.download'
    try {
        Invoke-WebRequest -Uri $asset.url -OutFile $temporary
        $hash = (Get-FileHash -LiteralPath $temporary -Algorithm SHA256).Hash
        if ($hash -ne $asset.sha256) {
            throw "Hash mismatch for $($asset.id): expected $($asset.sha256), got $hash."
        }
        Move-Item -LiteralPath $temporary -Destination $path -Force
    }
    finally {
        Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
    }
}

if ($ids -contains 'llama-cpp-win-cpu-x64') {
    $zip = Join-Path $projectRoot 'artifacts\runtime\llama-b12894-bin-win-cpu-x64.zip'
    $runtime = Join-Path $projectRoot 'artifacts\runtime\llama-cpp-b12894'
    if (-not (Test-Path -LiteralPath (Join-Path $runtime 'llama-server.exe'))) {
        New-Item -ItemType Directory -Path $runtime -Force | Out-Null
        Expand-Archive -LiteralPath $zip -DestinationPath $runtime -Force
    }
}

$florence = Join-Path $projectRoot 'artifacts\models\florence2-base-ft-q4'
$support = Join-Path $projectRoot 'assets\models\florence31'
if ($Model -in @('All', 'FlorenceOnnx')) {
    foreach ($name in @(
        'config.json',
        'tokenizer.json',
        'tokenizer_config.json',
        'preprocessor_config.json',
        'generation_config.json'
    )) {
        Copy-Item -LiteralPath (Join-Path $support $name) `
            -Destination (Join-Path $florence $name) -Force
    }
}

if ($BuildOmniParserOnnx) {
    $ConvertFlorence31 = $true
}

if ($ConvertFlorence31) {
    $source = Join-Path $projectRoot `
        'artifacts\models\omniparser-icon-caption-source\model.safetensors'
    $provenance = Join-Path $support 'PROVENANCE.json'
    $output = Join-Path $projectRoot `
        'artifacts\models\florence31-icon-caption\model.safetensors'
    $cli = Join-Path $projectRoot 'artifacts\module\bin\PowerTorch.Cli.exe'
    if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) {
        throw "Run scripts\Build-PowerTorch.ps1 before -ConvertFlorence31."
    }
    if (Test-Path -LiteralPath $output -PathType Leaf) {
        throw "Refusing to overwrite existing Florence 3.1 output: $output"
    }
    & $cli florence-convert $source $provenance $output
    if ($LASTEXITCODE -ne 0) {
        throw "Native Florence 3.1 conversion failed with exit code $LASTEXITCODE."
    }
}

if ($BuildOmniParserOnnx) {
    $cli = Join-Path $projectRoot 'artifacts\module\bin\PowerTorch.Cli.exe'
    $sourceDirectory = Join-Path $projectRoot `
        'artifacts\models\florence2-omniparser-fp32-source'
    $checkpoint = Join-Path $projectRoot `
        'artifacts\models\florence31-icon-caption\model.safetensors'
    $targetDirectory = Join-Path $projectRoot `
        'artifacts\models\florence31-omniparser-onnx'
    New-Item -ItemType Directory -Path $targetDirectory -Force | Out-Null
    foreach ($name in @(
        'vision_encoder.onnx',
        'embed_tokens.onnx',
        'encoder_model.onnx',
        'decoder_model.onnx'
    )) {
        $destination = Join-Path $targetDirectory $name
        if (Test-Path -LiteralPath $destination -PathType Leaf) {
            throw "Refusing to overwrite existing tuned ONNX graph: $destination"
        }
        & $cli florence-onnx-convert `
            (Join-Path $sourceDirectory $name) `
            $checkpoint `
            $destination `
            --provenance `
            (Join-Path $support 'PROVENANCE.json')
        if ($LASTEXITCODE -ne 0) {
            throw "Native Florence ONNX injection failed with exit code $LASTEXITCODE."
        }
    }
    foreach ($name in @(
        'config.json',
        'tokenizer.json',
        'tokenizer_config.json',
        'preprocessor_config.json',
        'generation_config.json'
    )) {
        Copy-Item -LiteralPath (Join-Path $support $name) `
            -Destination (Join-Path $targetDirectory $name) -Force
    }
}
