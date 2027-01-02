#Requires -Version 7.7
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateScript({ Test-Path -LiteralPath $_ -PathType Leaf })]
    [string]$ActionPath,
    [Parameter(Mandatory)]
    [ValidateScript({ Test-Path -LiteralPath $_ -PathType Leaf })]
    [string]$WorkerPath,
    [string]$FonnxRoot = $env:FONNX_ROOT,
    [string]$SshHost,
    [string]$RemoteFonnxRoot
)

$ErrorActionPreference = 'Stop'
if (!$FonnxRoot) {
    $FonnxRoot = Join-Path (Split-Path -Parent $PSScriptRoot) '..\fonnx'
}
$FonnxRoot = (Resolve-Path -LiteralPath $FonnxRoot -ErrorAction Stop).Path
$module = Join-Path $FonnxRoot 'scripts\Fonnx.Dpu.psm1'
if (!(Test-Path -LiteralPath $module -PathType Leaf)) {
    throw "FONNX DPU module not found at $module. Set FONNX_ROOT."
}
Import-Module $module -Force

$json = Get-Content -LiteralPath $ActionPath -Raw
$worker = ConvertFrom-Json -AsHashtable -DateKind String (Get-Content -LiteralPath $WorkerPath -Raw)
if ($SshHost) {
    if (!$RemoteFonnxRoot) { throw '-RemoteFonnxRoot is required with -SshHost.' }
    Invoke-FonnxRemoteAction -Json $json -SshHost $SshHost -FonnxRoot $RemoteFonnxRoot -Worker $worker
} else {
    Invoke-FonnxAction -Json $json -Worker $worker
}
