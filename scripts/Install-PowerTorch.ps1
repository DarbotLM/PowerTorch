#Requires -Version 7.7

[CmdletBinding()]
param(
    [ValidateSet('Debug', 'Release')]
    [string]$Configuration = 'Release',
    [string]$InstallRoot = (Join-Path (
        [Environment]::GetFolderPath('MyDocuments')
    ) 'PowerShell\Modules'),
    [switch]$ManagedOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$moduleSource = Join-Path $repoRoot 'artifacts\module'

& (Join-Path $PSScriptRoot 'Build-PowerTorch.ps1') `
    -Configuration $Configuration `
    -OutputPath $moduleSource `
    -ManagedOnly:$ManagedOnly

$manifestPath = Join-Path $moduleSource 'PowerTorch.psd1'
$manifest = Test-ModuleManifest -Path $manifestPath
$versionRoot = Join-Path $InstallRoot "PowerTorch\$($manifest.Version)"
if (-not (Test-Path -LiteralPath $moduleSource -PathType Container) -or
    -not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "PowerTorch module output was not produced at $moduleSource."
}
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $versionRoot) | Out-Null
if (Test-Path -LiteralPath $versionRoot) {
    Remove-Item -LiteralPath $versionRoot -Recurse -Force
}
New-Item -ItemType Directory -Path $versionRoot | Out-Null
Copy-Item -Path (Join-Path $moduleSource '*') -Destination $versionRoot -Recurse -Force

[pscustomobject]@{
    Version = $manifest.Version
    ModulePath = $versionRoot
    CliPath = Join-Path $versionRoot 'bin\PowerTorch.Cli.exe'
}
