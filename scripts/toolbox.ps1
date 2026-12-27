[CmdletBinding()]
param(
    [ValidateSet('Help','Install','Check','Launch')]
    [string]$Action = 'Help',
    [string]$CheckpointPath,
    [string]$OcrDetectorPath,
    [switch]$SkipDirectML
)

$ErrorActionPreference = 'Stop'
switch ($Action) {
    Help { 'toolbox.ps1 -Action Install | Check | Launch. Check accepts -CheckpointPath, -OcrDetectorPath, and -SkipDirectML.' }
    Install { & "$PSScriptRoot/Build-PowerTorch.ps1" -Configuration Release }
    Check { & "$PSScriptRoot/Test-PowerTorch.ps1" -Configuration Release -CheckpointPath $CheckpointPath -OcrDetectorPath $OcrDetectorPath -SkipDirectML:$SkipDirectML }
    Launch {
        Import-Module "$PSScriptRoot/../artifacts/module/PowerTorch.psd1" -Force
        Get-PowerTorchInfo
    }
}
