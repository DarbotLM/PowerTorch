@echo off
setlocal
where pwsh >nul 2>&1 || (
  echo PowerShell 7+ is required to install PowerTorch.
  exit /b 9009
)
pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Install-PowerTorch.ps1" %*
exit /b %ERRORLEVEL%
