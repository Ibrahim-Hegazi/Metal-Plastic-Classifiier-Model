@echo off
rem Entry point: runs the full environment setup. Bypasses the PowerShell execution policy for
rem this one script only, so no manual policy change is needed.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_setup.ps1"
exit /b %ERRORLEVEL%
