@echo off
rem Runs the whole pipeline (or the stages given as arguments, e.g.  run_pipeline.bat 05 06).
rem Bypasses the PowerShell execution policy for this one script only; nothing is changed system-wide.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_pipeline.ps1" %*
exit /b %ERRORLEVEL%
