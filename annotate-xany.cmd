@echo off
rem Double-click entry for the X-AnyLabeling annotation project.
rem ASCII filename on purpose: cmd.exe runs under GBK here, and a CJK
rem script name inside %~dp0 gets mangled, so PowerShell cannot find it.
setlocal
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if exist "%ProgramFiles%\PowerShell\7\pwsh.exe" set "PS=%ProgramFiles%\PowerShell\7\pwsh.exe"
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0annotate-xany.ps1" %*
if errorlevel 1 pause