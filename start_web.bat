@echo off
powershell.exe -NoExit -ExecutionPolicy Bypass -File "%~dp0start_web.ps1" %*
