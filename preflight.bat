@echo off
title Genesis - Preflight Check
setlocal

rem Thin launcher; all logic lives in the .ps1. Resolves the script rather
rem than assuming it sits beside this file, so a copy in the wrong folder
rem still works.

set "PS1="
if exist "%~dp0preflight.ps1"    set "PS1=%~dp0preflight.ps1"
if not defined PS1 if exist "%~dp0..\preflight.ps1" set "PS1=%~dp0..\preflight.ps1"
if not defined PS1 if exist "%CD%\preflight.ps1"    set "PS1=%CD%\preflight.ps1"

if not defined PS1 (
    echo.
    echo  ERROR: preflight.ps1 not found.
    echo  Looked in: %~dp0 , %~dp0..\ , %CD%\
    echo  Run update_genesis.bat to pull the latest files.
    echo.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%PS1%" %*
pause
