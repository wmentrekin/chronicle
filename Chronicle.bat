@echo off
rem Double-click this file to open Chronicle in your browser.
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
  if exist "%USERPROFILE%\.local\bin\uv.exe" (
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
  ) else (
    echo Chronicle needs uv. Install it in PowerShell with:
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    echo Then double-click Chronicle.bat again.
    pause
    exit /b 1
  )
)
uv run chronicle ui
if errorlevel 1 pause
