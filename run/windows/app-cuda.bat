@echo off
setlocal
rem Runs the zoro-gravity app on NVIDIA CUDA. Needs the CUDA Toolkit and MSVC (scripts\cuda-env.bat).
rem Set ZOROGRAVITY_ENGINE=rules to run without models. Scanner images are read from
rem ZOROGRAVITY_SCANNER_DIR (default %%LOCALAPPDATA%%\zorogravity\scanner).
cd /d "%~dp0..\.."
call scripts\cuda-env.bat
if errorlevel 1 goto :failed
set "ZOROGRAVITY_DEVICE=cuda"
set "CARGO_TARGET_DIR=%CD%\target-cuda"
cd /d samples\govgraph\app
if not exist "node_modules\.bin\tauri.cmd" (
    call npm install
    if errorlevel 1 goto :failed
)
call npx tauri dev --release --no-watch --features cuda %* -- --no-default-features
if errorlevel 1 goto :failed
endlocal & exit /b 0
:failed
pause
endlocal & exit /b 1
