@echo off
setlocal
cd /d "%~dp0"

set KMP_DUPLICATE_LIB_OK=TRUE
if exist "%~dp0..\.hf_cache" (
    set "HF_HOME=%~dp0..\.hf_cache"
)

set "PY_EXE=python"
if exist "%~dp0..\.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0..\.venv\Scripts\python.exe"
)

echo ============================================================
echo   ChestScan - Thoracic Radiology & Clinical RAG Server
echo   URL: http://127.0.0.1:8000
echo ============================================================
"%PY_EXE%" -m uvicorn app:app --host 127.0.0.1 --port 8000
endlocal
