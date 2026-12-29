@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0..\.."
echo [download] start %DATE% %TIME%
.\.venv\Scripts\python.exe research\tools\download_gguf_ranges.py --url "https://hf-mirror.com/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf" --out "tools\llama.cpp\gguf\qwen35-2b-Q4_K_M.gguf" --size 1280835840 --workers 16 --chunk-mb 8 --log ".tmp\gguf_download.log" >> ".tmp\gguf_download.log" 2>&1
echo [download] exit=%ERRORLEVEL% %DATE% %TIME% >> ".tmp\gguf_download.log"