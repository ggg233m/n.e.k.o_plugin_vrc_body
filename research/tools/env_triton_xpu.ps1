# Triton on Intel XPU (Windows) env setup - verified 2026-11-22
# Usage:  . .\research\tools\env_triton_xpu.ps1
$msvc = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.44.35207"
$sdkI = "C:\Program Files (x86)\Windows Kits\10\Include\10.0.22000.0"
$sdkL = "C:\Program Files (x86)\Windows Kits\10\Lib\10.0.22000.0"

# 必须大写 .EXE：triton/runtime/build.py 用 "cl.EXE" in cc 判定 MSVC 分支
$env:CC  = "$msvc\bin\Hostx64\x64\cl.EXE"
$env:CXX = $env:CC
# triton 只传目标库的 include，不传系统 include => 通过 CL 注入
$env:CL  = "/I`"$msvc\include`" /I`"$sdkI\ucrt`" /I`"$sdkI\shared`" /I`"$sdkI\um`" /I`"$sdkI\winrt`" /link /LIBPATH:`"$msvc\lib\x64`" /LIBPATH:`"$sdkL\ucrt\x64`" /LIBPATH:`"$sdkL\um\x64`""
$env:LIB = "$msvc\lib\x64;$sdkL\ucrt\x64;$sdkL\um\x64"
# driver.c 含非 GBK 字符，必须 UTF-8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
Write-Host "[triton-xpu] env ready (MSVC + UTF-8)"