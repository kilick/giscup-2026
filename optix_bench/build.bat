@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1

set CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2
set OPTIX=C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.1.0
set PATH=%CUDA%\bin;%PATH%

echo === Compiling optix_bench.cu to OptiX-IR ===
nvcc -O3 -arch=compute_89 --optix-ir ^
  -I"%OPTIX%\include" -I"%CUDA%\include" ^
  optix_bench\optix_bench.cu -o optix_bench\optix_bench.optixir
if errorlevel 1 (echo NVCC failed & exit /b 1)

echo === Compiling optix_bench.cpp ===
cl /nologo /O2 /EHsc /std:c++17 /MD ^
  /I"%OPTIX%\include" /I"%CUDA%\include" ^
  optix_bench\optix_bench.cpp ^
  /link /LIBPATH:"%CUDA%\lib\x64" cudart.lib advapi32.lib user32.lib ^
  /OUT:optix_bench\optix_bench.exe
if errorlevel 1 (echo CL failed & exit /b 1)

echo === Build OK ===
endlocal
