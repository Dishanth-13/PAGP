@echo off
rem ==========================================================================
rem  build.cmd - configure + build pcl_core.dll and pcl_selftest.exe
rem
rem  Why this script exists:
rem    * Two MSVC toolsets are installed (14.39 and 14.44). vcvars64.bat picks
rem      the NEWEST one by default, so we pass -vcvars_ver=14.39 explicitly.
rem    * The CUDA MSBuild integration is not installed into VS Build Tools, so
rem      the "Visual Studio 17 2022" generator cannot compile .cu files. We use
rem      the Ninja generator, which takes the compiler from this environment.
rem
rem  Usage:  scripts\build.cmd [Release|Debug] [--clean]
rem  Override paths with environment variables PCL_VCVARS / PCL_MSVC_VER.
rem ==========================================================================
setlocal

set "BUILD_TYPE=%~1"
if "%BUILD_TYPE%"=="" set "BUILD_TYPE=Release"
if /I "%BUILD_TYPE%"=="--clean" set "BUILD_TYPE=Release"

if "%PCL_VCVARS%"==""   set "PCL_VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if "%PCL_MSVC_VER%"=="" set "PCL_MSVC_VER=14.39"

set "ROOT=%~dp0.."
set "BUILD_DIR=%ROOT%\build"

if not exist "%PCL_VCVARS%" (
    echo [build] ERROR: vcvars64.bat not found at "%PCL_VCVARS%"
    exit /b 1
)

echo [build] Activating MSVC x64 toolset %PCL_MSVC_VER% ...
call "%PCL_VCVARS%" -vcvars_ver=%PCL_MSVC_VER% >nul 2>&1
if not "%VCToolsVersion:~0,5%"=="%PCL_MSVC_VER%" (
    echo [build] ERROR: requested toolset %PCL_MSVC_VER% but environment has "%VCToolsVersion%"
    exit /b 1
)
echo [build] VCToolsVersion = %VCToolsVersion%

for %%A in (%*) do if /I "%%A"=="--clean" (
    echo [build] Removing "%BUILD_DIR%"
    rmdir /s /q "%BUILD_DIR%" 2>nul
)

rem Pass the exact cl.exe of this toolset as C++ and CUDA host compiler.
rem Forward slashes: nvcc's -ccbin loses backslashes when CMake forwards it.
set "CL_EXE=%VCToolsInstallDir%bin\Hostx64\x64\cl.exe"
set "CL_EXE=%CL_EXE:\=/%"

cmake -S "%ROOT%" -B "%BUILD_DIR%" -G Ninja ^
      -DCMAKE_BUILD_TYPE=%BUILD_TYPE% ^
      -DCMAKE_CXX_COMPILER="%CL_EXE%" ^
      -DCMAKE_CUDA_HOST_COMPILER="%CL_EXE%"
if errorlevel 1 (
    echo [build] CMake configuration FAILED
    exit /b 1
)

cmake --build "%BUILD_DIR%"
if errorlevel 1 (
    echo [build] Build FAILED
    exit /b 1
)

echo [build] OK: "%BUILD_DIR%\bin\pcl_core.dll" and "%BUILD_DIR%\bin\pcl_selftest.exe"
endlocal
exit /b 0
