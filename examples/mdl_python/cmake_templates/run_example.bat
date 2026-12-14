::*****************************************************************************
:: Copyright 2026 NVIDIA Corporation. All rights reserved.
::*****************************************************************************
@echo off
@IGNORE_THE_FOLLOWING_COMMENT@
:: This file is generated during CMake Configuration.
:: If you want to regenerate it, delete this file and run CMake Configure again.

:: On Windows this batch file can be used to quickly run the example.
:: Alternatively, on every platform, you can open the Visual Studio Code workspace:
::   @CMAKE_BINARY_DIR@/mdl_python_examples.code-workspace

call @CMAKE_CURRENT_BINARY_DIR@/../env/@_CONFIG@/setup_env.bat

echo Python:     %PYTHON_BINARY%
for /f "tokens=1-2" %%i in ('%PYTHON_BINARY% --version') do set PYTHON_VERSION=%%i %%j
echo Version:    %PYTHON_VERSION%
:: echo PYTHONPATH: %PYTHONPATH%
:: echo @ENV_LIB_PATH@:       %@ENV_LIB_PATH@%
echo.
echo.

SET CREATE_COVERAGE_REPORT=@CREATE_COVERAGE_REPORT@
SET REPORT_DIR=coverage_report
IF NOT "%CREATE_COVERAGE_REPORT%"=="TRUE" GOTO WITHOUT_COVERAGE

IF EXIST %REPORT_DIR% RD /q /s "%cd%\%REPORT_DIR%"
MKDIR %REPORT_DIR%
%PYTHON_BINARY% -m coverage run --data-file %REPORT_DIR%/.coverage @CMAKE_CURRENT_SOURCE_DIR@/@CREATE_FROM_PYTHON_PRESET_MAIN@ %*
SET TEST_STATUS=%ERRORLEVEL%
%PYTHON_BINARY% -m coverage html --data-file %REPORT_DIR%/.coverage --directory %REPORT_DIR%
SET REPORT_STATUS=%ERRORLEVEL%
IF NOT "%TEST_STATUS%"=="0" EXIT /B %TEST_STATUS%
EXIT /B %REPORT_STATUS%

:WITHOUT_COVERAGE
%PYTHON_BINARY% @CMAKE_CURRENT_SOURCE_DIR@/@CREATE_FROM_PYTHON_PRESET_MAIN@ %*
EXIT /B %ERRORLEVEL%
