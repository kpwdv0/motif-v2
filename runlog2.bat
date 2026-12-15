@echo off
cd /d C:\Users\kira\motif-v2
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONUNBUFFERED=1
set LOG=%1
set ARGS=

rem runlog only passed 8 args, this one passes all of them
:more
shift
if "%~1"=="" goto go
set ARGS=%ARGS% %1
goto more

:go
C:\Users\kira\anaconda3\envs\motif\python.exe %ARGS% > %LOG% 2>&1
echo JOBDONE >> %LOG%
