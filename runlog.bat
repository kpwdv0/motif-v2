@echo off
cd /d C:\Users\kira\motif-v2
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONUNBUFFERED=1
set LOG=%1
shift
C:\Users\kira\anaconda3\envs\motif\python.exe %1 %2 %3 %4 %5 %6 %7 %8 %9 > %LOG% 2>&1
echo JOBDONE >> %LOG%
