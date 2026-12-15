@echo off
cd /d C:\Users\kira\motif-v2
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONUNBUFFERED=1
C:\Users\kira\anaconda3\envs\motif\python.exe %* > job.log 2>&1
echo JOBDONE >> job.log
