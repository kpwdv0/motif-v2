@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
C:\Users\kira\anaconda3\envs\motif\python.exe longprof.py > prof.txt 2>&1
echo JOBDONE >> prof.txt
