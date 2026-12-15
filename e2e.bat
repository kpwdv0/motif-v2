@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
set KMP_DUPLICATE_LIB_OK=TRUE
:wait
if not exist g3smoke.done (timeout /t 30 /nobreak >nul & goto wait)
del /q e2e.done 2>nul
C:\Users\kira\anaconda3\envs\motif\python.exe e2e_tmp.py > e2e.txt 2>&1
echo done > e2e.done
