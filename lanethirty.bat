@echo off
cd /d C:\Users\kira\motif-v2
:wait
findstr /c:"JOBDONE" c_train.txt >nul 2>&1 && goto go
timeout /t 30 /nobreak >nul
goto wait
:go
call runlog2.bat thirty.txt listeningtokens.py checkpoint_exact_clean.pt 20 3 full long exact chunk60 space fade fitkey thirty
echo done > thirty.done
