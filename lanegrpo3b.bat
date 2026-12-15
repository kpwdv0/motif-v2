@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
del /q grpo3.done 2>nul
:wait
findstr /c:"saved 800 windows" g3_tries.txt >nul 2>&1 || (timeout /t 60 /nobreak >nul & goto wait)
timeout /t 30 /nobreak >nul
call runlog2.bat g3_train.txt dpostuff.py grpo checkpoint_mixed30.pt checkpoint_grpo30.pt 4 1 1 ctx30
if exist checkpoint_grpo30.pt call runlog2.bat g3_l120.txt livestuff.py checkpoint_grpo30.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24 ctx30
call runlog2.bat g3s_train.txt dpostuff.py grpo checkpoint_mixed30.pt checkpoint_grpo30s.pt 4 3 3 ctx30
if exist checkpoint_grpo30s.pt call runlog2.bat g3s_l120.txt livestuff.py checkpoint_grpo30s.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24 ctx30
move /y dpo_longtries.pt grpo_tries_run3.pt
echo done > grpo3.done
