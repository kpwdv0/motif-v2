@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
del /q grpo3.done 2>nul
:wait
if not exist e2e.done (timeout /t 30 /nobreak >nul & goto wait)
call runlog2.bat g3_tries.txt dpostuff.py longtries 800 checkpoint_mixed30.pt ctx30
if not exist dpo_longtries.pt exit /b
call runlog2.bat g3_train.txt dpostuff.py grpo checkpoint_mixed30.pt checkpoint_grpo30.pt 4 1 1 ctx30
if not exist checkpoint_grpo30.pt exit /b
move /y dpo_longtries.pt grpo_tries_run3.pt
call runlog2.bat g3_l120.txt livestuff.py checkpoint_grpo30.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24 ctx30
echo done > grpo3.done
