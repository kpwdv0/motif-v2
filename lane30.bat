@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
del /q t30.done 2>nul
call runlog2.bat t30_train.txt trainingtokens.py train mixed30 fresh full long exact weight3 transpose secs3 ctx30
if not exist checkpoint_mixed30.pt exit /b
call runlog2.bat t30_live.txt livestuff.py checkpoint_mixed30.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24 ctx30
call runlog2.bat t30_grpo2.txt livestuff.py checkpoint_grpo2.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24 ctx30
echo done > t30.done
