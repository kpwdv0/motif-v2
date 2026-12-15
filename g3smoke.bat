@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
if exist dpo_longtries.pt move /y dpo_longtries.pt grpo_tries_run2.pt
del /q g3smoke.done 2>nul
call runlog2.bat g3_smoke_tries.txt dpostuff.py longtries 3 checkpoint_mixed30.pt ctx30
call runlog2.bat g3_smoke_train.txt dpostuff.py grpo checkpoint_mixed30.pt checkpoint_g3smoke.pt 4 1 1 ctx30
del /q checkpoint_g3smoke.pt dpo_longtries.pt
echo done > g3smoke.done
