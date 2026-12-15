@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
start "" /b C:\Users\kira\anaconda3\envs\motif\pythonw.exe awake.py
call runlog2.bat s_lock4.txt livestuff.py checkpoint_grpo30s.pt 8 4 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady4 dry1 lock
call runlog2.bat s_lock8.txt livestuff.py checkpoint_grpo30s.pt 8 4 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady8 dry1 lock
call runlog2.bat s_g6.txt livestuff.py checkpoint_grpo30s.pt 8 6 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady4 dry1
call runlog2.bat s_dry0.txt livestuff.py checkpoint_grpo30s.pt 8 4 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady4
call runlog2.bat s_combo.txt livestuff.py checkpoint_grpo30s.pt 8 6 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady8 lock
copy /y grpo_tries_run3.pt dpo_longtries.pt >nul
call runlog2.bat s_train.txt dpostuff.py grpo checkpoint_mixed30.pt checkpoint_grpo30m.pt 8 3 3 ctx30
del /q dpo_longtries.pt 2>nul
if not exist checkpoint_grpo30m.pt goto score
call runlog2.bat s_m_base.txt livestuff.py checkpoint_grpo30m.pt 8 4 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady4 dry1
call runlog2.bat s_m_combo.txt livestuff.py checkpoint_grpo30m.pt 8 6 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady8 lock
:score
C:\Users\kira\anaconda3\envs\motif\python.exe finalscore.py > s_scores.txt 2>&1
echo done > night.done
echo done > sound.done
