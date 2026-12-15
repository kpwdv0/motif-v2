@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
del /q aim.done 2>nul
echo on > study.on
start "" /b C:\Users\kira\anaconda3\envs\motif\pythonw.exe studyawake.py
call runlog2.bat a_temp.txt livestuff.py checkpoint_grpo30s.pt 8 4 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady4 temp0.8
call runlog2.bat a_minp.txt livestuff.py checkpoint_grpo30s.pt 8 4 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady4 minp
call runlog2.bat a_both.txt livestuff.py checkpoint_grpo30s.pt 8 4 full long exact fitkey retry kick pitch batch secs3 len120 n8 ctx30 steady4 temp0.8 minp
C:\Users\kira\anaconda3\envs\motif\python.exe bassscore.py > a_motif.txt 2>&1
C:\Users\kira\anaconda3\envs\motif\python.exe scorestuff.py listening-tokens\live_checkpoint_grpo30s_g4_full_long_exact_fitkey_retry_kick_pitch_batch_secs3_len120_n8_ctx30_steady4_temp0.8.json listening-tokens\live_checkpoint_grpo30s_g4_full_long_exact_fitkey_retry_kick_pitch_batch_secs3_len120_n8_ctx30_steady4_minp.json listening-tokens\live_checkpoint_grpo30s_g4_full_long_exact_fitkey_retry_kick_pitch_batch_secs3_len120_n8_ctx30_steady4_temp0.8_minp.json > a_cont.txt 2>&1
del /q study.on 2>nul
echo done > aim.done
