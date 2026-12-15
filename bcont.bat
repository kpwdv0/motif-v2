@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
C:\Users\kira\anaconda3\envs\motif\python.exe scorestuff.py listening-tokens\live_checkpoint_grpo30s_g4_full_long_exact_fitkey_retry_kick_pitch_batch_secs3_len120_n8_ctx30_steady4_bass2.json listening-tokens\live_checkpoint_grpo30s_g4_full_long_exact_fitkey_retry_kick_pitch_batch_secs3_len120_n8_ctx30_steady4_bass4.json > b_cont.txt 2>&1
echo done > bcont.done
