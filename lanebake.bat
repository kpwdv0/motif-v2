@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
copy /y results\continuity_live.json results\continuity_live_grpo2_120.json
call runlog2.bat h_l48_120.txt livestuff.py checkpoint_dpo_hit4.pt 48 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n48
call runlog2.bat h_s48_120.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n48.json listening-tokens\live_checkpoint_grpo2_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n48.json listening-tokens\live_checkpoint_dpo_hit4_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n48.json
echo done > bake.done
