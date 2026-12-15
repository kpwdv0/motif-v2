@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
move /y dpo_longtries.pt grpo_tries_run1.pt
call runlog2.bat g2_tries.txt dpostuff.py longtries 800 checkpoint_mixedlen.pt
call runlog2.bat g2_train.txt dpostuff.py grpo checkpoint_mixedlen.pt checkpoint_grpo2.pt 4 1 1
call runlog2.bat g2_l48.txt livestuff.py checkpoint_grpo2.pt 48 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 n48
call runlog2.bat g2_l48_120.txt livestuff.py checkpoint_grpo2.pt 48 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n48
call runlog2.bat g2_s48.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_n48.json listening-tokens\live_checkpoint_grpo2_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_n48.json
call runlog2.bat g2_s48_120.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n48.json listening-tokens\live_checkpoint_grpo2_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n48.json
echo done > grpo2.done
