@echo off
cd /d C:\Users\kira\motif-v2
set PYTHONUTF8=1
move /y dpo_pairs.pt dpo_pairs_run1.pt
move /y checkpoint_dpo.pt checkpoint_dpo_run1.pt
call runlog2.bat d2_pairs.txt dpostuff.py pairs 1000 checkpoint_mixedlen.pt
call runlog2.bat d2_train.txt dpostuff.py train checkpoint_mixedlen.pt
call runlog2.bat l_dpo2.txt livestuff.py checkpoint_dpo.pt 8 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3
call runlog2.bat s_dpo2.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3.json listening-tokens\live_checkpoint_dpo_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3.json
echo done > dpo2.done
