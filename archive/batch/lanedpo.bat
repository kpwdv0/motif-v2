@echo off
cd /d C:\Users\kira\motif-v2
set PYTHONUTF8=1
call runlog2.bat d_pairs.txt dpostuff.py pairs 1000 checkpoint_mixedlen.pt
call runlog2.bat d_train.txt dpostuff.py train checkpoint_mixedlen.pt
call runlog2.bat l_dpo.txt livestuff.py checkpoint_dpo.pt 8 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3
copy /y results\continuity_live.json results\continuity_live_boost.json
call runlog2.bat s_dpo.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3.json listening-tokens\live_checkpoint_dpo_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3.json
echo done > dpo.done
