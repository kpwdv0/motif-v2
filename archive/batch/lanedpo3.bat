@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
move /y dpo_pairs.pt dpo_pairs_run2.pt
move /y checkpoint_dpo.pt checkpoint_dpo_run2.pt
copy /y results\continuity_live.json results\continuity_live_run2.json
call runlog2.bat d3_tries.txt dpostuff.py tries 1000 checkpoint_mixedlen.pt
call runlog2.bat d3_pairs_hit4.txt dpostuff.py pairs 4 2
call runlog2.bat d3_train_hit4.txt dpostuff.py train checkpoint_mixedlen.pt checkpoint_dpo_hit4.pt
call runlog2.bat l_hit4.txt livestuff.py checkpoint_dpo_hit4.pt 8 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3
call runlog2.bat d3_pairs_fit1.txt dpostuff.py pairs 2 1
call runlog2.bat d3_train_fit1.txt dpostuff.py train checkpoint_mixedlen.pt checkpoint_dpo_fit1.pt
call runlog2.bat l_fit1.txt livestuff.py checkpoint_dpo_fit1.pt 8 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3
call runlog2.bat s_dpo3.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3.json listening-tokens\live_checkpoint_dpo_hit4_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3.json listening-tokens\live_checkpoint_dpo_fit1_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3.json
echo done > dpo3.done
