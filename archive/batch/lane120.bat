@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
copy /y results\continuity_live.json results\continuity_live_drift.json
call runlog2.bat l120_mixed.txt livestuff.py checkpoint_mixedlen.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24
call runlog2.bat l120_hit4.txt livestuff.py checkpoint_dpo_hit4.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24
call runlog2.bat s120.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n24.json listening-tokens\live_checkpoint_dpo_hit4_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n24.json
echo done > l120.done
