@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
copy /y results\continuity_live.json results\continuity_live_n24.json
call runlog2.bat ld_none.txt livestuff.py checkpoint_mixedlen.pt 24 0 full long exact secs3 n24
call runlog2.bat ld_ctx30.txt livestuff.py checkpoint_mixedlen.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 ctx30 n24
call runlog2.bat sd.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_n24.json listening-tokens\live_checkpoint_mixedlen_g0_full_long_exact_secs3_n24.json listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_ctx30_n24.json
echo done > drift.done
