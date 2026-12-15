@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
start "" /b C:\Users\kira\anaconda3\envs\motif\python.exe awake.py
copy /y results\continuity_live.json results\continuity_live_attn120.json

rem plain aria vs ours, both with no motif
call runlog2.bat nt_base30.txt livestuff.py base 24 0 full long exact secs3 n24
call runlog2.bat nt_base120.txt livestuff.py base 24 0 full long exact secs3 len120 n24
call runlog2.bat nt_none120.txt livestuff.py checkpoint_mixedlen.pt 24 0 full long exact secs3 len120 n24
call runlog2.bat nt_s_plain30.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g0_full_long_exact_secs3_n24.json listening-tokens\live_base_g0_full_long_exact_secs3_n24.json
copy /y results\continuity_live.json results\continuity_live_plain30.json
call runlog2.bat nt_s_plain120.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g0_full_long_exact_secs3_len120_n24.json listening-tokens\live_base_g0_full_long_exact_secs3_len120_n24.json listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n24.json
copy /y results\continuity_live.json results\continuity_live_plain120.json

rem temperature
call runlog2.bat nt_t8.txt livestuff.py checkpoint_mixedlen.pt 24 0 full long exact secs3 temp0.8 n24
call runlog2.bat nt_t7.txt livestuff.py checkpoint_mixedlen.pt 24 0 full long exact secs3 temp0.7 n24
call runlog2.bat nt_t8full120.txt livestuff.py checkpoint_mixedlen.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 temp0.8 len120 n24
call runlog2.bat nt_s_temp30.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g0_full_long_exact_secs3_n24.json listening-tokens\live_checkpoint_mixedlen_g0_full_long_exact_secs3_temp0.8_n24.json listening-tokens\live_checkpoint_mixedlen_g0_full_long_exact_secs3_temp0.7_n24.json
copy /y results\continuity_live.json results\continuity_live_temp30.json
call runlog2.bat nt_s_temp120.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n24.json listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_temp0.8_len120_n24.json
copy /y results\continuity_live.json results\continuity_live_temp120.json

rem 48 pieces, mixed-length vs attention loss
call runlog2.bat nt_m48.txt livestuff.py checkpoint_mixedlen.pt 48 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 n48
call runlog2.bat nt_a48.txt livestuff.py checkpoint_mixedattn.pt 48 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 n48
call runlog2.bat nt_s_48.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_n48.json listening-tokens\live_checkpoint_mixedattn_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_n48.json
copy /y results\continuity_live.json results\continuity_live_48.json
call runlog2.bat nt_m48_120.txt livestuff.py checkpoint_mixedlen.pt 48 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n48
call runlog2.bat nt_a48_120.txt livestuff.py checkpoint_mixedattn.pt 48 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n48
call runlog2.bat nt_s_48_120.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n48.json listening-tokens\live_checkpoint_mixedattn_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n48.json
copy /y results\continuity_live.json results\continuity_live_48_120.json
echo done > night.done
