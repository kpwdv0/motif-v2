@echo off
cd /d C:\Users\kira\motif-v2
set "PYTHONUTF8=1"
copy /y results\continuity_live.json results\continuity_live_120.json
copy /y eval_tokens.json eval_tokens_before_attn.json
call runlog2.bat ta_train.txt trainingtokens.py train mixedattn fresh full long exact weight3 transpose secs3 attn0.2
call runlog2.bat ta_eval.txt trainingtokens.py eval checkpoint_mixedlen.pt checkpoint_mixedattn.pt full long exact secs3
call runlog2.bat ta_live30.txt livestuff.py checkpoint_mixedattn.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 n24
call runlog2.bat ta_live120.txt livestuff.py checkpoint_mixedattn.pt 24 4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3 len120 n24
call runlog2.bat ta_score30.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_n24.json listening-tokens\live_checkpoint_mixedattn_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_n24.json
copy /y results\continuity_live.json results\continuity_live_attn30.json
call runlog2.bat ta_score120.txt scorestuff.py listening-tokens\live_checkpoint_mixedlen_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n24.json listening-tokens\live_checkpoint_mixedattn_g4_full_long_exact_fitkey_retry_kick_steady4_dry1_pitch_batch_secs3_len120_n24.json
echo done > attn.done
