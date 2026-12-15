@echo off
cd /d C:\Users\kira\motif-v2
call C:\Users\kira\motif-v2\runlog.bat r_train.txt trainingtokens.py train fresh_full_long fresh full long
call C:\Users\kira\motif-v2\runlog.bat r_listen.txt listeningtokens.py checkpoint_fresh_full_long.pt 20 3 full long
call C:\Users\kira\motif-v2\runlog.bat r_rolls.txt switchrolls.py listening-tokens\checkpoint_fresh_full_long_g3_full_long.json 4
call C:\Users\kira\motif-v2\runlog.bat r_plain1.txt rollstuff.py C:\Users\kira\data\maestro-v3.0.0\2018\MIDI-Unprocessed_Recital1-3_MID--AUDIO_01_R1_2018_wav--1.midi checkpoint_fresh_full_long.pt
call C:\Users\kira\motif-v2\runlog.bat r_plain2.txt rollstuff.py C:\Users\kira\data\maestro-v3.0.0\2009\MIDI-Unprocessed_02_R1_2009_03-06_ORIG_MID--AUDIO_02_R1_2009_02_R1_2009_05_WAV.midi checkpoint_fresh_full_long.pt
call C:\Users\kira\motif-v2\runlog.bat r_plain3.txt rollstuff.py C:\Users\kira\data\maestro-v3.0.0\2014\MIDI-UNPROCESSED_14-15_R1_2014_MID--AUDIO_15_R1_2014_wav--4.midi checkpoint_fresh_full_long.pt
call C:\Users\kira\motif-v2\runlog.bat r_pitch.txt listeningtokens.py checkpoint_fresh_full_long.pt 20 3 full long pitch
call C:\Users\kira\motif-v2\runlog.bat r_chunk.txt listeningtokens.py checkpoint_fresh_full_long.pt 20 3 full long chunk=180
echo LANEDONE > redo.done
