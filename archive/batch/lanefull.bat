@echo off
call C:\Users\kira\motif-v2\runlog.bat q_train_full.txt trainingtokens.py train fresh_full fresh full
call C:\Users\kira\motif-v2\runlog.bat q_listen_full.txt listeningtokens.py checkpoint_fresh_full.pt 20 3 full
call C:\Users\kira\motif-v2\runlog.bat q_rolls_full.txt switchrolls.py listening-tokens\checkpoint_fresh_full_g3_full.json 4
call C:\Users\kira\motif-v2\runlog.bat q_plain_full.txt rollstuff.py C:\Users\kira\data\maestro-v3.0.0\2018\MIDI-Unprocessed_Recital1-3_MID--AUDIO_01_R1_2018_wav--1.midi checkpoint_fresh_full.pt
echo LANEDONE > full.done
