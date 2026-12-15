@echo off
call C:\Users\kira\motif-v2\runlog.bat q_train_long.txt trainingtokens.py train fresh_full_long fresh full long
call C:\Users\kira\motif-v2\runlog.bat q_listen_long.txt listeningtokens.py checkpoint_fresh_full_long.pt 20 3 full long
call C:\Users\kira\motif-v2\runlog.bat q_rolls_long.txt switchrolls.py listening-tokens\checkpoint_fresh_full_long_g3_full_long.json 4
echo LANEDONE > long.done
