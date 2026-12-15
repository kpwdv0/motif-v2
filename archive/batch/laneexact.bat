@echo off
cd /d C:\Users\kira\motif-v2
call C:\Users\kira\motif-v2\runlog.bat e_train.txt trainingtokens.py train exact_long fresh full long exact weight3
call C:\Users\kira\motif-v2\runlog.bat e_listen.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180
call C:\Users\kira\motif-v2\runlog.bat e_old.txt listeningtokens.py checkpoint_fresh_full_long.pt 20 3 full long exact chunk180
echo LANEDONE > exact.done
