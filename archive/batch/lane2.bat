@echo off
call C:\Users\kira\motif-v2\runlog.bat q_fresh_g2neg.txt listeningtokens.py checkpoint_fresh.pt 40 2 neg
call C:\Users\kira\motif-v2\runlog.bat q_fresh_g4.txt listeningtokens.py checkpoint_fresh.pt 20 4
echo LANEDONE > lane2.done
