@echo off
call C:\Users\kira\motif-v2\runlog.bat q_fresh_g2.txt listeningtokens.py checkpoint_fresh.pt 40 2
call C:\Users\kira\motif-v2\runlog.bat q_fresh_g3.txt listeningtokens.py checkpoint_fresh.pt 20 3
call C:\Users\kira\motif-v2\runlog.bat q_ctx_g3.txt listeningtokens.py C:\Users\kira\motif\checkpoint_ctx10s.pt 20 3
echo LANEDONE > lane1.done
