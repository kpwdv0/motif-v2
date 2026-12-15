@echo off
cd /d C:\Users\kira\motif-v2
call C:\Users\kira\motif-v2\runlog.bat r_chunk.txt listeningtokens.py checkpoint_fresh_full_long.pt 20 3 full long chunk180
echo LANEDONE > chunk.done
