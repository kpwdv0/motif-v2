@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat r_morph.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade fitkey morph
echo done > retry2.done
