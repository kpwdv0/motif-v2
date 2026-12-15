@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat r_both.txt listeningtokens.py checkpoint_exact_long.pt 20 3 full long exact chunk180 space fade fitkey retry morph
call runlog2.bat r_vars.txt listeningtokens.py checkpoint_variations.pt 20 3 full long exact chunk180 space fade fitkey retry morph
echo done > retry1.done
