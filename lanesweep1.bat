@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat s_combo.txt listeningtokens.py checkpoint_exact_long.pt 6 2 full long exact chunk180 space fade fitkey retry morph kick tunes fair 
call runlog2.bat s_steady2.txt listeningtokens.py checkpoint_exact_long.pt 6 2 full long exact chunk180 space fade fitkey retry morph kick tunes fair steady2
call runlog2.bat s_steady4.txt listeningtokens.py checkpoint_exact_long.pt 6 2 full long exact chunk180 space fade fitkey retry morph kick tunes fair steady4
call runlog2.bat s_pitch.txt listeningtokens.py checkpoint_exact_long.pt 6 2 full long exact chunk180 space fade fitkey retry morph kick tunes fair pitch
echo done > sweep1.done
