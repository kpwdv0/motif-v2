@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat s_pitchsteady.txt listeningtokens.py checkpoint_exact_long.pt 6 2 full long exact chunk180 space fade fitkey retry morph kick tunes fair pitch steady2
call runlog2.bat s_farbase.txt listeningtokens.py checkpoint_exact_long.pt 6 2 full long exact chunk180 space fade fitkey retry morph kick tunes fair far40 farbase
call runlog2.bat s_cutaway.txt listeningtokens.py checkpoint_exact_long.pt 6 2 full long exact chunk180 space fade fitkey retry morph kick tunes fair cutaway
call runlog2.bat s_dry1.txt listeningtokens.py checkpoint_exact_long.pt 6 2 full long exact chunk180 space fade fitkey retry morph kick tunes fair dry1
echo done > sweep2.done
