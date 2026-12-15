@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat l_base_g1.txt livestuff.py base 8 1 full long exact tunes
call runlog2.bat l_base_g4.txt livestuff.py base 8 4 full long exact fitkey retry kick tunes steady4 dry1 pitch batch
call runlog2.bat l_ft_g1.txt livestuff.py checkpoint_exact_long.pt 8 1 full long exact tunes
call runlog2.bat l_ft_g4.txt livestuff.py checkpoint_exact_long.pt 8 4 full long exact tunes pitch
echo done > base.done
