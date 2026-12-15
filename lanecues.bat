@echo off
cd /d C:\Users\kira\motif-v2
call runlog2.bat c_train.txt trainingtokens.py train cues fresh full long exact weight3 tunes cues
echo done > cues.done
