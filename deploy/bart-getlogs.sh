#!/bin/bash
# copies the session logs and the A/B key off bart, then deletes the logs there
set -e
B="-o HostName=$BART_HOST"
mkdir -p ~/study-logs
scp $B "bart:C:/Users/kira/motif-v2/logs/*" ~/study-logs/
scp $B bart:C:/Users/kira/motif-v2/study-key.json ~/study-logs/study-key-bart.json
ssh $B bart "del /q C:\Users\kira\motif-v2\logs\*"
ls ~/study-logs
