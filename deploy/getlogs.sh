#!/bin/bash
# after each session: copy the logs to this mac, then delete them from the cloud machine
# the a/b key gets copied but stays there, the server needs it to keep assigning
# bash deploy/getlogs.sh <machine ip> <key.pem>
set -e
IP=$1
PEM=$2
mkdir -p ~/study-logs
scp -i $PEM -r ubuntu@$IP:motif/logs/. ~/study-logs/
scp -i $PEM ubuntu@$IP:motif/study-key.json ~/study-logs/study-key-$IP.json
ssh -i $PEM ubuntu@$IP "rm -f motif/logs/*"
ls ~/study-logs
