#!/bin/bash
# run once on a new g5.xlarge (ubuntu 22.04 deep learning ami with nvidia drivers), after upload.sh
# bash setup.sh motif.bykira.me
set -e
DOMAIN=$1
FLAGS="4 full long exact fitkey retry kick steady4 dry1 pitch batch secs3"

sudo apt-get update
sudo apt-get install -y python3-venv debian-keyring debian-archive-keyring apt-transport-https curl
python3 -m venv ~/env
~/env/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
~/env/bin/pip install transformers==4.57.6 pretty_midi git+https://github.com/EleutherAI/aria-utils.git

curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo apt-get update
sudo apt-get install -y caddy
# caddy gets the https certificate by itself, and with no log block it keeps no access log (no ips)
echo "$DOMAIN {
    reverse_proxy localhost:8765
}" | sudo tee /etc/caddy/Caddyfile
sudo systemctl restart caddy

echo "[Unit]
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/motif
Environment=MOTIF_DATA=/home/ubuntu/data
ExecStart=/home/ubuntu/env/bin/python server.py checkpoint.pt 8765 $FLAGS
Restart=on-failure

[Install]
WantedBy=multi-user.target" | sudo tee /etc/systemd/system/motif.service
sudo systemctl daemon-reload
sudo systemctl enable --now motif
echo "starting, watch it with: journalctl -u motif -f"
