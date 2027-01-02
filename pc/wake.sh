#!/bin/bash
# Run on the Mac by ssh, as the ProxyCommand of a PC that sleeps when it has no work (pc/install_awake.ps1): if the PC
# does not answer, wakes it with a Wake-on-LAN magic packet and waits for it (about 15 s from sleep), then connects.
# So every ssh and scp to it, and every script here that uses them, wakes it first. In ~/.ssh/config:
#
#     Host pc2
#       HostName 192.168.1.186
#       ProxyCommand ~/dev/git_home/evolved-spiderpi-pro-hexapod-brain/pc/wake.sh %h %p 9C:6B:00:37:B4:0E
#
# The MAC is the wired adapter's (install_awake.ps1 prints it). Gives up after 2 minutes. An ssh with a ConnectTimeout
# shorter than the wake (pc/watch.sh) may give up first; the PC still wakes and answers the next time.
host=$1 port=$2 mac=$3
answers() { nc -z -G 2 "$host" "$port" 2>/dev/null; }
if ! answers; then
  echo "waking $host ($mac)" >&2
  for ((i = 0; i < 60; i++)); do
    (( i % 10 )) || python3 - "$mac" "${host%.*}.255" <<'EOF'
import socket, sys
packet = b"\xff" * 6 + bytes.fromhex(sys.argv[1].replace(":", "").replace("-", "")) * 16
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
for address in ("255.255.255.255", sys.argv[2]):
    s.sendto(packet, (address, 9))
EOF
    answers && break
    sleep 2
  done
fi
exec nc "$host" "$port"
