#!/bin/bash
# Run on the Mac: switches the RGB lighting of the PCs off (for the night, as they run in a bedroom) or back on:
#
#     pc/lights.sh off|on [HOST...]
#
# HOSTs are ssh names of the PCs (default: pc1 pc2). It runs OpenRGB (https://openrgb.org) in each PC's Windows, a
# portable copy in %USERPROFILE%\OpenRGB, downloaded on first use. off saves the lighting as it is into OpenRGB's
# profile before-off, unless it is off already, then paints every device black at brightness 0 and sets those that
# have one to their Off mode: either alone left lit on 24.12 pc1's fans and RAM and pc2's MSI RTX 3090 and its fans on
# the ASRock board's ARGB headers. on loads that profile back and sets the Razer mice to their factory rainbow
# (Spectrum Cycle): the profile holds them black, as OpenRGB cannot read back the Direct colours that Synapse paints.
# RGB RAM sits on the SMBus, which OpenRGB reaches only through the PawnIO driver (`winget install -e --id
# namazso.PawnIO`, on pc1 and pc2). Runs going on the PC are not touched. A vendor app (iCUE, Synapse) may paint its
# own devices again when it restarts. The Basilisk on pc2 stores its effect itself: if it stays dark after being
# replugged, store the rainbow again with `basilisk-lab-windows.ps1 light spectrum` (the repo
# razer-basilisk-v3-35k-usb-enumeration-failure-after-suspend; restarting its USB device dropped it off the bus).
set -e
case $1 in off|on) action=$1; shift ;; *) echo "usage: pc/lights.sh off|on [HOST...]" >&2; exit 2 ;; esac
hosts=("$@")
[ ${#hosts[@]} -eq 0 ] && hosts=(pc1 pc2)
script=$(cat <<EOF
\$ProgressPreference = 'SilentlyContinue'
\$ErrorActionPreference = 'Stop'
\$dir = "\$env:USERPROFILE\\OpenRGB"
if (-not (Test-Path "\$dir\\OpenRGB.exe")) {
  \$zip = "\$env:TEMP\\openrgb.zip"
  curl.exe -sfL -o \$zip https://codeberg.org/OpenRGB/OpenRGB/releases/download/release_1.1/OpenRGB_1.1_Windows_64_8e16de2.zip
  Expand-Archive -Force \$zip "\$env:TEMP\\openrgb"
  Move-Item (Get-ChildItem "\$env:TEMP\\openrgb" -Recurse -Filter OpenRGB.exe | Select-Object -First 1).DirectoryName \$dir
  Remove-Item -Recurse \$zip, "\$env:TEMP\\openrgb"
}
function OpenRGB { Start-Process -Wait -NoNewWindow "\$dir\\OpenRGB.exe" (@('--noautoconnect') + \$args) }
\$off = "\$dir\\lights-off"
if ('$action' -eq 'off') {
  if (-not (Test-Path \$off)) { OpenRGB --save-profile before-off; New-Item \$off | Out-Null }
  OpenRGB --color 000000 --brightness 0
  OpenRGB --mode off
} else {
  OpenRGB --profile before-off
  OpenRGB --device Razer --mode '"Spectrum Cycle"'
  Remove-Item -ErrorAction SilentlyContinue \$off
}
(Get-Content (Get-ChildItem "\$env:APPDATA\\OpenRGB\\logs" | Sort-Object LastWriteTime | Select-Object -Last 1).FullName) |
  Select-String 'Registering RGB controller' | ForEach-Object { (\$_ -split 'controller ')[1] }
EOF
)
encoded=$(printf '%s' "$script" | iconv -f utf-8 -t utf-16le | base64)
for host in "${hosts[@]}"; do
  echo "$host: lights $action"
  ssh -o BatchMode=yes "$host" "powershell -NoProfile -EncodedCommand $encoded" 2>&1 \
    | grep -v "post-quantum\|store now\|openssh.com\|upgraded\|CLIXML\|<Objs" | sed 's/^/  /'
done
