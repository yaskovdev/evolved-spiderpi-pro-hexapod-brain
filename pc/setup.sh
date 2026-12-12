#!/bin/bash
# Sets up the repo and the run queue (pueue) in WSL (Ubuntu): run once as the WSL user, from Windows:
# wsl -d Ubuntu-22.04 -- bash /mnt/c/Users/<you>/spider/setup.sh
# (git needs root first: wsl -d Ubuntu-22.04 -u root -- apt-get install -y git curl). Python 3.12 comes from uv. Runs again safely.
set -e
PUEUE=v4.0.5
[ -x ~/.local/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p ~/.local/bin
for b in pueue pueued; do
  ~/.local/bin/$b --version 2>/dev/null | grep -q "${PUEUE#v}" || {
    curl -fsSL -o ~/.local/bin/$b "https://github.com/Nukesor/pueue/releases/download/$PUEUE/$b-x86_64-unknown-linux-musl"
    chmod +x ~/.local/bin/$b; }
done
cd ~
[ -d evolved-spiderpi-pro-hexapod-brain ] || git clone https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain.git
cd evolved-spiderpi-pro-hexapod-brain
git pull --ff-only
# status.sh as ~/spider-status, so ssh <pc> 'wsl -d Ubuntu-22.04 -- bash ~/spider-status' shows the queue.
ln -sf ~/evolved-spiderpi-pro-hexapod-brain/pc/status.sh ~/spider-status
.venv/bin/python -c "import sys; assert sys.version_info >= (3, 12)" 2>/dev/null || { rm -rf .venv; ~/.local/bin/uv venv -q --python 3.12 .venv; }
~/.local/bin/uv pip install -q --python .venv/bin/python -r requirements-gpu.txt
PYTHONPATH=. .venv/bin/python -c "import torch, mujoco, numba; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mujoco', mujoco.__version__)"
