#!/bin/bash
# Sets up the repo in WSL (Ubuntu): run once as the WSL user, from Windows: wsl -- bash /mnt/c/Users/<you>/spider/setup.sh
# (the packages need root: wsl -u root -- apt-get install -y python3-venv git first). Runs again safely.
set -e
cd ~
[ -d evolved-spiderpi-pro-hexapod-brain ] || git clone https://github.com/yaskovdev/evolved-spiderpi-pro-hexapod-brain.git
cd evolved-spiderpi-pro-hexapod-brain
git pull --ff-only
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements-gpu.txt
PYTHONPATH=. .venv/bin/python -c "import torch, mujoco, numba; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mujoco', mujoco.__version__)"
