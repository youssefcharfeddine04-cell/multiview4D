#!/usr/bin/env bash
# MultiView4D in one command (Linux, or Windows with WSL2; NVIDIA GPU):
#
#     bash run.sh --accept-licence                  (BEHAVE licence: https://virtualhumans.mpi-inf.mpg.de/behave/license.html)
#     bash run.sh --accept-licence --seq boxsmall   (pick a sequence by part of its name)
#
# First time: installs everything into .venv (PyTorch, the requirements, SAM 3, Depth Anything 3)
# and downloads SAM 3.1's weights from a mirror (no Hugging Face sign-in). Then downloads one BEHAVE
# sequence and runs the whole pipeline (tools/run_behave.py). Run it again after a failure:
# finished steps are skipped. What to send back: captures/<sequence>_results.zip
set -euo pipefail
cd "$(dirname "$0")"

PY=""
for c in python3.12 python3.13 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "Python 3.12 or newer is needed (e.g. sudo apt install python3.12 python3.12-venv)"; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: an NVIDIA GPU with its driver is needed"; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg is needed: sudo apt install ffmpeg"; exit 1; }
command -v git >/dev/null || { echo "git is needed: sudo apt install git"; exit 1; }

# keep the environment, the downloaded code and the data out of git
for d in .venv third_party data captures; do mkdir -p "$d"; [ -f "$d/.gitignore" ] || echo '*' > "$d/.gitignore"; done

if [ ! -f .venv/.mv4d_ready ]; then
  echo "== first run: installing into .venv (10-30 minutes) =="
  "$PY" -m venv .venv
  echo '*' > .venv/.gitignore
  .venv/bin/pip install --upgrade pip wheel
  .venv/bin/pip install torch torchvision            # Linux wheels from PyPI include CUDA
  .venv/bin/pip install -r requirements.txt huggingface_hub
  mkdir -p third_party
  [ -d third_party/sam3 ] || git clone --depth 1 https://github.com/facebookresearch/sam3 third_party/sam3
  .venv/bin/pip install -e third_party/sam3
  [ -d third_party/Depth-Anything-3 ] || git clone --depth 1 https://github.com/ByteDance-Seed/Depth-Anything-3 third_party/Depth-Anything-3
  .venv/bin/pip install -e third_party/Depth-Anything-3
  echo "== downloading SAM 3.1 weights (3.5 GB, under Meta's SAM License) =="
  .venv/bin/python -c "from mv4d.external.sam import sam_checkpoint; print(sam_checkpoint())"
  echo "== checking the install (CPU tests) =="
  .venv/bin/python -m pytest -q tests/test_core.py tests/test_behave_import.py
  touch .venv/.mv4d_ready
fi

.venv/bin/python tools/run_behave.py "$@"
