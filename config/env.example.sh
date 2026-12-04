# Example labkit environment script. POSIX sh; sourced by your shell startup
# file and by bin/lab when cron starts it.
#
# Copy it to ~/.config/lab/env.sh (or to config/env.sh in the checkout, or
# anywhere and name the path in LAB_ENV), set LAB_ROOT and LAB_LOCAL, and add
#   . ~/.config/lab/env.sh
# to ~/.bashrc or ~/.zshrc. The home directory is shared by all nodes, so one
# copy serves the fleet.

# The labkit checkout.
LAB_ROOT="$HOME/labkit"

# cron does not set USER.
USER="${USER:-$(id -un)}"
export USER
# Path namespace of this node: the name of the directory that holds the home.
# Environments hold absolute paths, so nodes that mount the home at different
# paths get separate ones. bin/lab needs this variable.
LAB_PATHNS=$(basename "$(dirname "$HOME")")
LAB_BUS="$HOME/.lab"
# Node-local directory for caches and temporary files: the `local` of this
# node in the fleet file. Left empty on a node that does not have it.
LAB_LOCAL="/scratch/$USER"
[ -d "$LAB_LOCAL" ] || LAB_LOCAL=""
export LAB_ROOT LAB_PATHNS LAB_BUS LAB_LOCAL

# labkit keeps its node-local locks in /dev/shm/$USER-lab.
[ -d "/dev/shm/$USER-lab" ] || { mkdir -p "/dev/shm/$USER-lab" && chmod 700 "/dev/shm/$USER-lab"; } 2>/dev/null

# ~/.local/bin holds the `lab` link and, with the standalone installer, uv.
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) PATH="$HOME/.local/bin:$PATH" ;; esac
export PATH

# uv: only uv-managed Pythons; the cache next to the environments so that
# packages are hard-linked, not copied.
export UV_CACHE_DIR="$HOME/.cache/uv"
export UV_PYTHON_PREFERENCE=only-managed

# GPU indices must match nvidia-smi: the fleet file and CUDA_VISIBLE_DEVICES
# of every job use that order.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Model caches and temporary files on the node-local disk when there is one.
if [ -n "$LAB_LOCAL" ]; then
  export HF_HOME="$LAB_LOCAL/.cache/huggingface"
  export TMPDIR="$LAB_LOCAL/tmp"
else
  export HF_HOME="$HOME/.cache/huggingface"
  export TMPDIR="/dev/shm/$USER-lab/tmp"
fi
[ -d "$HF_HOME" ] || mkdir -p "$HF_HOME" 2>/dev/null
[ -d "$TMPDIR" ] || mkdir -p "$TMPDIR" 2>/dev/null || export TMPDIR=/tmp

# Secrets, one NAME=value per line, mode 600, such as HF_TOKEN.
if [ -r "$HOME/.config/lab/secrets.env" ]; then
  set -a
  . "$HOME/.config/lab/secrets.env"
  set +a
fi
