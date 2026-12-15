#!/usr/bin/env bash
# MedTune Studio - install on a Hostinger GPU instance (Ubuntu 24.04), or any Ubuntu server with an NVIDIA GPU.
#
#   sudo bash deploy/hostinger/install.sh                  # interactive: asks for the first admin account
#   sudo bash deploy/hostinger/install.sh --admin alice    # name the first admin (asks for the password)
#
# Options:
#   --port N          port the app listens on (default 7860); expose this port in hPanel
#   --admin NAME      first admin account (asked for the password); skipped if users already exist
#   --cuda cu126|cu128  PyTorch CUDA build (default: chosen from the driver)
#   --no-tls          serve plain HTTP (only behind your own HTTPS proxy)
#   --firewall        turn on ufw, allowing only SSH and the app port
#   --install-driver  install the NVIDIA driver if none is found (then reboot and run again)
#   --allow-cpu       install without a GPU (demo or testing only: training is far too slow on CPU)
#
# Safe to run again: it keeps the data, users, settings and certificate, and updates the code and packages.
set -euo pipefail

PREFIX=/opt/medtune
ENV_DIR=/etc/medtune
PORT=7860; ADMIN=""; CUDA=""; TLS=1; FIREWALL=0; DRIVER=0; CPU=0
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --admin) ADMIN="$2"; shift 2 ;;
    --cuda) CUDA="$2"; CUDA_ARG="$2"; shift 2 ;;
    --no-tls) TLS=0; shift ;;
    --firewall) FIREWALL=1; shift ;;
    --install-driver) DRIVER=1; shift ;;
    --allow-cpu) CPU=1; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1"; exit 2 ;;
  esac
done

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
[ "$(id -u)" = 0 ] || die "Run as root: sudo bash $0"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[ -f "$SRC/app.py" ] || die "Run this from inside the unpacked medtune_studio folder."
. /etc/os-release
[ "${ID:-}" = ubuntu ] || echo "Note: tested on Ubuntu 22.04/24.04; this is ${PRETTY_NAME:-unknown}."

say "System packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip curl openssl ca-certificates tar >/dev/null

say "GPU"
if [ "$CPU" = 1 ] && ! nvidia-smi >/dev/null 2>&1; then
  echo "No GPU: installing for CPU (demo/testing only)."; CUDA=cpu; GPU_NAME=none
elif ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
  if [ "$DRIVER" = 1 ]; then
    apt-get install -y -qq ubuntu-drivers-common >/dev/null
    ubuntu-drivers install --gpgpu || ubuntu-drivers autoinstall
    die "NVIDIA driver installed. Reboot the instance (sudo reboot), then run this script again."
  fi
  die "No working NVIDIA driver (nvidia-smi failed). Use Hostinger's Ubuntu 24.04 GPU template, or run again with --install-driver."
fi
if [ "$CUDA" != cpu ]; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  GPU_MEM="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)"
  DRV_CUDA="$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+' || echo 0)"
  echo "GPU: $GPU_NAME ($GPU_MEM), driver supports CUDA $DRV_CUDA"
  ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }
  if [ -z "$CUDA" ]; then
    if ver_ge "$DRV_CUDA" 12.8; then CUDA=cu128; else CUDA=cu126; fi
  fi
  if echo "$GPU_NAME" | grep -qiE '5090|5080|B200|B100|GB200|RTX PRO 6000|Blackwell' && [ "$CUDA" != cu128 ]; then
    die "$GPU_NAME needs CUDA 12.8 (driver 570 or newer); this driver supports $DRV_CUDA. Update the driver."
  fi
fi
echo "PyTorch build: $CUDA"

say "Service account and folders"
id medtune >/dev/null 2>&1 || useradd --system --create-home --home-dir "$PREFIX" --shell /usr/sbin/nologin medtune
mkdir -p "$PREFIX/app" "$PREFIX/data/hf-cache" "$PREFIX/logs" "$PREFIX/backups" "$ENV_DIR"
FREE_GB=$(df -BG --output=avail "$PREFIX" | tail -1 | tr -dc 0-9)
[ "${FREE_GB:-0}" -lt 80 ] && echo "WARNING: only ${FREE_GB} GB free under $PREFIX. Base models take 15-150 GB each."

say "Application code -> $PREFIX/app"
if [ "$SRC" != "$PREFIX/app" ]; then
  tar -C "$SRC" --exclude=./workspace --exclude=./.venv --exclude='*/__pycache__' --exclude=./.env -cf - . | tar -C "$PREFIX/app" -xf -
fi
chown -R medtune:medtune "$PREFIX"

say "Python environment (this takes a few minutes the first time)"
[ -x "$PREFIX/venv/bin/python" ] || runuser -u medtune -- python3 -m venv "$PREFIX/venv"
PIP="runuser -u medtune -- $PREFIX/venv/bin/pip"
$PIP install -q --upgrade pip wheel
if [ "$CUDA" = cpu ]; then
  runuser -u medtune -- "$PREFIX/venv/bin/python" -c "import torch" 2>/dev/null || \
    $PIP install -q torch --index-url https://download.pytorch.org/whl/cpu
elif ! runuser -u medtune -- "$PREFIX/venv/bin/python" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  $PIP install -q --upgrade torch --index-url "https://download.pytorch.org/whl/$CUDA"
fi
$PIP install -q -r "$PREFIX/app/requirements.txt"
if [ "$CUDA" != cpu ]; then
  # a real computation and a 4-bit one on the GPU: catches "no kernel image" on new GPUs before training does
  runuser -u medtune -- "$PREFIX/venv/bin/python" - <<'PYCHECK' || die "The GPU check failed (output above). For RTX 50xx / B200 the driver must support CUDA 12.8; rerun with --cuda cu128."
import torch
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite(x @ x).all()
cap = torch.cuda.get_device_capability(0)
import bitsandbytes as bnb
w = bnb.nn.Linear4bit(256, 256, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
assert torch.isfinite(w(x)).all()
print(f"PyTorch {torch.__version__} on {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}), "
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB; 4-bit (bitsandbytes {bnb.__version__}) works")
PYCHECK
fi

PUBLIC_IP="$(curl -fsS --max-time 5 https://api.ipify.org 2>/dev/null || hostname -I | awk '{print $1}')"
if [ "$TLS" = 1 ]; then
  say "HTTPS certificate"
  mkdir -p "$PREFIX/tls"
  if [ ! -s "$PREFIX/tls/cert.pem" ]; then
    openssl req -x509 -newkey rsa:3072 -nodes -days 825 -subj "/CN=MedTune Studio" \
      -addext "subjectAltName=IP:${PUBLIC_IP},IP:127.0.0.1,DNS:localhost" \
      -keyout "$PREFIX/tls/key.pem" -out "$PREFIX/tls/cert.pem" 2>/dev/null
    echo "Self-signed certificate for $PUBLIC_IP. To use your own, replace $PREFIX/tls/cert.pem and key.pem."
  fi
  chown -R medtune:medtune "$PREFIX/tls"; chmod 600 "$PREFIX/tls/key.pem"
fi

say "Settings -> $ENV_DIR/medtune.env"
if [ ! -f "$ENV_DIR/medtune.env" ]; then
  cat > "$ENV_DIR/medtune.env" <<CONF
# MedTune Studio settings. Restart after changes: medtunectl restart
MEDTUNE_HOME=$PREFIX/data
HF_HOME=$PREFIX/data/hf-cache
MEDTUNE_HOST=0.0.0.0
MEDTUNE_PORT=$PORT
MEDTUNE_REQUIRE_LOGIN=1
$( [ "$TLS" = 1 ] && printf 'MEDTUNE_SSL_CERT=%s/tls/cert.pem\nMEDTUNE_SSL_KEY=%s/tls/key.pem' "$PREFIX" "$PREFIX" || echo "MEDTUNE_BEHIND_PROXY=1" )
# Hugging Face token: only needed for gated base models (Llama, Gemma). Remove the # and paste it here.
# HF_TOKEN=
# 1 = never contact the internet (no model list refresh, no downloads)
MEDTUNE_OFFLINE=0
GRADIO_ANALYTICS_ENABLED=False
HF_HUB_DISABLE_TELEMETRY=1
USE_HUB_KERNELS=0
PYTHONUNBUFFERED=1
CONF
else
  echo "Keeping the existing settings file."
  sed -i "s/^MEDTUNE_PORT=.*/MEDTUNE_PORT=$PORT/" "$ENV_DIR/medtune.env"
fi
chown root:medtune "$ENV_DIR/medtune.env"; chmod 640 "$ENV_DIR/medtune.env"

install -m 755 "$PREFIX/app/deploy/hostinger/medtunectl" /usr/local/bin/medtunectl
# remembered so 'medtunectl update' installs the next version the same way
{ echo "--port $PORT"; [ "$TLS" = 0 ] && echo "--no-tls"; [ "$CPU" = 1 ] && echo "--allow-cpu"; [ -n "${CUDA_ARG:-}" ] && echo "--cuda $CUDA_ARG"; } \
  > "$ENV_DIR/install.flags" || true

say "Admin account"
if [ -n "$(medtunectl users list 2>/dev/null | grep -v '^No users')" ]; then
  echo "Users already exist:"; medtunectl users list
else
  if [ -z "$ADMIN" ] && [ -t 0 ]; then read -rp "Name for the first admin account: " ADMIN; fi
  if [ -n "$ADMIN" ] && [ -t 0 ]; then
    medtunectl users add "$ADMIN" --role admin
  else
    echo "No admin yet. Create one before starting: medtunectl users add NAME --role admin"
  fi
fi

if [ "$FIREWALL" = 1 ]; then
  say "Firewall (ufw)"
  SSH_PORT="$(echo "${SSH_CONNECTION:-}" | awk '{print $4}')"
  [ -n "$SSH_PORT" ] || SSH_PORT="$(sshd -T 2>/dev/null | awk '/^port /{print $2; exit}')"
  [ -n "$SSH_PORT" ] || die "Could not find the SSH port; not turning on the firewall (it could lock you out)."
  apt-get install -y -qq ufw >/dev/null
  ufw allow "$SSH_PORT/tcp" >/dev/null; ufw allow "$PORT/tcp" >/dev/null
  ufw --force enable >/dev/null
  echo "ufw on: SSH ($SSH_PORT) and MedTune ($PORT) allowed, everything else blocked."
fi

say "Starting"
medtunectl enable >/dev/null 2>&1 || true
if medtunectl restart; then
  for i in $(seq 1 24); do medtunectl status >/dev/null 2>&1 && break; sleep 5; done
  medtunectl status || echo "Still starting; check with: medtunectl status   (logs: medtunectl logs)"
fi

SCHEME=$([ "$TLS" = 1 ] && echo https || echo http)
cat <<DONE

MedTune Studio is installed.

  1. In hPanel: GPU -> your instance -> Exposed services -> Add service
       Port: $PORT   Scheme: $(echo "$SCHEME" | tr a-z A-Z)   Protocol: TCP
     Open the public address it shows, starting with $SCHEME://.
     (Directly: $SCHEME://$PUBLIC_IP:$PORT if the port is reachable.)
  2. The certificate is self-signed, so the browser warns once: choose Advanced -> Proceed.
  3. Sign in with the admin account.

Manage it with:  medtunectl status | logs | restart | users | backup | update FILE.zip
Data lives in $PREFIX/data. Hostinger destroys an instance (and its data) when credits run out:
run 'medtunectl backup' and copy the file off the server regularly.
DONE
