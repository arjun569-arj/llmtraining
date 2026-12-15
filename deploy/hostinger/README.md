# Running MedTune Studio on a Hostinger GPU instance

This sets MedTune Studio up as a service on a Hostinger GPU instance running Ubuntu 24.04. It serves HTTPS with
login on, runs as its own non-root account, restarts by itself, and is managed with one command, `medtunectl`.

## 1. Create the instance

In hPanel: **GPU → Create instance**.

- **Template:** Ubuntu 24.04 (not Unsloth or JupyterLab; MedTune brings its own environment).
- **GPU:**

  | GPU | Good for |
  |---|---|
  | RTX 4090, 24 GB | Demos and pilots with 7-8B models (Qwen3-8B) in 4-bit; long benefit documents fit with batch size 1 |
  | L40S, 48 GB | Comfortable for 8B with long documents, or 14B in 4-bit |
  | A100, 80 GB | 14B models, larger batches, faster rounds |
  | H200 / B200 | Only if you need 30B+ models; expensive by the hour |

- **SSH key:** add yours. Note the SSH port shown for the instance (Hostinger uses a non-standard port).

Instances are billed by the hour while they exist, even when idle, and **an instance and its data are destroyed if
the account runs out of credits**. Keep backups off the server (step 5).

## 2. Copy the app to the server

From your computer, in the folder with `medtune_studio.zip` (replace the port and IP with yours):

```bash
scp -P 2222 medtune_studio.zip root@203.0.113.10:/root/
ssh -p 2222 root@203.0.113.10
```

## 3. Install

On the server:

```bash
cd /root && python3 -m zipfile -e medtune_studio.zip . && cd medtune_studio
sudo bash deploy/hostinger/install.sh --admin yourname
```

It asks for the admin password, then:

- installs Python packages and the right PyTorch build for the GPU's driver (CUDA 12.6 or 12.8; RTX 5090 and B200
  need 12.8)
- creates the `medtune` service account and puts everything under `/opt/medtune`:
  `app` (code), `venv`, `data` (documents, datasets, runs, users, audit log, model cache), `logs`, `backups`, `tls`
- makes a self-signed HTTPS certificate
- writes the settings to `/etc/medtune/medtune.env`
- starts the service and checks that it answers

Options: `--port 7860` (default), `--firewall` (turn on ufw allowing only SSH and the app port), `--no-tls` (only
behind your own HTTPS proxy), `--cuda cu126|cu128` (override the PyTorch build), `--install-driver` (if
`nvidia-smi` doesn't work; reboot afterwards and run the installer again).

## 4. Open it

hPanel → **GPU → your instance → Exposed services → Add service**: port **7860**, scheme **HTTPS**, protocol
**TCP**. Open the address it shows, starting with `https://`.

Hostinger doesn't provide domains or certificates for GPU instances, so the browser warns about the self-signed
certificate once. Choose *Advanced → Proceed*. The connection is still encrypted. To avoid the warning, put your own
certificate in `/opt/medtune/tls/cert.pem` and `key.pem` (for a domain you point at the instance) and run
`sudo medtunectl restart`.

Sign in with the admin account. Add colleagues in **Overview → Branding and access** with the role they need, or on
the server with `sudo medtunectl users add NAME --role trainer`.

## 5. Day to day

```bash
sudo medtunectl status          # running? GPU use, training runs, free disk
sudo medtunectl logs            # follow the log (Ctrl+C to leave)
sudo medtunectl restart         # after changing /etc/medtune/medtune.env
sudo medtunectl users list      # also: add NAME --role ..., passwd NAME, remove NAME
sudo medtunectl backup          # packs data/ without the model cache, prints the scp command to copy it off
sudo medtunectl restore FILE.tgz
sudo medtunectl update medtune_studio.zip   # new version; data, users and settings are kept
sudo medtunectl gpu             # nvidia-smi
```

- **Hugging Face token** (for gated models like Llama or Gemma): edit `/etc/medtune/medtune.env`, remove the `#`
  before `HF_TOKEN=`, paste the token, then `sudo medtunectl restart`.
- **Restarting the web app does not stop training runs**; `medtunectl stop` does. A stopped run can be resumed from
  its last checkpoint in **2 · Train**.
- **After a reboot**, the service starts by itself where systemd is available. Where it isn't, run
  `sudo medtunectl start`.
- **Backups:** run `sudo medtunectl backup` and copy the file to your computer with the `scp` command it prints,
  at least after every training round. Base models aren't included; they download again.

## Data on this server

Use a Hostinger GPU instance for demos and development with **public or made-up data**: the CMS Marketplace plans,
the sample plans, and the public medical datasets. Before putting a client's member or patient data on any server,
check that the hosting meets their requirements: a HIPAA Business Associate Agreement and US hosting for a US
health plan. See [DEPLOYMENT.md](../../DEPLOYMENT.md). For real client data, install inside the client's own
environment with the same installer or the Docker setup.

## If something goes wrong

| Symptom | Fix |
|---|---|
| `No working NVIDIA driver` | Use the Ubuntu 24.04 GPU template, or run the installer with `--install-driver`, reboot, run it again |
| `needs CUDA 12.8` | The driver is too old for this GPU; update it (`--install-driver`) and reboot |
| Status says *not answering* | `sudo medtunectl logs`; the first start can take a minute |
| `No users yet` | `sudo medtunectl users add NAME --role admin`, then `sudo medtunectl start` |
| Page doesn't open | Check the exposed service uses the same port as `MEDTUNE_PORT` and the scheme HTTPS; if you used `--firewall`, the port must be allowed (`sudo ufw status`) |
| Out of disk | Remove unused base models: `sudo rm -rf /opt/medtune/data/hf-cache/hub/models--ORG--NAME` |
