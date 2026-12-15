# Deploying MedTune Studio for a health plan

This is the checklist for running MedTune Studio with real plan documents or member data. The software provides
login, roles, masking, an audit log and offline operation; the rest is how and where it is hosted and the
agreements around it. Confirm each item with the client's security and compliance teams.

## Where it runs

- **Run it where the data is allowed to be.** A US health plan's member data falls under HIPAA, and most plan
  contracts require it to stay in the US. Install MedTune inside the client's own data centre or in a US cloud
  account (the client's, or yours under a HIPAA Business Associate Agreement with them). Do not send their data to a
  server outside the agreed region.
- **One install per client.** Each client gets its own server or container, its own workspace volume and its own
  users. Do not mix clients' documents in one workspace.
- **GPU.** One NVIDIA GPU with 24 GB or more trains 7B-14B base models with 4-bit QLoRA; benefit documents need a
  max sequence length of about 3,000-8,000 tokens, so prefer 40-80 GB GPUs (L40S, A100, H100) for long contracts.

## Install

```bash
cp .env.example .env            # first start: set MEDTUNE_ADMIN_USER and MEDTUNE_ADMIN_PASSWORD
docker compose up -d --build
```

After the first sign-in, remove `MEDTUNE_ADMIN_PASSWORD` from `.env`. Add the other users in Overview → Branding
and access with the least role they need (reviewer for analysts, trainer for the people who train models).

Without Docker: `bash setup_linux.sh`, with `MEDTUNE_HOME` pointing at an encrypted data disk.

## Network

- The container listens only on the host's `127.0.0.1:7860`. Put a reverse proxy with HTTPS in front (nginx,
  Caddy, or the client's load balancer) and, ideally, their single sign-on or VPN in front of that.
- **Offline mode**: set `MEDTUNE_OFFLINE=1` to stop all internet access (no model list refresh, no downloads). Copy
  the base models into the cache first (`/data/hf-cache` in the container), for example from a machine that can
  download them.
- Usage pings from the web framework are off (`GRADIO_ANALYTICS_ENABLED=False`), and downloading compiled layers
  from the Hugging Face Hub during training is off (`USE_HUB_KERNELS=0`).
- Never use `--share` with real data.

## Data protection

- **Encryption at rest**: put the data volume on an encrypted disk (LUKS, BitLocker, or the cloud provider's
  encrypted volumes with client-managed keys).
- **Masking**: personal data in uploaded documents is masked by pattern (names after labels such as "Member:",
  member and policy IDs, dates of birth, SSNs, phones, emails, street addresses). It is a safeguard, not a certified
  de-identification method. Where the client has an approved de-identification process, run documents through it
  first.
- **Retention**: documents, pairs and review batches live under `<workspace>/payer/`. Agree how long they are kept
  and delete them (and their backups) when that period ends. Trained adapters do not contain document text, but they
  were learned from it: treat them as client property.
- **Backups**: back up the data volume, encrypted, to a location in the same region.

## Audit

- `<workspace>/audit/audit.jsonl` records sign-ins (including failed ones), uploads with file fingerprints, dataset
  builds, training runs, evaluations, translations, reviews, exports and user changes. Each entry is chained to the
  previous one by SHA-256; Overview → Audit log → **Show and check** detects removed or edited entries.
- Ship the file to the client's log system (SIEM) for long-term, tamper-resistant retention, for example with their
  standard log forwarder.

## Before go-live

- [ ] Business Associate Agreement (or the local equivalent) signed
- [ ] Hosting region and encryption confirmed in writing
- [ ] HTTPS and access control in front of the app; login on; roles assigned
- [ ] Offline mode on, or internet access limited to what was agreed
- [ ] Audit log forwarded to the client's log system
- [ ] Field accuracy measured on the client's own held-out documents, and the report card signed by their
      configuration lead
- [ ] Every generated configuration is reviewed by an analyst before loading (the intended use on the report card)
