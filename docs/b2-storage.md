# B2 Cloud Storage

Pipeline runs are optionally synced to a Backblaze B2 bucket.  Uploads happen
in the background after a run completes and never block the pipeline or affect
GPU timing measurements.  The dashboard can list and lazily download remote
runs from the same bucket.

## Prerequisites

- A [Backblaze](https://www.backblaze.com) account with B2 enabled
- [rclone](https://rclone.org) installed on each machine

## 1 — Create a Backblaze bucket and application key

1. Log in to Backblaze → **B2 Cloud Storage** → **Buckets** → **Create a
   Bucket**.
   - Choose a globally-unique name (e.g. `shader-surrogates-yourname`).
   - Set **Private** access.
2. Go to **App Keys** → **Add a New Application Key**.
   - Allow access to the bucket you just created.
   - Set permissions: **Read and Write**.
   - Note the **keyID** and **applicationKey** that are shown once — they
     cannot be retrieved again.

## 2 — Install rclone

### Windows

```powershell
winget install Rclone.Rclone
# or: choco install rclone
# or: download rclone.exe from https://rclone.org/downloads/ and add to PATH
```

### Linux

```bash
sudo apt install rclone          # Debian/Ubuntu
# or:
curl https://rclone.org/install.sh | sudo bash
```

Verify:

```bash
rclone version
```

## 3 — Configure credentials

Copy `.env.example` to `.env` and fill in your values:

```ini
B2_KEY_ID=your_key_id_here
B2_APPLICATION_KEY=your_application_key_here
B2_BUCKET=shader-surrogates-yourname
```

The pipeline and dashboard load `.env` automatically at startup.  Existing
shell environment variables always take precedence over `.env`, so you can
also export them in your shell profile.

**Never commit `.env`** — it is listed in `.gitignore`.

The orchestrator converts your credentials into rclone environment variables
at runtime (no `rclone.conf` file is written):

```
RCLONE_CONFIG_B2MAIN_TYPE=b2
RCLONE_CONFIG_B2MAIN_ACCOUNT=<B2_KEY_ID>
RCLONE_CONFIG_B2MAIN_KEY=<B2_APPLICATION_KEY>
```

## 4 — Enable sync in a pipeline config

Add a `sync` block to any config file:

```json
{
  "shader_id": "XdSGRy",
  "optimization": { "backend": "mlp" },
  "sync": {
    "enabled": true,
    "upload_dataset": false
  }
}
```

| Key              | Default | Notes                                          |
|------------------|---------|------------------------------------------------|
| `enabled`        | `true`  | Upload this run to B2 after it completes       |
| `upload_dataset` | `false` | Also upload `dataset/dataset.npz` (can be large) |

The dataset is excluded from uploads by default because it can be hundreds of
MB and is reproducible from the config.

## 5 — Remote folder layout

```
<bucket>/
├── runs/
│   └── sdSphere_diffuse_2026-05-14_120001_a1b2/   ← one folder per run
│       ├── summary.json
│       ├── config.json
│       ├── resolved_config.json
│       ├── sweep/
│       │   └── trials/
│       │       └── trial_abc123/
│       │           ├── eval_report.json
│       │           ├── hparams.json
│       │           ├── reference.png
│       │           └── inference.png
│       └── .sync_status.json                       ← upload status marker
└── suites/
    └── suite_objectives_2026-05-14_120000/         ← suite manifest only
        ├── suite_summary.json
        ├── suite.log
        └── configs/
```

## 6 — Dashboard remote listing

Start the dashboard as usual:

```bash
uv run tools/run_dashboard.py output/
```

If `B2_KEY_ID`, `B2_APPLICATION_KEY`, and `B2_BUCKET` are set, the dashboard
automatically lists remote runs alongside local ones.  Remote-only runs are
shown with a **☁ Remote** badge and italicised in the table.  Click a remote
run, then **☁ Download & view** to fetch its core artefacts (summary +
trial eval reports) and render the full detail view.  Images and weights are
downloaded only if you request the trial detail.

## 7 — Downloading runs in figure scripts

Use the orchestrator directly in standalone scripts:

```python
from pathlib import Path
from sync.orchestrator import RunSyncOrchestrator

orch = RunSyncOrchestrator.try_create(Path("output"))
if orch is None:
    raise SystemExit("B2 not configured")

# Download the full run (all files, trials, images):
run_dir = orch.ensure_run_local("sdSphere_diffuse_2026-05-14_120001_a1b2")

# Download a specific file — returns Path to the local file:
summary_file = orch.ensure_local("sdSphere_diffuse_2026-05-14_120001_a1b2", "summary.json")
stats_file   = orch.ensure_local("sdSphere_diffuse_2026-05-14_120001_a1b2", "dataset/stats.json")

# Download a directory subtree (trailing slash = directory):
sweep_dir = orch.ensure_local("sdSphere_diffuse_2026-05-14_120001_a1b2", "sweep/")

# Download a specific trial — trial_id is the full folder name:
trial_dir = orch.ensure_trial_local("sdSphere_diffuse_2026-05-14_120001_a1b2", "trial_abc123")
```

All methods are **idempotent** — already-present local files are never
re-downloaded.

## 8 — Upload status

Each uploaded run gains a `.sync_status.json` file:

```json
{"status": "done", "finished_at": "2026-05-14T12:05:33+00:00"}
```

Possible values: `"uploading"`, `"done"`, `"failed"`.

## 9 — Shader assets

The same bucket can hold the shader dataset (`shadertoys/`, `slangtoys/` and the
`media/` files a shader needs), so it does not have to be copied between machines
by hand. Both tools read the credentials from section 3.

```bash
# Upload one shader, or every shader found locally:
uv run tools/upload_shadertoy.py --shader-id Xds3zN
uv run tools/upload_shadertoy.py

# Download one shader, or every shader on the remote (skips those already local):
uv run tools/download_shadertoy.py --shader-id Xds3zN
uv run tools/download_shadertoy.py
```

Uploads skip shaders already present on the remote unless `--force` is given;
`--no-shadertoy` leaves out the original `shader.json`.

## Troubleshooting

| Symptom | Check |
|---|---|
| "B2 sync not configured" in log | Verify `.env` has all three required vars |
| "rclone not found on PATH" | Install rclone and restart terminal / IDE |
| Upload `"failed"` in `.sync_status.json` | Run `rclone ls b2main:bucket/runs` manually to test credentials |
| Dashboard shows no remote runs | Confirm runs were uploaded with `sync.enabled: true` in their config |
