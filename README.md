# WAVEGUIDE//LAB

Interactive simulator for TE<sub>mn</sub> modes in a rectangular waveguide.
You enter a, b, m, n, εr, μr and f. A Python backend computes the cutoff
frequency, β, λg, Z_TE and the E/H fields, and the browser animates the field
lines and the waveform.

## Run locally

```bash
pip install -r requirements.txt
python server.py          # opens http://localhost:8765
```

## Deploy (Render, free)

1. Push this folder to a GitHub repository.
2. On render.com, choose **New → Blueprint** and pick the repository. Render
   reads `render.yaml` and creates the web service.
3. Wait for the build to finish, then open the `*.onrender.com` link.

On the free plan the app sleeps after 15 minutes without visitors. The next
visit takes about 30–60 s while it wakes up.

## Files

| File | Purpose |
| --- | --- |
| `server.py` | HTTP server: serves the page and the `/api/compute` endpoint |
| `te_waveguide.py` | TE<sub>mn</sub> field equations |
| `index.html` | Interface and animation |
| `requirements.txt` | Python packages (numpy) |
| `render.yaml` | Render deployment settings |
| `Dockerfile` | Container build for other hosts |
