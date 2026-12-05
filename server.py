"""
WAVEGUIDE//LAB  -  GUI server for the TE_mn rectangular waveguide project.

Physics is done here in Python (reusing te_fields() from te_waveguide.py);
the browser only animates the returned phasors as Re{F e^{j w t}}.

Run locally:  python server.py   ->  http://localhost:8765
Deployed:     the host sets PORT; the server then listens on 0.0.0.0:$PORT.
Needs only numpy (standard-library HTTP server, no Flask).
"""
import json
import os
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import numpy as np

from te_waveguide import te_fields, C0, MU0, EPS0

HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOYED = "PORT" in os.environ                    # cloud hosts (Render, HF, Railway) set PORT
PORT = int(os.environ.get("PORT", 8765))
HOST = "0.0.0.0" if DEPLOYED else "127.0.0.1"


def pack(F):
    """Complex grid -> {re, im} rounded nested lists (keeps JSON small)."""
    return {"re": np.round(F.real, 5).tolist(), "im": np.round(F.imag, 5).tolist()}


def normalize(*fields):
    peak = max(float(np.abs(F).max()) for F in fields) or 1.0
    return [F / peak for F in fields]


def compute(p):
    a, b = p["a"] * 1e-3, p["b"] * 1e-3              # mm -> m
    m, n = int(p["m"]), int(p["n"])
    er, mur = p["er"], p["mur"]
    f = p["f"] * 1e9                                  # GHz -> Hz
    if a <= 0 or b <= 0 or er <= 0 or mur <= 0 or f <= 0:
        raise ValueError("a, b, er, mur and f must all be positive")
    if m < 1 or n < 0:
        raise ValueError("Need m >= 1 and n >= 0")

    eps, mu = EPS0 * er, MU0 * mur
    v = 1.0 / np.sqrt(mu * eps)
    eta = np.sqrt(mu / eps)
    kx, ky = m * np.pi / a, n * np.pi / b
    kc2 = kx ** 2 + ky ** 2
    fc = v * np.sqrt(kc2) / (2 * np.pi)
    w = 2 * np.pi * f
    k2 = w ** 2 * mu * eps
    propagating = f > fc

    if propagating:
        beta = np.sqrt(k2 - kc2)
        alpha = 0.0
        lam_g = 2 * np.pi / beta
        zlen = 2 * lam_g
    else:                                             # evanescent: e^{-j beta z} -> e^{-alpha z}
        alpha = np.sqrt(kc2 - k2)
        beta = -1j * alpha
        lam_g = None
        zlen = 4.0 / alpha

    x0 = p.get("x0")
    x0 = a / (4 * m) if x0 in (None, "") else float(x0) * 1e-3
    z0 = lam_g / 4 if propagating else 0.0

    # x-y plane
    NX, NY = 64, max(16, int(64 * b / a))
    X, Y = np.meshgrid(np.linspace(0, a, NX), np.linspace(0, b, NY))
    Ex, Ey, Hx, Hy, Hz = te_fields(X, Y, z0, a, b, m, n, beta, w, mu, kx, ky, kc2)
    Ex, Ey = normalize(Ex, Ey)
    Hx, Hy, Hz = normalize(Hx, Hy, Hz)

    # y-z plane (fixed x0)
    NZ, NY2 = 128, 32
    Z, Y2 = np.meshgrid(np.linspace(0, zlen, NZ), np.linspace(0, b, NY2))
    Ex2, Ey2, Hx2, Hy2, Hz2 = te_fields(x0, Y2, Z, a, b, m, n, beta, w, mu, kx, ky, kc2)
    Ey2, Ex2 = normalize(Ey2, Ex2)
    Hy2, Hz2 = normalize(Hy2, Hz2)

    # waveform along z at (x0, y_line)
    y_line = b / (4 * n) if n else b / 2
    zl = np.linspace(0, zlen, 400)
    Exl, Eyl, Hxl, Hyl, Hzl = te_fields(x0, y_line, zl, a, b, m, n, beta, w, mu, kx, ky, kc2)
    Eyl, = normalize(Eyl)
    Hxl, Hzl = normalize(Hxl, Hzl)

    # cutoff table: all TE modes (m,n) up to 4, sorted
    modes = []
    for i in range(0, 5):
        for j in range(0, 5):
            if i == 0 and j == 0:
                continue
            fci = v * np.hypot(i * np.pi / a, j * np.pi / b) / (2 * np.pi)
            modes.append({"m": i, "n": j, "fc": fci / 1e9, "prop": bool(f > fci)})
    modes.sort(key=lambda d: d["fc"])

    ratio = fc / f
    res = {
        "fc": fc / 1e9, "f": f / 1e9, "propagating": bool(propagating),
        "kc": float(np.sqrt(kc2)), "k": float(np.sqrt(k2)),
        "lam0": v / f * 1e3,
        "x0": x0 * 1e3, "z0": z0 * 1e3, "y_line": y_line * 1e3, "zlen": zlen * 1e3,
        "a": a * 1e3, "b": b * 1e3, "m": m, "n": n,
        "modes": modes[:14],
        "n_prop": sum(d["prop"] for d in modes),
        "xy": {"Ex": pack(Ex), "Ey": pack(Ey), "Hx": pack(Hx), "Hy": pack(Hy), "Hz": pack(Hz)},
        "yz": {"Ey": pack(Ey2), "Ex": pack(Ex2), "Hy": pack(Hy2), "Hz": pack(Hz2)},
        "line": {"z": (zl * 1e3).round(4).tolist(), "Ey": pack(Eyl), "Hx": pack(Hxl), "Hz": pack(Hzl)},
    }
    if propagating:
        res.update(beta=float(beta), alpha=0.0, lam_g=lam_g * 1e3,
                   vp=v / np.sqrt(1 - ratio ** 2), vg=v * np.sqrt(1 - ratio ** 2),
                   Z=eta / np.sqrt(1 - ratio ** 2))
    else:
        res.update(beta=0.0, alpha=float(alpha), lam_g=None, vp=None, vg=None, Z=None,
                   atten_db=float(alpha * 20 / np.log(10)))   # dB per metre
    return res


class Handler(BaseHTTPRequestHandler):
    def send_body(self, code, data, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):           # only the page is public, not the source files
            with open(os.path.join(HERE, "index.html"), "rb") as fh:
                self.send_body(200, fh.read(), "text/html; charset=utf-8")
        elif path == "/health":                     # used by the host to check the app is alive
            self.send_body(200, b"ok", "text/plain")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/compute":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 10_000:                     # inputs are tiny; refuse oversized requests
                raise ValueError("request too large")
            body = json.loads(self.rfile.read(length))
            out, code = compute(body), 200
        except Exception as e:                       # report bad input to the UI
            out, code = {"error": str(e)}, 400
        self.send_body(code, json.dumps(out).encode(), "application/json")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    url = f"http://localhost:{PORT}"
    print(f"WAVEGUIDE//LAB listening on {HOST}:{PORT}" + ("" if DEPLOYED else f"  ->  open {url}") +
          "  (Ctrl+C to stop)", flush=True)
    if not DEPLOYED and not os.environ.get("NO_BROWSER"):
        webbrowser.open(url)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
