"""
Project 12: TE_mn mode in a rectangular waveguide (a x b), propagating along +z.

Computes the cutoff frequency and plots E and H field lines in
  * the x-y (cross-section) plane, at a fixed z0
  * the y-z (longitudinal) plane, at a fixed x0

TE_mn field expressions (Hz = H0 cos(kx x) cos(ky y) e^{-j beta z}):
  Ex =  j w mu ky / kc^2 * H0 cos(kx x) sin(ky y) e^{-j beta z}
  Ey = -j w mu kx / kc^2 * H0 sin(kx x) cos(ky y) e^{-j beta z}
  Ez =  0
  Hx =  j beta kx / kc^2 * H0 sin(kx x) cos(ky y) e^{-j beta z}
  Hy =  j beta ky / kc^2 * H0 cos(kx x) sin(ky y) e^{-j beta z}
  Hz =  H0 cos(kx x) cos(ky y) e^{-j beta z}
with kx = m pi/a, ky = n pi/b, kc^2 = kx^2 + ky^2,
beta = sqrt(w^2 mu eps - kc^2),  fc = kc / (2 pi sqrt(mu eps)).
Plots show the real (instantaneous, t = 0) fields.
"""
import numpy as np

C0 = 299792458.0
MU0 = 4e-7 * np.pi
EPS0 = 1.0 / (MU0 * C0**2)


def ask(prompt, default, cast=float):
    s = input(f"{prompt} [{default}]: ").strip()
    return cast(s) if s else default


def te_fields(x, y, z, a, b, m, n, beta, w, mu, kx, ky, kc2):
    """Complex field components (H0 = 1) at points (x, y, z)."""
    ph = np.exp(-1j * beta * z)
    cx, sx = np.cos(kx * x), np.sin(kx * x)
    cy, sy = np.cos(ky * y), np.sin(ky * y)
    Ex = 1j * w * mu * ky / kc2 * cx * sy * ph
    Ey = -1j * w * mu * kx / kc2 * sx * cy * ph
    Hx = 1j * beta * kx / kc2 * sx * cy * ph
    Hy = 1j * beta * ky / kc2 * cx * sy * ph
    Hz = cx * cy * ph
    return Ex, Ey, Hx, Hy, Hz


def main():
    import matplotlib.pyplot as plt   # only the standalone script plots; the web server needs numpy only
    print("=== TE_mn mode in a rectangular waveguide ===")
    a = ask("Width a (m)", 0.02286)      # WR-90 default
    b = ask("Height b (m)", 0.01016)
    m = ask("Mode index m (>=1)", 1, int)
    n = ask("Mode index n (>=0)", 0, int)
    er = ask("Relative permittivity er", 1.0)
    mur = ask("Relative permeability mur", 1.0)

    if m < 1 or n < 0:
        raise ValueError("Need m >= 1 and n >= 0")

    eps, mu = EPS0 * er, MU0 * mur
    v = 1.0 / np.sqrt(mu * eps)
    kx, ky = m * np.pi / a, n * np.pi / b
    kc2 = kx**2 + ky**2
    fc = v * np.sqrt(kc2) / (2 * np.pi)

    print(f"\nCutoff frequency of TE{m}{n}: fc = {fc/1e9:.4f} GHz")
    print("Cutoff table (GHz) for m = 1..3, n = 0..3:")
    print("        " + "".join(f"n={j:<9d}" for j in range(4)))
    for i in range(1, 4):
        row = [v * np.sqrt((i*np.pi/a)**2 + (j*np.pi/b)**2) / (2*np.pi) / 1e9
               for j in range(4)]
        print(f"m={i}     " + "".join(f"{r:<11.4f}" for r in row))

    f = ask("\nOperating frequency (Hz) (must exceed fc)", round(1.5 * fc, 3))
    if f <= fc:
        print("Warning: f <= fc -> mode is evanescent; using f = 1.5 fc for plots.")
        f = 1.5 * fc
    w = 2 * np.pi * f
    beta = np.sqrt(w**2 * mu * eps - kc2)
    lam_g = 2 * np.pi / beta
    print(f"beta = {beta:.3f} rad/m, guide wavelength = {lam_g*1e3:.3f} mm")

    x0 = ask("x0 for the y-z plane (m)", a / (4 * m))   # sin and cos both nonzero
    # transverse fields carry a factor j -> choose z0 = lam_g/4 so they are real & maximal
    z0 = lam_g / 4

    # ---------------- x-y plane ----------------
    N = 200
    xv = np.linspace(0, a, N)
    yv = np.linspace(0, b, N)
    X, Y = np.meshgrid(xv, yv)
    Ex, Ey, Hx, Hy, Hz = te_fields(X, Y, z0, a, b, m, n, beta, w, mu, kx, ky, kc2)
    Ex, Ey, Hx, Hy = Ex.real, Ey.real, Hx.real, Hy.real

    # ---------------- y-z plane ----------------
    nz, ny = 400, 100
    zv = np.linspace(0, 2 * lam_g, nz)
    yv2 = np.linspace(0, b, ny)
    Z, Y2 = np.meshgrid(zv, yv2)
    Ex2, Ey2, Hx2, Hy2, Hz2 = te_fields(x0, Y2, Z, a, b, m, n, beta, w, mu, kx, ky, kc2)
    Ey2, Hy2, Hz2 = Ey2.real, Hy2.real, Hz2.real   # Ez = 0 -> E has only Ey in this plane
    Ex2 = Ex2.real                                 # normal to the plane

    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"TE{m}{n} mode, a={a*1e3:.2f} mm, b={b*1e3:.2f} mm, "
                 f"er={er}, mur={mur}, f={f/1e9:.3f} GHz (fc={fc/1e9:.3f} GHz)")

    # E in x-y
    Emag = np.hypot(Ex, Ey)
    c = ax[0, 0].contourf(X * 1e3, Y * 1e3, Emag, 30, cmap="Blues", alpha=0.6)
    ax[0, 0].streamplot(xv * 1e3, yv * 1e3, Ex, Ey, color="r", density=1.5, linewidth=1)
    ax[0, 0].set_title(f"E-field lines, x-y plane (z = {z0*1e3:.2f} mm)")
    ax[0, 0].set_xlabel("x (mm)"); ax[0, 0].set_ylabel("y (mm)")
    fig.colorbar(c, ax=ax[0, 0], label="|E_t|")

    # H in x-y (transverse lines) with Hz as shaded background
    c = ax[0, 1].contourf(X * 1e3, Y * 1e3, np.abs(Hz), 30, cmap="Greens", alpha=0.6)
    ax[0, 1].streamplot(xv * 1e3, yv * 1e3, Hx, Hy, color="b", density=1.5, linewidth=1)
    ax[0, 1].set_title("H-field lines (transverse), x-y plane\nshading = |Hz|")
    ax[0, 1].set_xlabel("x (mm)"); ax[0, 1].set_ylabel("y (mm)")
    fig.colorbar(c, ax=ax[0, 1], label="|Hz|")

    # E in y-z : only Ey exists in-plane -> arrows along y
    c = ax[1, 0].contourf(Z * 1e3, Y2 * 1e3, Ey2, 30, cmap="RdBu_r", alpha=0.6)
    s = (slice(None, None, 6), slice(None, None, 10))
    ax[1, 0].quiver(Z[s] * 1e3, Y2[s] * 1e3, np.zeros_like(Ey2[s]), Ey2[s],
                    color="r", pivot="mid")
    ax[1, 0].set_title(f"E-field, y-z plane (x = {x0*1e3:.2f} mm), Ez = 0")
    ax[1, 0].set_xlabel("z (mm)"); ax[1, 0].set_ylabel("y (mm)")
    fig.colorbar(c, ax=ax[1, 0], label="Ey")

    # H in y-z : (Hz, Hy) lines are closed loops
    c = ax[1, 1].contourf(Z * 1e3, Y2 * 1e3, np.hypot(Hy2, Hz2), 30, cmap="Greens", alpha=0.6)
    ax[1, 1].streamplot(zv * 1e3, yv2 * 1e3, Hz2, Hy2, color="b", density=1.5, linewidth=1)
    ax[1, 1].set_title("H-field lines, y-z plane")
    ax[1, 1].set_xlabel("z (mm)"); ax[1, 1].set_ylabel("y (mm)")
    fig.colorbar(c, ax=ax[1, 1], label="|H|")

    plt.tight_layout()
    plt.savefig("te_waveguide_python.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
