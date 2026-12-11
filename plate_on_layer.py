"""
plate_on_layer.py

Flexible circular plate resting on an elastic layer bonded to an elastic
half-space, with surface / interface stress effects (Gurtin-Murdoch).
Energy (Ritz) method:

    w(r) = sum_{m=0}^{N-1} alpha_m (r/a)^(2m)  +  ao * r^2 ln r

The contact pressure under the plate is found from the flexibility matrix
of the layered medium (ring elements).

Python version of plate_on_layer.f90 (rewritten from AFLEXIBLE by
S. Tirapat).  Same physics and same results.

Units: lengths are normalised by the intrinsic length Lambda (BL),
       stresses and moduli by mu of the layer.

Usage
-----
    python plate_on_layer.py                 # default values, writes files
    python plate_on_layer.py --plot          # also shows the pressure plot

    # inside Python / Jupyter:
    from plate_on_layer import run
    res = run(tau1=1.0, ibc=1, xi_max=300)
    res["r"], res["sigma"], res["w"], res["alpha"]

Requires: numpy, scipy  (matplotlib only for --plot)
"""
import sys
import time

import numpy as np
from scipy.special import j0, j1

# ---------------------------------------------------------------------------
#  INPUT (defaults = the original program)
# ---------------------------------------------------------------------------
DEFAULTS = dict(
    surface=1,        # 1 = surface effects, 0 = classical
    load_type=2,      # 1 = point load P, 2 = uniform load q
    ibc=2,            # plate edge: 0 simply, 1 clamped, 2 free
    n_terms=6,        # N, number of polynomial terms in w(r)
    n_elem=40,        # NE, number of ring elements
    a=10.0,           # plate radius               (/Lambda)
    hp=5.0,           # plate thickness            (/Lambda)
    h=50.0,           # layer thickness t          (/Lambda)
    z=1.0e-5,         # depth where u_z is taken   (/Lambda)
    load=1.0,         # P [N] or q [N/m^2] (divided by mu1 below)
    # layer: bulk Lame [N/m^2] and surface constants [N/m]  (Al(111))
    lam1=58.17e9, mu1=26.13e9, tau1=1.5, lams1=6.8511, mus1=-0.376,
    # half-space and layer/half-space interface
    lam2=78.0849e9, mu2=40.2256e9, tau2=0.6056, lams2=4.4939, mus2=2.7779,
    # plate: bulk and surface constants
    Ep=199.4201e9, nu_p=0.31, taup=-0.1154, musp=1.6550, lamsp=-1.2470,
    penalty=1.0,      # weight of the edge conditions (Lambda)
    xi_max=100.0,     # upper limit of the Hankel integral
    dxi=0.1,          # panel width of the xi-quadrature
    n_gauss=16,       # Gauss points per panel
    tag="result",     # prefix of output files
)


# ---------------------------------------------------------------------------
#  Dimensionless constants
# ---------------------------------------------------------------------------
def derive_constants(p):
    c = {}
    c["BL"] = (p["lams1"] + 2 * p["mus1"]) * (p["lam1"] + 2 * p["mu1"]) / (
        2 * p["mu1"] * (p["lam1"] + p["mu1"]))
    mu1, BL = p["mu1"], c["BL"]

    c["L1"] = (p["lam1"] + mu1) / mu1
    c["u2"] = p["mu2"] / mu1
    c["L2"] = (p["lam2"] + p["mu2"]) / mu1

    s = 1.0 if p["surface"] == 1 else 0.0
    c["Ts1"] = s * p["tau1"] / (mu1 * BL)
    c["Ks1"] = s * (p["lams1"] + 2 * p["mus1"]) / (mu1 * BL)
    c["Ts2"] = s * p["tau2"] / (mu1 * BL)
    c["Ks2"] = s * (p["lams2"] + 2 * p["mus2"]) / (mu1 * BL)
    Tsp = s * p["taup"] / (mu1 * BL)
    usp = s * p["musp"] / (mu1 * BL)
    lsp = s * p["lamsp"] / (mu1 * BL)
    c["Tsp"] = Tsp

    # plate rigidities including surface elasticity
    hp, nu = p["hp"], p["nu_p"]
    Ep = p["Ep"] / mu1
    Dclassic = Ep * hp**3 / (12 * (1 - nu**2))
    c["Ep"] = Ep
    c["D"] = Dclassic + (lsp + 2 * usp) * hp**2 / 2 - Tsp * nu * hp**2 / (6 * (1 - nu))
    c["D1"] = nu * Dclassic + (lsp + Tsp) * hp**2 / 2 - Tsp * nu * hp**2 / (6 * (1 - nu))

    # loads (normalised by mu1)
    c["P"] = p["load"] / mu1 if p["load_type"] == 1 else 0.0
    c["q"] = p["load"] / mu1 if p["load_type"] != 1 else 0.0
    c["ao"] = c["P"] / (8 * np.pi * Dclassic)   # same as the original program
    return c


# ---------------------------------------------------------------------------
#  Kernel of the layered medium (vectorised over xi).
#  For a surface pressure with Hankel transform P(xi):
#        u_z(r,z) = Integral_0^inf  G(xi) * P(xi) * J0(xi r) dxi
#  Rows 1-2: top surface, rows 3-4: interface with the half-space
#  (half-space constants E,F already eliminated).  Columns 3-4 are scaled
#  by exp(-h xi) and rows 3-4 by exp(+h xi) so nothing overflows.
#  Unknowns: y = (2 xi^3 A, 2 xi^2 B, 2 xi^3 C', 2 xi^2 D'), unit load.
# ---------------------------------------------------------------------------
def layer_kernel(xi, p, c):
    L1, u2, L2 = c["L1"], c["u2"], c["L2"]
    Ts1, Ks1, Ts2, Ks2 = c["Ts1"], c["Ks1"], c["Ts2"], c["Ks2"]
    h, z = p["h"], p["z"]

    xh = h * xi
    e1 = np.exp(-xh)
    cc = L2 + 2 * u2

    M = np.empty((xi.size, 4, 4))
    # top surface, normal stress (residual surface stress Ts1)
    M[:, 0, 0] = L1 + L1 * Ts1 * xi / 2
    M[:, 0, 1] = 1 + Ts1 * xi
    M[:, 0, 2] = (L1 * Ts1 * xi / 2 - L1) * e1
    M[:, 0, 3] = (1 - Ts1 * xi) * e1
    # top surface, shear stress (surface modulus Ks1)
    M[:, 1, 0] = L1 + Ks1 * L1 * xi / 2
    M[:, 1, 1] = 1 - L1 - Ks1 * L1 * xi / 2
    M[:, 1, 2] = (L1 - Ks1 * L1 * xi / 2) * e1
    M[:, 1, 3] = (L1 - 1 - Ks1 * L1 * xi / 2) * e1
    # interface z = h (Ts2)
    M[:, 2, 0] = L1 * (Ts2 * xi - 2 * u2 + 2) / 2 * e1
    M[:, 2, 1] = e1 * (((2 + L1 * xh) * (Ts2 * xi - 2 * u2) + 2 + 2 * L1 * xh) / 2
                       + u2**2 * (L1 + 2) / cc)
    M[:, 2, 2] = -L1 - L1 * L2 * u2 / cc + L1 * Ts2 * xi / 2
    M[:, 2, 3] = (-Ts2 * xi * (1 - L1 * xh / 2) + u2 * (2 - L1 * xh) + (1 - L1 * xh)
                  + u2**2 * (L1 + 2 * L1 * xh - 2) / cc)
    # interface z = h (Ks2)
    M[:, 3, 0] = L1 * (Ks2 * xi - 2 * u2 + 2) / 2 * e1
    M[:, 3, 1] = e1 * ((L1 * (xh - 1) * (2 - 2 * u2 + Ks2 * xi) + 2) / 2
                       - u2**2 * (L1 + 2) / cc)
    M[:, 3, 2] = L1 - Ks2 * L1 * xi / 2 + L1 * L2 * u2 / cc
    M[:, 3, 3] = ((1 + xh) * (L1 + L1 * u2 - Ks2 * L1 * xi / 2) - 1
                  - u2**2 * (L1 + 2 * L1 * xh - 2) / cc)

    rhs = np.zeros((xi.size, 4, 1))
    rhs[:, 0, 0] = 1.0                       # unit vertical load on top
    y = np.linalg.solve(M, rhs)[:, :, 0]     # all 4x4 systems at once

    return -L1 / 2 * ((y[:, 0] + y[:, 1] * (2 / L1 + xi * z)) * np.exp(-xi * z)
                      + (y[:, 2] - y[:, 3] * (2 / L1 - xi * z)) * np.exp(xi * (z - h)))


# ---------------------------------------------------------------------------
#  Flexibility matrix F[i,j] = u_z at the centre of ring i due to a unit
#  pressure on ring j.  Composite Gauss-Legendre on [0, xi_max];
#  G(xi) is evaluated once per node, then F = J0 @ diag(w G) @ Pring.
# ---------------------------------------------------------------------------
def flexibility_matrix(redge, rc, p, c):
    npan = int(np.ceil(p["xi_max"] / p["dxi"]))
    xg, wg = np.polynomial.legendre.leggauss(p["n_gauss"])
    width = p["xi_max"] / npan
    left = np.arange(npan)[:, None] * width
    xq = (left + 0.5 * width * (xg + 1)).ravel()
    wq = np.tile(0.5 * width * wg, npan)

    gw = wq * layer_kernel(xq, p, c)                   # kernel x weight
    # Hankel transform of a unit ring load: -[r J1(xi r)/xi] between edges
    S = redge[None, :] * j1(xq[:, None] * redge[None, :]) / xq[:, None]
    Pr = -(S[:, 1:] - S[:, :-1]) * gw[:, None]         # (nq, ne)
    J0 = j0(rc[:, None] * xq[None, :])                 # (ne, nq)
    return J0 @ Pr


# ---------------------------------------------------------------------------
#  Plate: Hessian of the strain energy
#     U = pi Int [ D (w''^2 + (w'/r)^2) + 2 D1 w'' w'/r + 2 Tsp w'^2 ] r dr
#  for the basis phi_m = (r/a)^(2m), and the gradient of the cross terms
#  with ao r^2 ln r.  All integrals in closed form.
# ---------------------------------------------------------------------------
def plate_matrices(p, c):
    N, a = p["n_terms"], p["a"]
    D, D1, Tsp, ao = c["D"], c["D1"], c["Tsp"], c["ao"]
    la = np.log(a)
    Kp = np.zeros((N, N))
    Qp = np.zeros(N)
    for i in range(1, N):
        m = i
        for j in range(1, N):
            n = j
            kb = 4 * m * n * ((2 * m - 1) * (2 * n - 1) + 1) / ((2 * m + 2 * n - 2) * a**2)
            kc1 = 4 * m * n * (2 * m - 1) / ((2 * m + 2 * n - 2) * a**2)
            kc2 = 4 * m * n * (2 * n - 1) / ((2 * m + 2 * n - 2) * a**2)
            kt = 4 * m * n / (2 * m + 2 * n)
            Kp[i, j] = 2 * np.pi * (D * kb + D1 * (kc1 + kc2) + 2 * Tsp * kt)
        qb = 4 * m * la + 2 * (3 * m - 2)
        qc = 4 * m * la + 2 * m
        qt = a**2 * (4 * m * la / (2 * m + 2) + 4 * m**2 / (2 * m + 2) ** 2)
        Qp[i] = 2 * np.pi * ao * (D * qb + D1 * qc + 2 * Tsp * qt)
    return Kp, Qp


# ---------------------------------------------------------------------------
#  Edge conditions at r = a:   B @ alpha + ao * b0 = 0
# ---------------------------------------------------------------------------
def edge_conditions(p, c):
    a, D, D1, Tsp = p["a"], c["D"], c["D1"], c["Tsp"]
    m = np.arange(p["n_terms"], dtype=float)
    la = np.log(a)

    defl = np.ones_like(m)
    slope = 2 * m / a
    moment = (D * 2 * m * (2 * m - 1) + D1 * 2 * m) / a**2       # D w'' + D1 w'/r
    shear = -D * (2 * m) ** 2 * (2 * m - 2) / a**3 + 2 * Tsp * 2 * m / a
    defl0 = a**2 * la
    slope0 = a * (1 + 2 * la)
    moment0 = D * (3 + 2 * la) + D1 * (1 + 2 * la)
    shear0 = -4 * D / a + 2 * Tsp * a * (1 + 2 * la)

    if p["ibc"] == 0:     # simply supported: w = 0, M = 0
        return np.array([defl, moment]), np.array([defl0, moment0])
    if p["ibc"] == 1:     # clamped: w = 0, w' = 0
        return np.array([defl, slope]), np.array([defl0, slope0])
    return np.array([moment, shear]), np.array([moment0, shear0])   # free


# ---------------------------------------------------------------------------
#  Main calculation
# ---------------------------------------------------------------------------
def run(verbose=True, write_files=False, **overrides):
    """Run one case. Keyword arguments override DEFAULTS.
    Returns a dict with r, sigma (sigma_zz/mu1), w, alpha, F, constants."""
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown input(s): {sorted(unknown)}")
    p = {**DEFAULTS, **overrides}
    c = derive_constants(p)
    t0 = time.perf_counter()
    N, ne, a = p["n_terms"], p["n_elem"], p["a"]

    # ring elements
    redge = np.linspace(0.0, a, ne + 1)
    rc = 0.5 * (redge[:-1] + redge[1:])
    dr = np.diff(redge)

    # xi_max must resolve the element size (tested: xi_max*dr >= ~50)
    if verbose and p["xi_max"] * dr.min() < 49.99:
        print(f" NOTE: xi_max is small for this mesh, recommended "
              f"xi_max >= {50 / dr.min():.1f} (results near the edge change)")

    # flexibility matrix of the medium
    F = flexibility_matrix(redge, rc, p, c)

    # contact pressure for each basis function: F T = [phi_m, r^2 ln r]
    W = (rc[:, None] / a) ** (2 * np.arange(N)[None, :])
    w0c = rc**2 * np.log(rc)
    T = np.linalg.solve(F, np.column_stack([W, w0c]))
    Tw, T0 = T[:, :N], T[:, N]

    # strain energy of the medium: (1/2) Int sigma w dA
    wt = np.pi * rc * dr
    Kh = W.T @ (wt[:, None] * Tw)
    Qh = c["ao"] * ((W * (wt * T0)[:, None]).sum(0) + (wt * w0c) @ Tw)

    # plate, edge conditions, loads
    Kp, Qp = plate_matrices(p, c)
    B, b0 = edge_conditions(p, c)
    fload = np.pi * c["q"] * a**2 / np.arange(1, N + 1)   # Int q phi 2 pi r dr
    fload[0] += c["P"]                                    # point load at r = 0

    # total system  Kt alpha = rhs
    Kt = Kp + Kh + Kh.T + p["penalty"] * B.T @ B
    rhs = fload - Qp - Qh - p["penalty"] * c["ao"] * B.T @ b0
    alpha = np.linalg.solve(Kt, rhs)

    sigma = Tw @ alpha + c["ao"] * T0
    w = W @ alpha + c["ao"] * w0c
    elapsed = time.perf_counter() - t0

    if verbose:
        print(f" Lambda (BL) = {c['BL']:.6e} m")
        print(" Ts1 Ks1 Ts2 Ks2 = " + "  ".join(f"{c[k]:.6e}" for k in ("Ts1", "Ks1", "Ts2", "Ks2")))
        print(f" Ep  D   D1      = {c['Ep']:.6e}  {c['D']:.6e}  {c['D1']:.6e}")
        print(f" ao              = {c['ao']:.6e}")
        print(f" Elapsed time = {elapsed:.3f} s")

    res = dict(r=rc, sigma=sigma, w=w, alpha=alpha,
               alpha_r=alpha / a ** (2 * np.arange(N)), F=F,
               params=p, const=c)

    if write_files:
        tag = p["tag"]
        np.savetxt(f"{tag}_pressure.txt", np.column_stack([rc, sigma, w]),
                   fmt="%18.9e", header="r/Lambda  sigma_zz/mu1  w/Lambda")
        np.savetxt(f"{tag}_coeff.txt",
                   np.column_stack([np.arange(1, N + 1), alpha, res["alpha_r"]]),
                   fmt=["%4d", "%26.15e", "%26.15e"],
                   header="i  alpha for (r/a)^(2(i-1))  alpha for r^(2(i-1))")
        if verbose:
            print(f" Results written to {tag}_pressure.txt / {tag}_coeff.txt")
    return res


if __name__ == "__main__":
    res = run(write_files=True)
    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt
        plt.plot(res["r"], res["sigma"], "o-", ms=3)
        plt.xlabel(r"$r/\Lambda$")
        plt.ylabel(r"$\sigma_{zz}/\mu_1$")
        plt.title("Contact pressure under the plate")
        plt.grid(alpha=0.3)
        plt.show()
