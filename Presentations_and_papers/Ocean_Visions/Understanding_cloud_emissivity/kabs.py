"""Broadband longwave mass absorption coefficient of liquid and ice spheres.

Computes the spectral mass absorption coefficient k_m(lambda, r_e) of a gamma
distribution of spheres from Mie theory and from the anomalous diffraction
approximation (ADA), then Planck-weights it to a broadband value. Also returns
the weak- and strong-absorption limits of Bohren & Clothiaux (2006), Eqs.
(2.148)-(2.149) and (3.137), written per unit mass.

k_m = (3 / (4 rho)) * integral(r^2 Q_abs n(r) dr) / integral(r^3 n(r) dr)

Requires miepython (pip install miepython) and two refractive-index files from the
refractiveindex.info database, saved in ./data/:
  https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/H2O/nk/Segelstein.yml
  https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/H2O/nk/Warren-2008.yml
Run: python kabs.py  (about 2 minutes); then python plot_kabs.py for the figure.
"""
from __future__ import annotations

import numpy as np
import miepython

H, C, KB = 6.62607015e-34, 2.99792458e8, 1.380649e-23
RHO = {"liquid": 1.0e6, "ice": 0.917e6}            # g m^-3
FILES = {"liquid": "data/Segelstein.yml", "ice": "data/Warren-2008.yml"}


def read_nk(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a refractiveindex.info tabulated-nk YAML file.

    Parameters
    ----------
    path : str
        Path to the YAML file (columns: wavelength in um, n, k).

    Returns
    -------
    wl : numpy.ndarray, shape (m,)
        Wavelength, micrometers, ascending.
    n : numpy.ndarray, shape (m,)
        Real refractive index.
    k : numpy.ndarray, shape (m,)
        Imaginary refractive index (>= 0).
    """
    rows = []
    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if len(parts) == 3:
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                pass
    a = np.array(sorted(rows))
    return a[:, 0], a[:, 1], a[:, 2]


def planck(wl_um: np.ndarray, t_k: float) -> np.ndarray:
    """Planck spectral radiance B_lambda.

    Parameters
    ----------
    wl_um : numpy.ndarray, shape (m,)
        Wavelength, micrometers (> 0).
    t_k : float
        Temperature, kelvin (> 0).

    Returns
    -------
    numpy.ndarray, shape (m,)
        Spectral radiance, W m^-2 sr^-1 m^-1.
    """
    wl = wl_um * 1e-6
    return 2 * H * C**2 / wl**5 / np.expm1(H * C / (wl * KB * t_k))


def q_abs_ada(w: np.ndarray) -> np.ndarray:
    """ADA absorption efficiency of a sphere (van de Hulst 1957).

    Parameters
    ----------
    w : numpy.ndarray
        kappa_b * d = 8 pi n_i r / lambda (dimensionless, > 0).

    Returns
    -------
    numpy.ndarray
        Q_abs, same shape as w; ~ (2/3) w for w << 1 and -> 1 for w >> 1.
    """
    w = np.maximum(w, 1e-8)
    return 1 + 2 * np.exp(-w) / w + 2 * (np.exp(-w) - 1) / w**2


def gamma_weights(r: np.ndarray, r_eff: float, v_eff: float = 0.1) -> np.ndarray:
    """Hansen & Travis (1974) gamma size distribution on a radius grid.

    Parameters
    ----------
    r : numpy.ndarray, shape (p,)
        Radius grid, micrometers.
    r_eff : float
        Effective radius, micrometers.
    v_eff : float, optional
        Effective variance (default 0.1).

    Returns
    -------
    numpy.ndarray, shape (p,)
        Unnormalized number density n(r) times dr on the given grid.
    """
    logn = (1 - 3 * v_eff) / v_eff * np.log(r) - r / (r_eff * v_eff)
    n = np.exp(logn - logn.max())
    return n * np.gradient(r)


def main() -> None:
    """Compute and print broadband k_m tables; save arrays for plotting.

    Returns
    -------
    None
    """
    t_cloud = 250.0
    wl = np.geomspace(4.0, 100.0, 400)                 # um
    r = np.geomspace(0.05, 300.0, 700)                 # um
    b = planck(wl, t_cloud)
    wb = b / np.trapezoid(b, wl)
    win = (wl >= 8) & (wl <= 13)
    reffs = np.array([2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 40, 60])
    out = {"reffs": reffs, "wl": wl}
    for phase in ("liquid", "ice"):
        wl0, n0, k0 = read_nk(FILES[phase])
        n = np.interp(wl, wl0, n0)
        ki = np.exp(np.interp(np.log(wl), np.log(wl0), np.log(k0)))
        m = n - 1j * ki
        qmie = np.empty((wl.size, r.size))
        for i in range(wl.size):
            x = 2 * np.pi * r / wl[i]
            qe, qs, _, _ = miepython.efficiencies_mx(m[i], x)
            qmie[i] = qe - qs
        qada = q_abs_ada(8 * np.pi * ki[:, None] * r[None, :] / wl[:, None])
        rho = RHO[phase]
        small = 6 * np.pi / (wl * 1e-6) * np.imag((m**2 - 1) / (m**2 + 2)) * -1 / rho
        kb_mie, kb_ada, kw_mie, kspec = [], [], [], []
        for re_ in reffs:
            g = gamma_weights(r, re_)
            denom = np.sum(r**3 * g) * 1e-6           # um^3 -> keep r in m below
            km_mie = 0.75 / rho * (qmie @ (r**2 * g)) / denom
            km_ada = 0.75 / rho * (qada @ (r**2 * g)) / denom
            kspec.append(km_mie)
            kb_mie.append(np.trapezoid(km_mie * wb, wl))
            kb_ada.append(np.trapezoid(km_ada * wb, wl))
            kw_mie.append(np.trapezoid(km_mie[win] * b[win], wl[win]) / np.trapezoid(b[win], wl[win]))
        out[phase] = dict(kb_mie=np.array(kb_mie), kb_ada=np.array(kb_ada), kw_mie=np.array(kw_mie),
                          kspec=np.array(kspec), small_bb=np.trapezoid(small * wb, wl),
                          large=0.75 / rho / (reffs * 1e-6), n=n, k=ki)
        print(f"\n{phase.upper()}  (T = {t_cloud:.0f} K, 4-100 um; v_eff = 0.1)")
        print(f"  small-particle plateau (B&C 3.137), broadband: {out[phase]['small_bb']:.3f} m2/g")
        print("  r_e  k_Mie  k_ADA  ADA/Mie  k_window(8-13)  3/(4 rho r_e)  W95=3/(1.66 k)")
        for j, re_ in enumerate(reffs):
            print(f"  {re_:4.0f} {kb_mie[j]:.4f} {kb_ada[j]:.4f}  {kb_ada[j]/kb_mie[j]:.2f}     {kw_mie[j]:.4f}"
                  f"        {out[phase]['large'][j]:.4f}       {3/(1.66*kb_mie[j]):6.1f}")
    np.save("kabs_out.npy", out, allow_pickle=True)


if __name__ == "__main__":
    main()
