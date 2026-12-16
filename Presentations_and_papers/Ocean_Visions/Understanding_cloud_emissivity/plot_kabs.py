"""Plot broadband LW mass absorption coefficient vs effective radius.

Reads kabs_out.npy written by kabs.py and saves kabs_vs_reff.png.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RED, BLUE, TXT, TXT2, GRAY = "#ec4647", "#257de0", "#191919", "#666666", "#8a8a8a"


def main(out_png: str = "kabs_vs_reff.png") -> None:
    """Draw k_m(r_e) for liquid and ice with the two Bohren & Clothiaux limits.

    Parameters
    ----------
    out_png : str, optional
        Output PNG path (default 'kabs_vs_reff.png').

    Returns
    -------
    None
    """
    o = np.load("kabs_out.npy", allow_pickle=True).item()
    re = o["reffs"].astype(float)
    liq, ice = o["liquid"], o["ice"]
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#BBBBBB",
                         "xtick.color": TXT2, "ytick.color": TXT2, "axes.labelcolor": TXT})
    fig, ax = plt.subplots(figsize=(6.5, 4.1), dpi=200)
    ax.grid(True, which="major", color="#E6E6E6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    rr = np.geomspace(1.5, 80, 100)
    ax.plot(rr, 0.75 / 1e6 / (rr * 1e-6), color=GRAY, lw=1.0, ls=(0, (2, 2)))
    ax.axhline(liq["small_bb"], color=GRAY, lw=1.0, ls=(0, (2, 2)))
    ax.text(78, liq["small_bb"] * 1.06, "small-particle limit, liquid: ≈ κ_b/ρ (B&C 2.148, 3.137)",
            fontsize=7, color=TXT2, ha="right", va="bottom")
    ax.text(33, 0.031, "large-particle limit:\n3/(4ρ r_e) (B&C 2.149, sphere)",
            fontsize=7, color=TXT2, ha="left", va="bottom")
    ax.plot(re, liq["kb_mie"], color=RED, lw=1.9, marker="o", ms=3.5)
    ax.plot(re, liq["kb_ada"], color=RED, lw=1.2, ls=(0, (4, 2)))
    ax.plot(re, ice["kb_mie"], color=BLUE, lw=1.9, marker="o", ms=3.5)
    ax.plot(re, ice["kb_ada"], color=BLUE, lw=1.2, ls=(0, (4, 2)))
    ax.text(2.1, 0.185, "liquid, Mie", color=TXT, fontsize=7.5)
    ax.text(2.1, 0.088, "ice spheres, Mie", color=TXT, fontsize=7.5)
    ax.text(2.1, 0.022, "dashed lines: ADA (van de Hulst)", color=TXT2, fontsize=7.5)
    for r0 in (6, 10, 15):
        j = list(re).index(r0)
        k0 = liq["kb_mie"][j]
        ax.annotate(f"W95 ≈ {3/(1.66*k0):.0f} g m⁻²", xy=(r0, k0), xytext=(r0 * 1.22, k0 * 1.16),
                    fontsize=7, color=TXT, arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.6))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1.5, 80); ax.set_ylim(0.01, 0.45)
    ax.set_xticks([2, 3, 5, 10, 20, 30, 50]); ax.set_xticklabels(["2", "3", "5", "10", "20", "30", "50"])
    ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.4]); ax.set_yticklabels(["0.01", "0.02", "0.05", "0.1", "0.2", "0.4"])
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Effective radius r_e (µm)")
    ax.set_ylabel("Mass absorption coefficient k (m² g⁻¹)")
    fig.suptitle("Broadband longwave mass absorption coefficient vs. effective radius",
                 x=0.01, ha="left", fontsize=9.5, color=TXT)
    fig.text(0.01, 0.005, "Gamma size distribution (v_eff = 0.1); Planck-weighted over 4–100 µm at 250 K; no gas absorption. "
             "Water: Segelstein (1981), room temperature;\nice: Warren & Brandt (2008), equal-V/A spheres. "
             "W95 = 3/(1.66 k): water path at which flux emissivity reaches 95%.",
             fontsize=6.4, color=TXT2, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(out_png, facecolor="white")


if __name__ == "__main__":
    main()
