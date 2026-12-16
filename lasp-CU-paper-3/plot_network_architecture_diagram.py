"""
plot_network_architecture_diagram.py — Schematic of the ProfileOnlyNetwork
retrieval architecture, styled for a slide / PhD-defense audience.

The diagram is hand-drawn with matplotlib patches (no torchviz) so it reads
as a clean conceptual figure rather than a computation graph.  It mirrors the
visual grammar of Segal-Rozenhaimer et al. (2022, Fig. 2) — input column →
hidden layers → output/target layer — but depicts THIS network faithfully:

  * Input  : 636 HySICS reflectance channels (~352-2297 nm), per-channel
             min-max normalized to [0, 1] (linear reflectance, NO log10)  +  4
             viewing-geometry angles (SZA, VZA, SAZ, VAZ), min-max normalized
             over fixed physical ranges  = 640 inputs.
             NOTE: raw spectrum, NO PCA (unlike the reference figure).
  * Encoder: 4 hidden layers of width 512, 512, 256, 256 (tapered); each
             block is Linear -> LayerNorm -> GELU -> Dropout.
  * Output : a 7-level droplet effective-radius profile r_e(z) (cloud top ->
             cloud base), with a per-level 1-sigma uncertainty.  Two heads
             share the encoder: a sigmoid-bounded mean head ([1.5, 50] um) and
             a log-std head, trained with a Gaussian NLL + physics-informed
             penalties (monotonicity, adiabatic shape, smoothness).

Default architecture (no --config): paper-3 model = synthetic sweep run_004
(variant M0_rev2;
hyper_parameter_sweep/sweep_results_profile_only_synthetic_M0_rev2/run_004),
hidden_dims=(512, 512, 256, 256), GELU, n_levels=7, 636 reflectance + 4 geometry
inputs.  Mean test RMSE 0.964 um.

Config-driven architecture (--config): pass a training-run directory, its
config.json / summary.json, or its best_model.pt.  The figure is then drawn
from that run (see load_network_spec()):
  * the checkpoint state dict is the authority for layer widths, input size,
    number of output levels, LayerNorm, the presence of a tau head (profile+tau
    "PT" models) and the sigmoid bounds (re_min/re_max, tau_min/tau_max);
  * the JSON config supplies what a state dict cannot hold: activation,
    dropout, and which physics-loss terms are switched on (lambda > 0).
  Example (best PT model, 2026-11-20 sweep):
      python plot_network_architecture_diagram.py \
          --config training_runs/PT_sweep_2026-11-20/results/run_047

Outputs (500 DPI PNG + vector PDF) are written to --output-dir.

Author: Andrew J. Buggee, LASP / CU Boulder
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless render
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

# ─────────────────────────────────────────────────────────────────────────────
# Style
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})

# Palette — blues echo the reference figure; the two brand accents (blue / green)
# match Andrew's result figures (RAW_BLUE retrieval, GREEN NN curves).
INPUT_FILL,  INPUT_EDGE  = "#BBD0EC", "#3A6DB0"   # input neurons
HIDDEN_FILL, HIDDEN_EDGE = "#8FB3DE", "#1F4E89"   # hidden neurons
GEOM_FILL,   GEOM_EDGE   = "#FCE3B4", "#C8922A"   # geometry neurons
MEAN_FILL,   MEAN_EDGE   = "#1F5FC2", "#143F84"   # mean (r_e) head
SIGMA_FILL,  SIGMA_EDGE  = "#10B981", "#0B7A57"   # uncertainty (sigma) head
BOX_FILL,    BOX_EDGE    = "#EEF3FA", "#3A6DB0"   # pipeline boxes
FLOW    = "#3A3A3A"   # bold layer-to-layer flow arrows
SYNAPSE = "#B7C2D0"   # faint all-to-all connection lines
INK     = "#1A1A1A"   # primary text
SUBTLE  = "#5A5A5A"   # secondary text

R = 0.26  # neuron radius (data units)


# ─────────────────────────────────────────────────────────────────────────────
# Network specification (what the figure depicts)
# ─────────────────────────────────────────────────────────────────────────────
ACTIVATION_LABELS = {"gelu": "GELU", "silu": "SiLU", "relu": "ReLU"}
DEFAULT_GEOMETRY_LABELS = ("SZA", "VZA", "SAZ", "VAZ")
# Order and display names of the PhysicsLoss terms (models.py, PhysicsLoss).
PHYSICS_TERMS = (("lambda_monotonicity", "monotonicity"),
                 ("lambda_adiabatic", "adiabatic shape"),
                 ("lambda_smoothness", "smoothness"))


@dataclass
class NetworkSpec:
    """Everything about the network that the diagram draws or labels.

    The defaults reproduce the original hard-coded figure (M0_rev2 run_004,
    profile-only network).
    """
    n_spectral: int = 636                       # HySICS reflectance channels
    geometry_labels: tuple[str, ...] = DEFAULT_GEOMETRY_LABELS
    n_extra_inputs: int = 0              # inputs present but not drawn
    hidden_dims: tuple[int, ...] = (512, 512, 256, 256)
    activation: str = "gelu"
    layer_norm: bool = True
    dropout: bool = True
    n_levels: int = 7
    has_tau: bool = False                       # profile+tau (PT) network
    re_bounds_um: tuple[float, float] = (1.5, 50.0)
    tau_bounds: tuple[float, float] | None = None
    physics_terms: tuple[str, ...] = tuple(t for _, t in PHYSICS_TERMS)
    source: str = "built-in default (M0_rev2 run_004, profile-only)"
    run_label: str | None = None                # used in the default file stem
    notes: list[str] = field(default_factory=list)

    @property
    def n_inputs_drawn(self) -> int:
        return self.n_spectral + len(self.geometry_labels)

    @property
    def act_label(self) -> str:
        return ACTIVATION_LABELS.get(self.activation, self.activation)

    # ── Text snippets used by both figure variants ───────────────────────────
    def input_header(self) -> str:
        return f"Input layer\n({self.n_inputs_drawn})"

    def hidden_header(self) -> str:
        return f"Hidden layers  ({self.act_label})"

    def output_header(self) -> str:
        if self.has_tau:
            return f"Output layer\n({self.n_levels} levels + " r"$\tau_c$)"
        return f"Output layer\n({self.n_levels} levels)"

    def layer_recipe(self) -> str:
        parts = ["Linear"]
        if self.layer_norm:
            parts.append("LayerNorm")
        parts.append(self.act_label)
        if self.dropout:
            parts.append("Dropout")
        return "each layer:  " + r" $\rightarrow$ ".join(parts)

    def loss_text(self) -> str:
        # Supervised term: Gaussian NLL on the profile (SupervisedLoss /
        # ProfileOnlyLoss); PT models add tau_weight * NLL(tau)
        # (models.py, SupervisedLoss.forward).
        if self.has_tau:
            txt = (r"Physics-informed loss:  NLL$(r_e)$ + $w_\tau\,$NLL$(\tau_c)$")
        else:
            txt = "Physics-informed loss:  Gaussian NLL"
        if self.physics_terms:
            txt += r"  +  $\lambda$(" + " · ".join(self.physics_terms) + ")"
        return txt

    def title(self) -> str:
        target = (r"$r_e$ profile + $\tau_c$" if self.has_tau
                  else r"vertical $r_e$ profile")
        return ("Droplet-profile retrieval network  "
                r"(spectral reflectance $\rightarrow$ " + target + ")")


def _load_state_dict(ckpt_path: Path) -> dict:
    """Load a checkpoint's state dict on CPU (torch imported lazily)."""
    import torch  # only needed when a checkpoint is used

    obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        obj = obj["model_state_dict"]
    return obj


def _resolve_run_files(path: Path, repo_root: Path):
    """Return (config_path | None, checkpoint_path | None, run_dir | None)."""
    path = path.expanduser()
    if not path.is_absolute() and not path.exists():
        path = repo_root / path
    if not path.exists():
        raise FileNotFoundError(path)

    def first_config(d: Path):
        for name in ("config.json", "summary.json"):
            if (d / name).is_file():
                return d / name
        return None

    if path.is_dir():
        ckpt = path / "best_model.pt"
        return first_config(path), (ckpt if ckpt.is_file() else None), path
    if path.suffix in (".pt", ".pth"):
        return first_config(path.parent), path, path.parent
    if path.suffix == ".json":
        ckpt = path.parent / "best_model.pt"
        if ckpt.is_file():
            return path, ckpt, path.parent
        # A sweep's configs/run_XXX.json lives apart from its results; follow
        # its output_dir + run_id to the trained checkpoint if it exists.
        cfg = json.loads(path.read_text())
        if "output_dir" in cfg and "run_id" in cfg:
            run_dir = repo_root / cfg["output_dir"] / f"run_{int(cfg['run_id']):03d}"
            if (run_dir / "best_model.pt").is_file():
                return path, run_dir / "best_model.pt", run_dir
        return path, None, path.parent
    raise ValueError(f"Don't know how to read a network spec from {path}")


def load_network_spec(path: str | Path) -> NetworkSpec:
    """Build a NetworkSpec from a training run (dir, JSON config or checkpoint).

    Priority: the checkpoint's tensors win for anything they encode; the JSON
    config fills in the rest.  Disagreements are reported as warnings.
    """
    repo_root = Path(__file__).resolve().parent
    cfg_path, ckpt_path, run_dir = _resolve_run_files(Path(path), repo_root)
    if cfg_path is None and ckpt_path is None:
        raise FileNotFoundError(f"No config.json/summary.json/best_model.pt at {path}")

    cfg = json.loads(cfg_path.read_text()) if cfg_path else {}
    hp = cfg.get("hyperparams", cfg)            # sweep configs nest under "hyperparams"
    spec = NetworkSpec()
    spec.notes = []

    # ── From the JSON config ─────────────────────────────────────────────────
    if cfg:
        spec.activation = str(hp.get("activation", spec.activation)).lower()
        spec.dropout = float(hp.get("dropout", 0.1)) > 0
        if "hidden_dims" in hp:
            spec.hidden_dims = tuple(int(h) for h in hp["hidden_dims"])
        if "level_weights" in hp:
            spec.n_levels = len(hp["level_weights"])
        spec.n_spectral = int(hp.get("n_wavelengths", spec.n_spectral))
        n_geom = int(hp.get("n_geometry_inputs", len(DEFAULT_GEOMETRY_LABELS)))
        if n_geom > len(DEFAULT_GEOMETRY_LABELS):
            raise ValueError(f"{n_geom} geometry inputs: no labels defined")
        spec.geometry_labels = DEFAULT_GEOMETRY_LABELS[:n_geom]
        spec.has_tau = (cfg.get("variant") == "PT") or ("tau_weight" in hp)
        if cfg.get("tau_bounds"):
            spec.tau_bounds = tuple(float(b) for b in cfg["tau_bounds"])
        # Physics terms: only those actually switched on in training.
        if float(hp.get("lambda_physics", 1.0)) <= 0:
            spec.physics_terms = ()
        else:
            spec.physics_terms = tuple(
                name for key, name in PHYSICS_TERMS if float(hp.get(key, 0.0)) > 0)
    else:
        spec.notes.append("no JSON config found: activation, dropout and "
                          "physics terms are the built-in defaults")

    # ── From the checkpoint (authoritative for shapes) ───────────────────────
    if ckpt_path is not None:
        sd = _load_state_dict(ckpt_path)
        enc = sorted(((int(m.group(1)), v) for k, v in sd.items()
                      if (m := re.fullmatch(r"encoder\.(\d+)\.weight", k))),
                     key=lambda kv: kv[0])
        linear = [v for _, v in enc if v.ndim == 2]    # Linear: (out, in)
        if not linear:
            raise ValueError(f"No encoder.N.weight Linear layers in {ckpt_path}")
        ck_hidden = tuple(int(w.shape[0]) for w in linear)
        if cfg and "hidden_dims" in hp and ck_hidden != spec.hidden_dims:
            warnings.warn(f"config hidden_dims {spec.hidden_dims} != checkpoint "
                          f"{ck_hidden}; using the checkpoint")
        spec.hidden_dims = ck_hidden
        spec.layer_norm = any(v.ndim == 1 for _, v in enc)  # LayerNorm γ: (dim,)
        n_in = int(linear[0].shape[1])
        n_extra = n_in - spec.n_spectral - len(spec.geometry_labels)
        if n_extra < 0:
            raise ValueError(f"checkpoint has {n_in} inputs, fewer than "
                             f"{spec.n_inputs_drawn} spectral+geometry")
        spec.n_extra_inputs = n_extra
        if n_extra:
            extras = cfg.get("extras", {})
            zeroed = [k for k, v in extras.items() if v]
            spec.notes.append(
                f"checkpoint has {n_extra} extra input(s) beyond spectrum + "
                f"geometry, NOT drawn (config 'extras' zeroed: {zeroed or 'unknown'})")
        if "profile_head.0.weight" in sd:
            spec.n_levels = int(sd["profile_head.0.weight"].shape[0])
        spec.has_tau = "tau_head.0.weight" in sd
        if "re_min" in sd and "re_max" in sd:
            spec.re_bounds_um = (float(sd["re_min"]), float(sd["re_max"]))
        if spec.has_tau and "tau_min" in sd and "tau_max" in sd:
            spec.tau_bounds = (float(sd["tau_min"]), float(sd["tau_max"]))
    else:
        spec.notes.append("no checkpoint found: layer shapes taken from the config")

    if not spec.has_tau:
        spec.tau_bounds = None

    # ── Provenance ───────────────────────────────────────────────────────────
    spec.source = ", ".join(str(p) for p in (cfg_path, ckpt_path) if p)
    if run_dir is not None:
        spec.run_label = (f"{run_dir.parent.parent.name}_{run_dir.name}"
                          if run_dir.parent.name == "results" else run_dir.name)
    return spec


def output_layout(y_top, y_bot, groups, step_max, r_max):
    """Vertical positions for the output neurons, top to bottom.

    groups : list of (n_neurons, extra_gap_before_group).
    The neuron pitch is step_max unless the column would overflow
    [y_bot, y_top], in which case it shrinks to fit; the radius shrinks with
    it (r <= 0.53 * pitch, so neighbours touch at most slightly, as in the
    original figure).  Returns (list of y-lists, radius).
    """
    n_tot = sum(n for n, _ in groups)
    gaps = sum(g for _, g in groups)
    step = min(step_max, (y_top - y_bot - gaps) / max(n_tot - 1, 1))
    r = min(r_max, 0.53 * step)
    out, y = [], y_top
    for i, (n, gap) in enumerate(groups):
        if i:
            y -= step + gap
        ys = [y - step * k for k in range(n)]
        out.append(ys)
        y = ys[-1]
    return out, r


# ─────────────────────────────────────────────────────────────────────────────
# Drawing primitives
# ─────────────────────────────────────────────────────────────────────────────
def neuron(ax, x, y, fill, edge, r=R, z=3):
    ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=edge,
                         linewidth=1.4, zorder=z))


def neuron_column(ax, x, ys, fill, edge, r=R):
    for y in ys:
        neuron(ax, x, y, fill, edge, r=r)
    return [(x, y) for y in ys]


def vdots(ax, x, y, color=INK):
    for dy in (-0.18, 0.0, 0.18):
        ax.add_patch(Circle((x, y + dy), 0.035, facecolor=color,
                             edgecolor="none", zorder=4))


def synapses(ax, left_pts, right_pts, color=SYNAPSE, alpha=0.45, lw=0.6):
    """Faint all-to-all lines suggesting dense connectivity."""
    for (x0, y0) in left_pts:
        for (x1, y1) in right_pts:
            ax.plot([x0 + R, x1 - R], [y0, y1], color=color,
                    alpha=alpha, lw=lw, zorder=1, solid_capstyle="round")


def flow_arrow(ax, x0, x1, y, color=FLOW, lw=2.4):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y),
                                 arrowstyle="-|>", mutation_scale=18,
                                 lw=lw, color=color, zorder=5,
                                 shrinkA=0, shrinkB=0))


def pill(ax, cx, cy, w, h, text, fill=BOX_FILL, edge=BOX_EDGE,
         fontsize=11, weight="normal", text_color=INK):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.18",
                                facecolor=fill, edgecolor=edge,
                                linewidth=1.6, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize,
            color=text_color, weight=weight, zorder=6)


def layer_header(ax, x, text, y=8.45):
    ax.text(x, y, text, ha="center", va="center", fontsize=12.5,
            weight="bold", color=INK, zorder=6)
    ax.plot([x - 0.95, x + 0.95], [y - 0.32, y - 0.32], color=INK,
            lw=1.3, zorder=6)


# ─────────────────────────────────────────────────────────────────────────────
# Profile glyph: stylized retrieved r_e(z) +/- sigma, cloud top -> base
# ─────────────────────────────────────────────────────────────────────────────
def profile_glyph(ax, x0, x1, y0, y1):
    pill(ax, (x0 + x1) / 2, y1 + 0.55, (x1 - x0) + 0.5, 0.62,
         "Retrieved profile", fill="white", edge=BOX_EDGE,
         fontsize=11.5, weight="bold")

    n = 7
    yy = np.linspace(y1 - 0.25, y0 + 0.25, n)          # top -> base (top high)
    frac = np.linspace(0.0, 1.0, n)
    re = 0.12 + 0.80 * frac ** 0.85                    # r_e grows toward base
    sig = 0.10 + 0.05 * np.sin(np.pi * frac)           # per-level uncertainty
    xx = x0 + 0.25 + re * (x1 - x0 - 0.5)
    half = sig * (x1 - x0 - 0.5)

    ax.fill_betweenx(yy, xx - half, xx + half, color=SIGMA_FILL,
                     alpha=0.28, zorder=2)
    ax.plot(xx, yy, "-", color=MEAN_FILL, lw=2.2, zorder=4)
    ax.errorbar(xx, yy, xerr=half, fmt="s", ms=4.5, color=MEAN_FILL,
                ecolor=SIGMA_EDGE, elinewidth=1.3, capsize=2.5, zorder=5)

    ax.annotate("cloud top", (xx[0], yy[0]), (x0 - 0.05, y1 + 0.05),
                fontsize=8.5, color=SUBTLE, ha="right", va="center")
    ax.annotate("cloud base", (xx[-1], yy[-1]), (x0 - 0.05, y0 - 0.05),
                fontsize=8.5, color=SUBTLE, ha="right", va="center")
    ax.text((x0 + x1) / 2, y0 - 0.55, r"$r_e$ (μm)  $\rightarrow$",
            ha="center", va="center", fontsize=9, color=SUBTLE)


# ─────────────────────────────────────────────────────────────────────────────
# Shared pieces that depend on the NetworkSpec
# ─────────────────────────────────────────────────────────────────────────────
def hidden_x_positions(x_first, x_last, n_layers):
    """Evenly spaced hidden-layer columns spanning [x_first, x_last].

    With 4 layers this reproduces the original hand-placed columns exactly
    (both variants used even spacing).
    """
    if n_layers == 1:
        return [(x_first + x_last) / 2]
    return list(np.linspace(x_first, x_last, n_layers))


def draw_output_column(ax, spec, x_out, y_top, y_bot, step_max, r_max,
                       main_gap, sub_gap, label_dx, label_fs):
    """Draw the output neurons: r_e(z) [+ tau] means, then sigma(z) [+ sigma_tau].

    The groups are ordered means-then-uncertainties so the green sigma block
    stays together, as in the original figure.  Returns a dict of y-lists,
    the neuron radius, and the neuron points for the synapse drawing.
    """
    groups = [(spec.n_levels, 0.0)]
    if spec.has_tau:
        groups.append((1, sub_gap))
    groups.append((spec.n_levels, main_gap))
    if spec.has_tau:
        groups.append((1, sub_gap))
    ys, r = output_layout(y_top, y_bot, groups, step_max, r_max)
    if spec.has_tau:
        mean_ys, tau_ys, sig_ys, sigtau_ys = ys
    else:
        (mean_ys, sig_ys), tau_ys, sigtau_ys = ys, [], []

    mean_pts = neuron_column(ax, x_out, mean_ys + tau_ys, MEAN_FILL, MEAN_EDGE, r=r)
    sig_pts = neuron_column(ax, x_out, sig_ys + sigtau_ys, SIGMA_FILL, SIGMA_EDGE, r=r)

    ax.text(x_out + label_dx, (mean_ys[0] + mean_ys[-1]) / 2, r"$r_e(z)$",
            ha="left", va="center", fontsize=label_fs, weight="bold",
            color=MEAN_EDGE)
    ax.text(x_out + label_dx, (sig_ys[0] + sig_ys[-1]) / 2, r"$\sigma(z)$",
            ha="left", va="center", fontsize=label_fs, weight="bold",
            color=SIGMA_EDGE)
    if spec.has_tau:
        ax.text(x_out + label_dx, tau_ys[0], r"$\tau_c$", ha="left",
                va="center", fontsize=label_fs, weight="bold", color=MEAN_EDGE)
        ax.text(x_out + label_dx, sigtau_ys[0], r"$\sigma_\tau$", ha="left",
                va="center", fontsize=label_fs, weight="bold", color=SIGMA_EDGE)
    return dict(mean=mean_ys, tau=tau_ys, sig=sig_ys, sigtau=sigtau_ys,
                r=r, mean_pts=mean_pts, sig_pts=sig_pts)


# ─────────────────────────────────────────────────────────────────────────────
# Main figure
# ─────────────────────────────────────────────────────────────────────────────
def build_figure(spec: NetworkSpec | None = None):
    spec = spec or NetworkSpec()
    fig, ax = plt.subplots(figsize=(17.0, 9.0))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 9)
    ax.set_aspect("equal")
    ax.axis("off")

    cy = 4.55  # vertical center for the network spine

    # ── Column x-positions ────────────────────────────────────────────────────
    x_src   = 1.55
    x_prep  = 3.85
    x_in    = 6.0
    x_h     = hidden_x_positions(7.85, 12.05, len(spec.hidden_dims))
    x_out   = 13.95
    x_glyph0, x_glyph1 = 15.05, 16.55

    # ── Input source boxes (spectrum + geometry) ──────────────────────────────
    pill(ax, x_src, cy + 1.65, 2.5, 1.5,
         "HySICS spectrum\n" r"$R(\lambda)$, " f"{spec.n_spectral} channels"
         "\n(≈352–2297 nm)",
         fontsize=10.5)
    pill(ax, x_src, cy - 1.75, 2.5, 1.35,
         "Viewing geometry\n" + " · ".join(spec.geometry_labels),
         fill="#FBF1DC", edge=GEOM_EDGE, fontsize=10.5)

    # ── Preprocessing (per-channel min-max normalize) — NOTE: no PCA ──────────
    pill(ax, x_prep, cy + 1.65, 1.9, 1.2,
         r"$R(\lambda)$" "\nmin-max\nnormalize", fontsize=10.5)
    ax.text(x_prep, cy + 0.55, "no PCA —\nfull spectrum", ha="center",
            va="center", fontsize=8.8, style="italic", color="#B23B3B")
    flow_arrow(ax, x_src + 1.25, x_prep - 0.95, cy + 1.65, lw=2.0)

    # ── Input layer neurons ───────────────────────────────────────────────────
    layer_header(ax, x_in, spec.input_header())
    spec_ys = [cy + 2.45, cy + 2.0, cy + 1.55]          # R(λ1..) sample + dots
    geom_ys = [cy - 0.55 - 0.55 * i for i in range(len(spec.geometry_labels))]
    in_spec = neuron_column(ax, x_in, spec_ys, INPUT_FILL, INPUT_EDGE)
    vdots(ax, x_in, cy + 0.95)
    in_spec_low = neuron_column(ax, x_in, [cy + 0.45], INPUT_FILL, INPUT_EDGE)
    in_geom = neuron_column(ax, x_in, geom_ys, GEOM_FILL, GEOM_EDGE)
    in_pts = in_spec + in_spec_low + in_geom

    ax.text(x_in - 0.5, cy + 2.45, r"$R(\lambda_1)$", ha="right",
            va="center", fontsize=8.6, color=SUBTLE)
    ax.text(x_in - 0.5, cy + 0.45, r"$R(\lambda_{" f"{spec.n_spectral}" r"})$",
            ha="right", va="center", fontsize=8.6, color=SUBTLE)
    for yy, lbl in zip(geom_ys, spec.geometry_labels):
        ax.text(x_in - 0.45, yy, lbl, ha="right", va="center",
                fontsize=8.3, color=SUBTLE)

    # arrows from the two preprocessing/source boxes into the input column
    flow_arrow(ax, x_prep + 0.95, x_in - R - 0.45, cy + 1.65, lw=2.0)
    flow_arrow(ax, x_src + 1.25, x_in - R - 0.45, cy - 1.75, lw=2.0)

    # ── Hidden layers (widths and activation from the spec) ──────────────────
    hid_ys = [cy + 1.85, cy + 1.1, cy + 0.35, cy - 0.95]
    hidden_cols = []
    for xh, width in zip(x_h, spec.hidden_dims):
        col = neuron_column(ax, xh, hid_ys, HIDDEN_FILL, HIDDEN_EDGE)
        vdots(ax, xh, cy - 0.35)
        hidden_cols.append(col)
        ax.text(xh, cy - 1.75, str(width), ha="center", va="center",
                fontsize=9.5, weight="bold", color=SUBTLE)
    layer_header(ax, (x_h[0] + x_h[-1]) / 2, spec.hidden_header())

    # connections: input -> H1 -> ... -> H_last
    synapses(ax, in_pts, hidden_cols[0])
    for a, b in zip(hidden_cols[:-1], hidden_cols[1:]):
        synapses(ax, a, b)

    # per-layer block recipe annotation
    ax.text((x_h[0] + x_h[-1]) / 2, cy - 2.45, spec.layer_recipe(),
            ha="center", va="center", fontsize=9.5, color=SUBTLE,
            style="italic")

    # ── Output heads: mean r_e(z) [+ tau] (upper) + sigma (lower) ────────────
    # Original layout: 7 means from cy+2.45 and 7 sigmas from cy-0.55, pitch
    # 0.33 -> extra gap between the blocks of 0.69.
    layer_header(ax, x_out, spec.output_header())
    out = draw_output_column(ax, spec, x_out, y_top=cy + 2.45,
                             y_bot=cy - 0.55 - 0.33 * 6, step_max=0.33,
                             r_max=0.17, main_gap=0.69, sub_gap=0.10,
                             label_dx=0.42, label_fs=11)
    synapses(ax, hidden_cols[-1], out["mean_pts"], color="#9DB8D8", alpha=0.45, lw=0.5)
    synapses(ax, hidden_cols[-1], out["sig_pts"],  color="#8FD3BC", alpha=0.45, lw=0.5)

    # ── Profile glyph on the far right ─────────────────────────────────────────
    profile_glyph(ax, x_glyph0, x_glyph1, cy - 2.1, cy + 2.1)
    flow_arrow(ax, x_out + 0.30, x_glyph0 - 0.15, cy, lw=2.0)

    # ── Callout annotations (the distinctive features) ────────────────────────
    lo, hi = spec.re_bounds_um
    bounds = "sigmoid-bounded\n" rf"$r_e \in [{lo:g},\ {hi:g}]$ μm"
    if spec.tau_bounds is not None:
        bounds += "\n" rf"$\tau_c \in [{spec.tau_bounds[0]:g},\ {spec.tau_bounds[1]:g}]$"
    ax.annotate(
        bounds,
        xy=(x_out - R, out["mean"][2]), xytext=(x_out - 1.85, 7.85),
        fontsize=9.2, color=MEAN_EDGE, ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=MEAN_EDGE, lw=1.3,
                        connectionstyle="arc3,rad=-0.2"))
    ax.annotate(
        "aleatoric uncertainty\n(Gaussian NLL)",
        xy=(x_out - R, out["sig"][4]), xytext=(x_out - 1.95, 1.55),
        fontsize=9.2, color=SIGMA_EDGE, ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=SIGMA_EDGE, lw=1.3,
                        connectionstyle="arc3,rad=0.2"))

    # physics-informed training footer
    pill(ax, 9.0, 0.72, 12.6, 0.78, spec.loss_text(),
         fill="#F3F0FA", edge="#7B5EA7", fontsize=10.5, weight="bold",
         text_color="#3F2E63")

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.text(8.5, 8.95, spec.title(),
            ha="center", va="center", fontsize=15.5, weight="bold",
            color=INK)

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Defense variant — stripped & enlarged for projector legibility
# ─────────────────────────────────────────────────────────────────────────────
def build_figure_defense(spec: NetworkSpec | None = None):
    """
    Slide-optimized version of build_figure() for the PhD defense.

    Differences from the paper figure:
      * No input source / preprocessing boxes (HySICS, min-max normalize, geometry)
        and no "no PCA" note — the freed space lets the network draw larger.
      * No retrieved-profile glyph, and no 'cloud top' / 'cloud base' /
        'r_e (μm)' captions.
      * No 'sigmoid-bounded r_e ∈ [1.5, 50] μm' callout.
      * Bigger neurons and fonts, ~2:1 aspect to match the slide region.

    Everything kept (input neurons + their labels, the encoder, the output
    heads, the aleatoric-uncertainty callout, and the physics-loss footer)
    is drawn from `spec` (default: the original 512-512-256-256 network).
    """
    spec = spec or NetworkSpec()
    fig, ax = plt.subplots(figsize=(14.0, 7.4))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.4)
    ax.set_aspect("equal")
    ax.axis("off")

    cy = 3.95
    r_main = 0.30   # input / hidden neuron radius
    r_out = 0.19    # output neuron radius (upper limit; shrinks if crowded)

    # ── Column x-positions (spread to fill the freed width) ───────────────────
    x_in  = 1.7
    x_h   = hidden_x_positions(3.9, 9.6, len(spec.hidden_dims))
    x_out = 11.7

    def header(x, text, half=1.15, y=6.95, fs=15):
        ax.text(x, y, text, ha="center", va="center", fontsize=fs,
                weight="bold", color=INK, zorder=6)
        ax.plot([x - half, x + half], [y - 0.40, y - 0.40], color=INK,
                lw=1.5, zorder=6)

    # ── Input layer ───────────────────────────────────────────────────────────
    header(x_in, spec.input_header())
    spec_ys = [cy + 2.05, cy + 1.50, cy + 0.95]
    spec_low = [cy - 0.05]
    geom_ys = [cy - 0.80 - 0.62 * i for i in range(len(spec.geometry_labels))]
    in_spec = neuron_column(ax, x_in, spec_ys, INPUT_FILL, INPUT_EDGE, r=r_main)
    vdots(ax, x_in, cy + 0.45)
    in_low = neuron_column(ax, x_in, spec_low, INPUT_FILL, INPUT_EDGE, r=r_main)
    in_geom = neuron_column(ax, x_in, geom_ys, GEOM_FILL, GEOM_EDGE, r=r_main)
    in_pts = in_spec + in_low + in_geom

    ax.text(x_in - 0.55, spec_ys[0], r"$R(\lambda_1)$", ha="right",
            va="center", fontsize=12, color=SUBTLE)
    ax.text(x_in - 0.55, spec_low[0], r"$R(\lambda_{" f"{spec.n_spectral}" r"})$",
            ha="right", va="center", fontsize=12, color=SUBTLE)
    for yy, lbl in zip(geom_ys, spec.geometry_labels):
        ax.text(x_in - 0.50, yy, lbl, ha="right", va="center",
                fontsize=11.5, color=SUBTLE)

    # ── Hidden layers (widths and activation from the spec) ──────────────────
    hid_ys = [cy + 1.95, cy + 1.28, cy + 0.61, cy - 1.15]
    hidden_cols = []
    for xh, width in zip(x_h, spec.hidden_dims):
        col = neuron_column(ax, xh, hid_ys, HIDDEN_FILL, HIDDEN_EDGE, r=r_main)
        vdots(ax, xh, cy - 0.30)
        hidden_cols.append(col)
        ax.text(xh, cy - 1.95, str(width), ha="center", va="center",
                fontsize=13, weight="bold", color=SUBTLE)
    header((x_h[0] + x_h[-1]) / 2, spec.hidden_header(), half=2.7)

    synapses(ax, in_pts, hidden_cols[0])
    for a, b in zip(hidden_cols[:-1], hidden_cols[1:]):
        synapses(ax, a, b)

    ax.text((x_h[0] + x_h[-1]) / 2, cy - 2.70, spec.layer_recipe(),
            ha="center", va="center", fontsize=12, color=SUBTLE,
            style="italic")

    # ── Output heads: mean r_e(z) [+ tau] (upper) + sigma (lower) ────────────
    # Original layout: 7 means from cy+2.05 and 7 sigmas from cy-0.50, pitch
    # 0.36 -> extra gap between the blocks of 0.03.  A tau head adds one
    # neuron to each block, so the pitch shrinks to keep the column in place.
    header(x_out, spec.output_header(), half=1.25)
    out = draw_output_column(ax, spec, x_out, y_top=cy + 2.05,
                             y_bot=cy - 0.50 - 0.36 * 6, step_max=0.36,
                             r_max=r_out,
                             main_gap=0.12 if spec.has_tau else 0.03,
                             sub_gap=0.12, label_dx=0.55, label_fs=15)
    synapses(ax, hidden_cols[-1], out["mean_pts"], color="#9DB8D8", alpha=0.45, lw=0.5)
    synapses(ax, hidden_cols[-1], out["sig_pts"], color="#8FD3BC", alpha=0.45, lw=0.5)

    if spec.has_tau:
        # The sigma_tau label occupies the original callout spot (bottom
        # right), so put the callout in the free band between the tau_c and
        # sigma(z) labels and point it down at the sigma block.
        sig_mid = (out["sig"][0] + out["sig"][-1]) / 2
        txt_xy = (x_out + 1.75, (out["tau"][0] + sig_mid) / 2)
        target, rad = (x_out + out["r"], out["sig"][1]), 0.25
    else:
        txt_xy = (x_out + 1.65, cy - 2.45)
        target, rad = (x_out + out["r"], out["sig"][2]), -0.25
    ax.annotate(
        "aleatoric uncertainty\n(Gaussian NLL)",
        xy=target, xytext=txt_xy,
        fontsize=11.5, color=SIGMA_EDGE, ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=SIGMA_EDGE, lw=1.4,
                        connectionstyle=f"arc3,rad={rad}"))

    # ── Physics-informed training footer ──────────────────────────────────────
    pill(ax, 7.0, 0.48, 12.4, 0.80, spec.loss_text(),
         fill="#F3F0FA", edge="#7B5EA7", fontsize=13, weight="bold",
         text_color="#3F2E63")

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.text(7.0, 7.35, spec.title(),
            ha="center", va="center", fontsize=16.5, weight="bold", color=INK)

    return fig


def parse_args():
    repo_root = Path(__file__).resolve().parent
    default_out = (repo_root.parent
                   / "Presentations_and_papers" / "PhD_defense")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--variant", choices=["paper", "defense"], default="defense",
                   help="'paper' = full annotated figure; 'defense' = stripped "
                        "& enlarged for slides (default).")
    p.add_argument("--config", type=str, default=None,
                   help="Training run to draw: a run directory, its "
                        "config.json/summary.json, or best_model.pt (relative "
                        "paths may be relative to this repo). Default: the "
                        "built-in M0_rev2 run_004 architecture.")
    p.add_argument("--output-dir", type=str, default=str(default_out),
                   help="Directory for the PNG + PDF (default: PhD_defense/)")
    p.add_argument("--stem", type=str, default=None,
                   help="Output filename stem. Default depends on --variant "
                        "(and gets the run label appended with --config).")
    p.add_argument("--dpi", type=int, default=500, help="PNG resolution")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = load_network_spec(args.config) if args.config else NetworkSpec()

    if args.variant == "paper":
        fig = build_figure(spec)
        stem = "network_architecture_diagram"
    else:
        fig = build_figure_defense(spec)
        stem = "network_architecture_diagram_defense"
    if args.stem:
        stem = args.stem
    elif spec.run_label:
        stem = f"{stem}_{spec.run_label}"

    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Record what was drawn, so the figure can be traced back to its run.
    print(f"Network drawn from: {spec.source}")
    print(f"  inputs   : {spec.n_spectral} spectral + "
          f"{len(spec.geometry_labels)} geometry"
          + (f" (+{spec.n_extra_inputs} not drawn)" if spec.n_extra_inputs else ""))
    print(f"  hidden   : {list(spec.hidden_dims)}  {spec.act_label}, "
          f"LayerNorm={spec.layer_norm}, Dropout={spec.dropout}")
    print(f"  outputs  : {spec.n_levels} levels r_e + sigma"
          + (" + tau + sigma_tau" if spec.has_tau else "")
          + f"; r_e bounds {spec.re_bounds_um} um"
          + (f", tau bounds {spec.tau_bounds}" if spec.tau_bounds else ""))
    print(f"  physics  : {list(spec.physics_terms)}")
    for note in spec.notes:
        print(f"  NOTE     : {note}")
    print(f"Wrote ({args.variant}):\n  {png}\n  {pdf}")


if __name__ == "__main__":
    main()
