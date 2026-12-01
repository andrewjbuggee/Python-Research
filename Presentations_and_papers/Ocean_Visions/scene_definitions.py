"""Clear-sky and ice-only scene definitions, shared by every make_era5_*.py product.

WHY THIS MODULE
===============
The clear-sky and ice-only tests used to be written out inline in each product
(make_era5_hour_count_csvs.count_cell_hours, make_era5_hourly_values_csvs,
make_era5_utqiagvik_filtered_netcdf). They now live here, with thresholds that
can be changed for a run: from submit.sh (--clear-* / --ice-* options), from the
OV_* environment variables below, or from the command line of any product
(ov_config.add_run_args). Every product then uses the SAME test.

THE DEFAULTS ARE THE PREVIOUS DEFINITIONS
=========================================
With nothing set, the masks are exactly the ones the products wrote before this
module existed (Figure 7 of the paper draft):

  clear sky  valid, tcc < 0.05, LWP <= 0.01 and IWP <= 0.01 g m-2 (both paths at
             or below the phase floors), tp < 0.05 mm hr-1
  ice only   valid, tcc >= 0.95, cloud water above the floors, IWP/CWP >= 0.90,
             tp < 0.05 mm hr-1

("valid" = tcc, tclw and tciw all finite.)

WHAT CAN BE CHANGED
===================
  clear sky
    OV_CLEAR_TCC_MAX   tcc <  X     (strict, as Figure 7)       "none" = no tcc test
    OV_CLEAR_TCC_LE    tcc <= X     (inclusive, the ARM-like "at most 20% cloudy";
                                     replaces OV_CLEAR_TCC_MAX)
    OV_CLEAR_LWP_MAX   LWP <= X g m-2                           "none" = no LWP test
    OV_CLEAR_IWP_MAX   IWP <= X g m-2                           "none" = no IWP test
    The precipitation test (tp < the run's precip_rate_max, 0.05 mm hr-1) stays.

  ice only
    OV_ICE_TCC_MIN       tcc >= X
    OV_ICE_FRACTION_MIN  IWP/CWP >= X     (ice only; see "the liquid boundary" below)
    OV_ICE_TP_MAX        tp < X mm hr-1
    OV_ICE_ADJACENT_HOUR "on": the same cell must ALSO pass the full ice-only test
                         one hour before or one hour after (same season), the
                         ERA5 analogue of Genie's "> 1 h" spells. Default "off".

THE LIQUID BOUNDARY DOES NOT MOVE
=================================
OV_ICE_FRACTION_MIN changes only the ice-only test. Liquid containing stays
IWP/CWP < 0.90 (the run's ice_fraction_min), so with OV_ICE_FRACTION_MIN = 0.99 a
cell-hour with 0.90 <= IWP/CWP < 0.99 is NEITHER ice only NOR liquid containing.
This is the definition used by the "IWP/CWP >= 0.99" bars of
make_era5_iceOnly_sensitivity.py. Liquid containing, liquid only and the
supercooled filter are not touched by anything in this module.

PRECIPITATION-ALLOWED RUNS
==========================
make_era5_precip_filter_sensitivity.py removes the precipitation test by setting
precip_rate_max to infinity. The ice-only tp test is removed in that pass too,
whatever OV_ICE_TP_MAX says, so "precipitation allowed" means the same thing for
every state.

THE ADJACENT-HOUR RULE, IN A STREAMING PASS
===========================================
The products stream the archive in blocks of hours. A block's first and last
hours have a neighbour in the previous or next block, so AdjacentHour keeps the
previous block's last ice-only mask and reads the ONE hour after the block (only
the variables the test needs) to test the last hour. The result is exactly the
whole-record rule, independent of the block size. Only hours inside the run's
season windows count as neighbours, and they must be exactly one hour apart.
make_era5_iceOnly_sensitivity.py implements the same rule independently (a
one-hour carry); --csvs ice_only on a run with these settings checks the two
against each other (its "active" bar must equal the hourly CSVs).

The thresholds' physical motivation and the ARM comparison are in
make_era5_clear_sky_sensitivity.py and make_era5_iceOnly_sensitivity.py.
Nothing here is stochastic, so there is no random seed.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, replace

import numpy as np

from cloud_classification import fraction_phase_masks

HOUR_NS = np.int64(3_600_000_000_000)        # one hour in nanoseconds


@dataclass(frozen=True)
class SceneDefinitions:
    """Thresholds of the clear-sky and ice-only tests. Defaults = Figure 7."""

    # clear sky
    clear_tcc_max: float | None = 0.05       # tcc < this (None: no strict test)
    clear_tcc_le: float | None = None        # tcc <= this (used instead, when set)
    clear_lwp_max_g_m2: float | None = 0.01  # LWP <= this, g m-2 (None: no test)
    clear_iwp_max_g_m2: float | None = 0.01  # IWP <= this, g m-2 (None: no test)
    # ice only
    ice_tcc_min: float = 0.95                # tcc >= this
    ice_fraction_min: float = 0.90           # IWP/CWP >= this (ice-only test only)
    ice_tp_max_mm_hr: float = 0.05           # tp < this, mm hr-1
    ice_adjacent_hour: bool = False          # also pass at t-1 h or t+1 h

    # --- which parts differ from Figure 7 ---------------------------------
    def clear_is_default(self) -> bool:
        d = SceneDefinitions()
        return all(getattr(self, f) == getattr(d, f) for f in CLEAR_FIELDS)

    def ice_is_default(self) -> bool:
        d = SceneDefinitions()
        return all(getattr(self, f) == getattr(d, f) for f in ICE_FIELDS)

    def is_default(self) -> bool:
        return self.clear_is_default() and self.ice_is_default()

    # --- folder tag ---------------------------------------------------------
    def tag(self) -> str:
        """Run-folder suffix naming every non-default definition ('' if none).

        Different settings never share a folder, so they cannot overwrite each
        other or the default files. '.' becomes 'p' as elsewhere in the project.
        """
        num = lambda x: "none" if x is None else f"{x:g}".replace(".", "p")
        parts = []
        if not self.clear_is_default():
            tcc = (f"tccle{num(self.clear_tcc_le)}" if self.clear_tcc_le is not None
                   else f"tcclt{num(self.clear_tcc_max)}")
            parts.append(f"_clear-{tcc}-lwp{num(self.clear_lwp_max_g_m2)}"
                         f"-iwp{num(self.clear_iwp_max_g_m2)}")
        if not self.ice_is_default():
            parts.append(f"_ice-tcc{num(self.ice_tcc_min)}-frac{num(self.ice_fraction_min)}"
                         f"-tp{num(self.ice_tp_max_mm_hr)}"
                         + ("-adj" if self.ice_adjacent_hour else ""))
        return "".join(parts)

    # --- words ----------------------------------------------------------------
    def clear_text(self) -> str:
        bits = []
        if self.clear_tcc_le is not None:
            bits.append(f"tcc <= {self.clear_tcc_le:g}")
        elif self.clear_tcc_max is not None:
            bits.append(f"tcc < {self.clear_tcc_max:g}")
        else:
            bits.append("no tcc test")
        for name, v in (("LWP", self.clear_lwp_max_g_m2), ("IWP", self.clear_iwp_max_g_m2)):
            bits.append(f"{name} <= {v:g} g m-2" if v is not None else f"no {name} test")
        return ", ".join(bits) + ", tp < the run's precipitation threshold"

    def ice_text(self) -> str:
        return (f"tcc >= {self.ice_tcc_min:g}, cloud water above the floors, "
                f"IWP/CWP >= {self.ice_fraction_min:g}, tp < {self.ice_tp_max_mm_hr:g} mm hr-1"
                + (", and the same at an adjacent hour (t-1 h or t+1 h, same season)"
                   if self.ice_adjacent_hour else ""))

    def readme_note(self) -> str:
        """Paragraph for a readME, stating the definitions this run used."""
        head = ("SCENE DEFINITIONS: the defaults (Figure 7)." if self.is_default() else
                "SCENE DEFINITIONS: CHANGED FROM THE DEFAULTS. Where this differs from a\n"
                "definition stated elsewhere in this file, THIS paragraph is what was used.")
        return (f"{head}\n"
                f"  clear sky : valid, {self.clear_text()}\n"
                f"  ice only  : valid, {self.ice_text()}\n"
                "  (liquid containing is unchanged: IWP/CWP < the run's ice_fraction_min)\n")


CLEAR_FIELDS = ("clear_tcc_max", "clear_tcc_le", "clear_lwp_max_g_m2", "clear_iwp_max_g_m2")
ICE_FIELDS = ("ice_tcc_min", "ice_fraction_min", "ice_tp_max_mm_hr", "ice_adjacent_hour")


# ----------------------------------------------------------------------------
# Settings: environment and command line
# ----------------------------------------------------------------------------
# (field, environment variable, command-line option)
_OPTIONS = (
    ("clear_tcc_max", "OV_CLEAR_TCC_MAX", "--clear-tcc-max"),
    ("clear_tcc_le", "OV_CLEAR_TCC_LE", "--clear-tcc-le"),
    ("clear_lwp_max_g_m2", "OV_CLEAR_LWP_MAX", "--clear-lwp-max"),
    ("clear_iwp_max_g_m2", "OV_CLEAR_IWP_MAX", "--clear-iwp-max"),
    ("ice_tcc_min", "OV_ICE_TCC_MIN", "--ice-tcc-min"),
    ("ice_fraction_min", "OV_ICE_FRACTION_MIN", "--ice-fraction-min"),
    ("ice_tp_max_mm_hr", "OV_ICE_TP_MAX", "--ice-tp-max"),
    ("ice_adjacent_hour", "OV_ICE_ADJACENT_HOUR", "--ice-adjacent-hour"),
)
# Fields that accept "none" (= no test).
_NULLABLE = ("clear_tcc_max", "clear_tcc_le", "clear_lwp_max_g_m2", "clear_iwp_max_g_m2")


def _parse(field: str, raw: str):
    """One setting from its text form, with a clear error for a bad value."""
    raw = str(raw).strip()
    if field == "ice_adjacent_hour":
        if raw.lower() in ("on", "true", "1", "yes"):
            return True
        if raw.lower() in ("off", "false", "0", "no"):
            return False
        raise SystemExit(f"{field} must be on or off, got {raw!r}")
    if raw.lower() == "none":
        if field not in _NULLABLE:
            raise SystemExit(f"{field} cannot be 'none'")
        return None
    try:
        value = float(raw)
    except ValueError:
        raise SystemExit(f"{field} must be a number{' or none' if field in _NULLABLE else ''}, "
                         f"got {raw!r}") from None
    if not np.isfinite(value) or value < 0:
        raise SystemExit(f"{field} must be a finite number >= 0, got {raw!r}")
    return value


def add_scene_args(parser: argparse.ArgumentParser) -> None:
    """The --clear-* and --ice-* options (all default to the environment, then Figure 7)."""
    g = parser.add_argument_group(
        "clear-sky and ice-only definitions (scene_definitions.py; default = Figure 7)")
    helps = {
        "clear_tcc_max": "clear sky: tcc < X (default 0.05; 'none' = no tcc test)",
        "clear_tcc_le": "clear sky: tcc <= X instead (the ARM-like inclusive test)",
        "clear_lwp_max_g_m2": "clear sky: LWP <= X g m-2 (default 0.01; 'none' = no test)",
        "clear_iwp_max_g_m2": "clear sky: IWP <= X g m-2 (default 0.01; 'none' = no test)",
        "ice_tcc_min": "ice only: tcc >= X (default 0.95)",
        "ice_fraction_min": "ice only: IWP/CWP >= X (default 0.90; liquid boundary unchanged)",
        "ice_tp_max_mm_hr": "ice only: tp < X mm/hr (default 0.05)",
        "ice_adjacent_hour": "ice only: also require the test at t-1 h or t+1 h (on/off)",
    }
    for field, _env, opt in _OPTIONS:
        g.add_argument(opt, dest=field, default=None, metavar="X", help=helps[field])


def resolve_scene_definitions(opts: argparse.Namespace | None = None) -> SceneDefinitions:
    """Command line, then OV_* environment, then the defaults."""
    values = {}
    for field, env, _opt in _OPTIONS:
        raw = getattr(opts, field, None) if opts is not None else None
        if raw is None:
            raw = os.environ.get(env) or None
        if raw is not None:
            values[field] = _parse(field, raw)
    # tcc <= X replaces the default strict test, unless both were given on purpose.
    if values.get("clear_tcc_le") is not None and "clear_tcc_max" not in values:
        values["clear_tcc_max"] = None
    sd = replace(SceneDefinitions(), **values)
    if sd.clear_tcc_max is not None and sd.clear_tcc_le is not None:
        raise SystemExit("give either --clear-tcc-max (tcc < X) or --clear-tcc-le (tcc <= X), "
                         "not both")
    if not 0.0 < sd.ice_fraction_min <= 1.0:
        raise SystemExit(f"ice_fraction_min must be in (0, 1], got {sd.ice_fraction_min}")
    return sd


def scene_defs(args) -> SceneDefinitions:
    """The definitions carried on a product's args (the defaults if absent)."""
    return getattr(args, "scenes", None) or SceneDefinitions()


# ----------------------------------------------------------------------------
# The tests
# ----------------------------------------------------------------------------
def clear_sky_mask(args, tcc, lwp_g_m2, iwp_g_m2, rate_mm_hr) -> np.ndarray:
    """Clear sky, any shape. Paths in g m-2, tp rate in mm hr-1, tcc 0-1.

    The default is the old ``valid & ~has_cloud & (tcc < 0.05) & ~raining``:
    has_cloud is "either floored path > 0", i.e. LWP > 0.01 or IWP > 0.01 g m-2.
    """
    sd = scene_defs(args)
    valid = np.isfinite(tcc) & np.isfinite(lwp_g_m2) & np.isfinite(iwp_g_m2)
    raining = np.isfinite(rate_mm_hr) & (rate_mm_hr >= args.precip_rate_max)
    hit = valid & ~raining
    with np.errstate(invalid="ignore"):
        if sd.clear_tcc_le is not None:
            hit &= tcc <= sd.clear_tcc_le
        elif sd.clear_tcc_max is not None:
            hit &= tcc < sd.clear_tcc_max
        if sd.clear_lwp_max_g_m2 is not None:
            hit &= lwp_g_m2 <= sd.clear_lwp_max_g_m2
        if sd.clear_iwp_max_g_m2 is not None:
            hit &= iwp_g_m2 <= sd.clear_iwp_max_g_m2
    return hit


def ice_tp_max(args) -> float:
    """The ice-only tp threshold; infinity when the run allows precipitation."""
    if not np.isfinite(args.precip_rate_max):
        return np.inf
    return scene_defs(args).ice_tp_max_mm_hr


def ice_only_candidate(args, tcc, lwp_g_m2, iwp_g_m2, rate_mm_hr) -> np.ndarray:
    """Ice only BEFORE the adjacent-hour rule, any shape.

    The default is the old ``kept & f["ice"]`` with kept = valid & tcc >= 0.95 &
    cwp > 0 & ~raining and f from fraction_phase_masks at IWP/CWP >= 0.90.
    """
    sd = scene_defs(args)
    valid = np.isfinite(tcc) & np.isfinite(lwp_g_m2) & np.isfinite(iwp_g_m2)
    f = fraction_phase_masks(lwp_g_m2, iwp_g_m2, args.liquid_fraction_min,
                             sd.ice_fraction_min, args.min_lwp, args.min_iwp)
    with np.errstate(invalid="ignore"):
        raining = np.isfinite(rate_mm_hr) & (rate_mm_hr >= ice_tp_max(args))
        return valid & (tcc >= sd.ice_tcc_min) & (f["cwp_g"] > 0.0) & f["ice"] & ~raining


def ice_candidate_from_block(args, block, keep=None) -> np.ndarray:
    """ice_only_candidate from a loaded block, with the products' unit conversions."""
    sel = slice(None) if keep is None else keep
    return ice_only_candidate(
        args,
        block["tcc"].values[sel],                         # 0-1
        block[args.liquid_var].values[sel] * 1000.0,      # kg m-2 -> g m-2
        block["tciw"].values[sel] * 1000.0,               # kg m-2 -> g m-2
        block["tp"].values[sel] * 1000.0,                 # m h-1 -> mm h-1
    )


ICE_READ_VARS = ("tcc", "tciw", "tp")   # + args.liquid_var


def adjacent_in_series(candidate: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The adjacent-hour rule on a complete series (time on axis 0).

    Keeps candidate[t] where candidate[t-1] or candidate[t+1] is also True AND
    that neighbour is exactly one hour away. ``times`` is (t,) datetime64.
    """
    c = np.asarray(candidate, dtype=bool)
    if c.shape[0] == 0:
        return c.copy()
    t_ns = np.asarray(times).astype("datetime64[ns]").astype(np.int64)
    adj = np.diff(t_ns) == HOUR_NS                                  # (t-1,)
    shape = (-1,) + (1,) * (c.ndim - 1)
    prev_ok = np.zeros_like(c)
    next_ok = np.zeros_like(c)
    prev_ok[1:] = c[:-1] & adj.reshape(shape)
    next_ok[:-1] = c[1:] & adj.reshape(shape)
    return c & (prev_ok | next_ok)


class AdjacentHour:
    """The adjacent-hour rule for a pass that streams ``iter_time_blocks``.

    ``ds`` is the streamed dataset, ``use_step`` the (n_time,) mask of hours the
    pass uses (its season windows), ``args`` the product's args. Call
    ``apply(i0, keep, candidate)`` once per block, in time order, with the
    block's start index, its keep mask and its (t_kept, lat, lon) candidate.
    """

    def __init__(self, ds, use_step: np.ndarray, args):
        self.ds, self.use_step, self.args = ds, np.asarray(use_step, bool), args
        self.times = np.asarray(ds["valid_time"].values).astype("datetime64[ns]")
        self.vars = [*ICE_READ_VARS, args.liquid_var]
        self.cache: dict[int, np.ndarray] = {}     # step index -> (lat, lon) candidate
        self.n_extra_reads = 0

    def _candidate_at(self, step: int) -> np.ndarray:
        if step not in self.cache:
            hour = self.ds[self.vars].isel(valid_time=[step]).load()
            self.cache[step] = ice_candidate_from_block(self.args, hour)[0]
            self.n_extra_reads += 1
        return self.cache[step]

    def _neighbour(self, step: int, other: int) -> bool:
        """Is ``other`` a usable neighbour of ``step`` (in the run, 1 h apart)?"""
        if other < 0 or other >= self.use_step.size or not self.use_step[other]:
            return False
        return abs(int((self.times[other] - self.times[step]).astype(np.int64))) == HOUR_NS

    def apply(self, i0: int, keep: np.ndarray, candidate: np.ndarray) -> np.ndarray:
        steps = i0 + np.flatnonzero(keep)                             # (t,) archive indices
        c = np.asarray(candidate, dtype=bool)
        out = adjacent_in_series(c, self.times[steps])                # interior neighbours
        first, last = int(steps[0]), int(steps[-1])
        # The first hour's earlier neighbour and the last hour's later one lie
        # outside this block: from the cache (the previous block's last hour) or
        # read now (the hour after this block).
        prev = first - 1
        if self._neighbour(first, prev):
            out[0] |= c[0] & self._candidate_at(prev)
        nxt = last + 1
        if self._neighbour(last, nxt):
            out[-1] |= c[-1] & self._candidate_at(nxt)
        # Keep only what the next block can need: this block's last hour, and the
        # hour after it if it was read.
        self.cache = {k: v for k, v in self.cache.items() if k == nxt}
        self.cache[last] = c[-1]
        return out


__all__ = [
    "SceneDefinitions", "add_scene_args", "resolve_scene_definitions", "scene_defs",
    "clear_sky_mask", "ice_only_candidate", "ice_candidate_from_block",
    "adjacent_in_series", "AdjacentHour", "ice_tp_max",
]
