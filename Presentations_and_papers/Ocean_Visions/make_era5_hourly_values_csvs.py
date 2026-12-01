#!/usr/bin/env python3
"""Hourly ERA5 LWP, cloud temperature and DLR by cloud type and surface class.

WHAT IT WRITES
==============
For Genie's monthly box plots (part 2 of her results), one row per hour of
the 11-season record (1 Oct - 31 Mar, 2014/15 .. 2024/25; 48,120 hours) and
one column per sky state, laid out as her templates
(``~/Downloads/ERA5_*_perHour_2014_2025_OpenOcean.csv``):

    ERA5_LWP_perHour_2014_2025_<CLASS>.csv
        date, liquid_containing, liquid_only, ice_only                  [g m-2]
    ERA5_CloudTemp_perHour_2014_2025_<CLASS>.csv
        date, liquid_containing, liquid_only, ice_only                  [deg C]
    ERA5_DLR_perHour_2014_2025_<CLASS>.csv
        date, liquid_containing, liquid_only, ice_only, clear_sky,
        clear_sky_calc_liquid_containing, clear_sky_calc_liquid_only,
        clear_sky_calc_ice_only                                         [W m-2]

    <CLASS> in UTQ, Land, OpenOcean, PackIce

plus ``cell_counts/ERA5_nCells_perHour_2014_2025_<CLASS>.csv`` (how many grid
cells stand behind every value) and a readME.

WHICH HOURS
===========
The sky states are those of the earlier collaborator files and figure 7,
built from the netCDF script's SETTINGS (imported, not copied):

    liquid containing / liquid only / ice only
        tcc >= 0.95, cloud water above the 0.01 g m-2 floors,
        tp < 0.05 mm hr-1, then the phase from the floored LWP/CWP
        (liquid containing IWP/CWP < 0.90; liquid only LWP/CWP >= 0.90;
        ice only IWP/CWP >= 0.90)
        With the supercooled-only filter on (ov_config SUPERCOOLED_ONLY; the
        default with GDEX/S3), liquid containing and liquid only also need a
        liquid-weighted cloud temperature < 0 C (cloud_temp_filter.py).
    clear sky
        LWP and IWP both <= 0.01 g m-2, tcc < 0.05 (plot_dlr_by_phase's
        DEFAULT_CLEAR_TCC_MAX), tp < 0.05 mm hr-1

ONE VALUE PER HOUR PER CLASS
============================
UTQ is one grid cell: its value is that cell's, or blank when the cell is not
in the state. For a surface class the value is the MEAN over every cell of the
class that is in the state in that hour, blank when none is, weighted by
cos(latitude) by default or equally with --cell-weighting uniform (area-weighted
files carry "areaWeighted" in their names). The cell counts are written alongside so a cell-hour-weighted
statistic can be rebuilt from the hourly means if wanted.

THE QUANTITIES
==============
LWP        1000 * tclw (g m-2): total column cloud liquid water, unfloored.
DLR        msdwlwrf (W m-2): mean surface downward longwave over the hour
           ending at the time stamp.
clear_sky_calc_<state>
           msdwlwrfcs (W m-2): ERA5's own clear-sky downward longwave --
           the same radiation calculation with the clouds removed -- over the
           hours of that state.
CloudTemp  from the PRESSURE-LEVEL archive (temperature t, cloud liquid
           clwc and ice ciwc on 23 levels), as in
           turbulent_flux_response.cloud_temperature_field:

               T_liq = sum_l (clwc_l dp_l T_l) / sum_l (clwc_l dp_l)

           the liquid-water-weighted mean temperature of the column, used for
           liquid containing and liquid only; ice only uses the same formula
           with ciwc (the temperature of the ice). dp_l is the pressure
           thickness of level l, clipped at the surface pressure
           (convert_specific_to_absolute.layer_thickness_pa). A column whose
           weighting path is below 1e-3 g m-2 gets no value.

           Hours without pressure-level data are blank. The local archive
           (data/barrow_pressure) covers 2024/25 within this record; run with
           --storage glade (on NCAR Casper) or --storage s3 to fill the other
           seasons from NCAR's ERA5 copy (whole-globe chunks per hour, ~3 TB
           read for 11 seasons -- practical on GLADE, not on a laptop).

Usage
-----
    python make_era5_hourly_values_csvs.py                    # local data, ~2 min
    python make_era5_hourly_values_csvs.py --storage glade    # all seasons, on Casper
    python make_era5_hourly_values_csvs.py --box 82 -175 65 -110 --years 2014-2024

INPUTS (command line)
=====================
  This script's own options (python make_era5_hourly_values_csvs.py --help lists them too):
  --out-dir DIR       output folder (default <run folder>/era5_hourly_values_csv[_areaWeighted])
  --cell-weighting area|uniform   cos(latitude) or equal cells (default area)
  Shared by every script (ov_config.py, "THE OPTIONS EVERY SCRIPT TAKES"):
    --region / --box / --region-name / --years   domain and season start years
    --storage                       where ERA5 is read from (local, glade, s3, ...)
    --supercooled-only auto|on|off  liquid kept only if cloud temperature < 0 C
    --results-dir DIR               folder holding the run folder (or the run folder
                                    itself), e.g. a run copied from Casper
    --clear-* / --ice-*             clear-sky and ice-only definitions
                                    (scene_definitions.py; default = Figure 7)
  Together, --region, --years, --supercooled-only and the --clear-*/--ice-*
  options name the run folder <domain>_<span>[_supercooled][_clear-...][_ice-...].
"""

from __future__ import annotations

import argparse
import warnings
from datetime import datetime, timezone
from pathlib import Path

# First, before numpy: on Casper it sets thread limits and the cache location,
# and it puts the analysis modules on sys.path.
import ov_config as ov

import numpy as np
import pandas as pd

# Figure settings and the module path setup live in the netCDF script.
from make_era5_utqiagvik_filtered_netcdf import HERE, SETTINGS, build_args, git_describe
# The supercooled fractions table: same groups and writer as the hour counts.
from make_era5_hour_count_csvs import (  # noqa: E402
    TALLY_GROUP_ORDER,
    supercooled_tally_groups,
    write_supercooled_fractions,
)
from cloud_temp_filter import (  # noqa: E402  shared cloud-temperature code
    FRACTIONS_README,
    PL_BLOCK_HOURS,
    SupercooledFilter,
    open_pressure_archive,
    readme_note,
    weighted_cloud_temperature,
)

import plot_lwp_histogram_by_surface_class as lwph  # noqa: E402
from cloud_classification import fraction_phase_masks  # noqa: E402
from scene_definitions import AdjacentHour, clear_sky_mask, ice_only_candidate, scene_defs  # noqa: E402
from plot_dlr_by_phase import DEFAULT_CLEAR_TCC_MAX  # noqa: E402
from plot_surface_class_timeseries import (  # noqa: E402
    season_layout,
    select_seasons,
    site_cell_mask,
    site_in_grid,
)
from seb_analysis_common import (  # noqa: E402
    load_seb_data,
    resolve_region_dir,
)
from surface_classification import (  # noqa: E402
    CLASS_CODES,
    align_lsm_to_grid,
    area_weights_2d,
    classify_cells,
    iter_time_blocks,
    load_land_sea_mask,
)
from turbulent_flux_response import CLOUD_T_MIN_LWP_G  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

# Folder name of this product; ov_config decides which directory holds it.
OUT_PRODUCT = "era5_hourly_values_csv"

# Output slots: UTQ (one cell) and the three classes Genie asked for.
SLOTS: tuple[str, ...] = ("UTQ", "Land", "OpenOcean", "PackIce")
SLOT_CLASS = {"Land": "land", "OpenOcean": "open_ocean", "PackIce": "sea_ice"}

STATES: tuple[str, ...] = ("liquid_containing", "liquid_only", "ice_only", "clear_sky")
CLOUD_STATES = STATES[:3]

# (quantity, state) -> output column, per file, in template order.
FILES = {
    "LWP": [("lwp", s, s) for s in CLOUD_STATES],
    "CloudTemp": [("tcld", s, s) for s in CLOUD_STATES],
    "DLR": ([("dlr", s, s) for s in STATES]
            + [("dlr_cs", s, f"clear_sky_calc_{s}") for s in CLOUD_STATES]),
}
QUANTS = sorted({(q, s) for cols in FILES.values() for q, s, _ in cols})

# Cloud temperature: open_pressure_archive, weighted_cloud_temperature and
# PL_BLOCK_HOURS now live in cloud_temp_filter.py, shared with the
# supercooled-only filter; imported above under the same names.


# ----------------------------------------------------------------------------
# The streaming pass
# ----------------------------------------------------------------------------
def accumulate(args: argparse.Namespace) -> dict:
    """Per-hour sums and counts of every (quantity, state) for every slot."""
    region_dir = resolve_region_dir(args)
    ds = load_seb_data(args.region, None, None, region_dir.parent)
    lsm = align_lsm_to_grid(
        load_land_sea_mask(args.region,
                           lwph.resolve_data_root(args.storage, args.data_root),
                           args.mask_grid), ds)

    layout = season_layout(ds, args)
    keep_idx, used, _ = select_seasons(layout, args)
    s_idx, in_window = layout["s_idx"], layout["in_window"]
    wanted = np.zeros(len(layout["seasons"]), dtype=bool)
    wanted[keep_idx] = True
    use_step = in_window & (s_idx >= 0) & wanted[np.clip(s_idx, 0, None)]
    times = np.asarray(ds["valid_time"].values)
    row_of_step = np.cumsum(use_step) - 1
    n_hour, n_slot = int(use_step.sum()), len(SLOTS)

    site_mask, site_lat, site_lon = site_cell_mask(ds)
    has_site = site_in_grid(ds)
    if not has_site:
        print(f"  note: {args.region!r} does not contain the ARM site; no UTQ files will "
              f"be written", flush=True)
    pds = open_pressure_archive(args, ds)
    t_pl = pds["valid_time"].values if pds is not None else np.array([], "M8[ns]")
    # Supercooled-only: liquid states keep only cloud temperature < 0 C. This
    # script already computes that temperature (t_liq below, same code as the
    # filter), so the filter is only used for its rule and its tallies.
    flt = SupercooledFilter(args, ds) if getattr(args, "supercooled_only", False) else None

    # sums[(q, s)] and counts[(q, s)]: (hour, slot). n_state[s]: cells in state.
    sums = {k: np.zeros((n_hour, n_slot)) for k in QUANTS}
    # wsums[(q, s)]: the denominator of the mean, the summed cell weights (h, slot).
    wsums = {k: np.zeros((n_hour, n_slot)) for k in QUANTS}
    if args.cell_weighting == "area":
        cell_weight = area_weights_2d(ds["latitude"].values, ds.sizes["longitude"])  # (lat, lon)
    else:
        cell_weight = None
    counts = {k: np.zeros((n_hour, n_slot), dtype=np.int32) for k in QUANTS}
    n_state = {s: np.zeros((n_hour, n_slot), dtype=np.int32) for s in STATES}
    n_pl_hours = 0
    pl_matched = np.zeros(n_hour, dtype=bool)        # hour has pressure-level data
    # Ice only with the adjacent-hour rule: neighbours across block edges.
    adjacent = AdjacentHour(ds, use_step, args) if scene_defs(args).ice_adjacent_hour else None

    read_vars = ["tcc", args.liquid_var, "tciw", "tp", "siconc",
                 "msdwlwrf", "msdwlwrfcs", "sp", "t2m"]   # t2m: supercooled fallback
    print(f"  Streaming {n_hour:,} hours ...", flush=True)
    for i0, block in iter_time_blocks(ds, read_vars, args.block_hours,
                                      keep_mask=use_step):
        sl = slice(i0, i0 + block.sizes["valid_time"])
        keep = use_step[sl]
        if not keep.any():
            continue
        rows = row_of_step[sl][keep]                             # (t,)
        n_t = rows.size

        # --- spatial slots ---------------------------------------------------
        classes = classify_cells(lsm, block["siconc"].values, args.lsm_tol,
                                 args.open_ocean_max_siconc,
                                 args.sea_ice_min_siconc,
                                 args.land_max_siconc)[keep]
        slot_masks = [np.broadcast_to(site_mask, classes.shape)]
        slot_masks += [classes == CLASS_CODES[SLOT_CLASS[n]] for n in SLOTS[1:]]

        # --- sky states, exactly as the earlier collaborator files ------------
        tcc = block["tcc"].values[keep]                          # 0-1
        lwp_g_m2 = block[args.liquid_var].values[keep] * 1000.0  # kg -> g m-2
        iwp_g_m2 = block["tciw"].values[keep] * 1000.0
        rate_mm_hr = block["tp"].values[keep] * 1000.0           # m h-1 -> mm h-1
        valid = np.isfinite(tcc) & np.isfinite(lwp_g_m2) & np.isfinite(iwp_g_m2)
        raining = np.isfinite(rate_mm_hr) & (rate_mm_hr >= args.precip_rate_max)
        f = fraction_phase_masks(lwp_g_m2, iwp_g_m2,
                                 args.liquid_fraction_min, args.ice_fraction_min,
                                 args.min_lwp, args.min_iwp)
        has_cloud = valid & (f["cwp_g"] > 0.0)                   # a path above its floor
        kept = valid & (tcc >= args.min_cloud_fraction) & has_cloud & ~raining
        state = {
            "liquid_containing": kept & (f["liquid"] | f["mixed"]),
            "liquid_only": kept & f["liquid"],
            # Ice only and clear sky from scene_definitions; the defaults are the
            # earlier kept & IWP/CWP >= 0.90 and Figure 7's clear sky (both paths
            # at or below the floors, tcc < DEFAULT_CLEAR_TCC_MAX = 0.05).
            "ice_only": ice_only_candidate(args, tcc, lwp_g_m2, iwp_g_m2, rate_mm_hr),
            "clear_sky": clear_sky_mask(args, tcc, lwp_g_m2, iwp_g_m2, rate_mm_hr),
        }
        if adjacent is not None:
            state["ice_only"] = adjacent.apply(sl.start, keep, state["ice_only"])

        # --- quantities ------------------------------------------------------
        t_liq = np.full(tcc.shape, np.nan)
        t_ice = np.full(tcc.shape, np.nan)
        t_low = np.full(tcc.shape, np.nan)       # lowest above-ground level, deg C
        if t_pl.size:
            tk = times[sl][keep]
            pos = np.searchsorted(t_pl, tk)
            inside = pos < t_pl.size
            match = np.zeros(n_t, dtype=bool)
            match[inside] = t_pl[pos[inside]] == tk[inside]
            hit = np.flatnonzero(match)
            n_pl_hours += hit.size
            pl_matched[rows[hit]] = True
            sp_pa = block["sp"].values[keep]
            for j0 in range(0, hit.size, PL_BLOCK_HOURS):
                h = hit[j0:j0 + PL_BLOCK_HOURS]
                t_liq[h], t_ice[h], t_low[h] = weighted_cloud_temperature(
                    pds, pos[h], sp_pa[h], lowest_level=True)
        if flt is not None:
            if not (t_pl.size and match.all()):
                raise ValueError("the supercooled-only filter needs pressure-level data for "
                                 "every hour; some hours have none")
            # Removes non-supercooled cell-hours from liquid containing and
            # liquid only (rules in cloud_temp_filter.py), so every LWP, CloudTemp
            # and DLR mean below uses only supercooled liquid-containing clouds.
            # Cells kept by the surface fallback have no T_cloud, so they count
            # in the LWP and DLR means but not in CloudTemp (see cell_counts/).
            t2m_C = block["t2m"].values[keep].astype(float) - 273.15
            # tally: the same per-season, per-group counts as hour_count, so the
            # two products' fraction tables must agree exactly.
            flt.apply_temperature(t_liq, t2m_C, t_low, state, tally=supercooled_tally_groups(
                np.asarray(layout["seasons"])[s_idx[sl][keep]], classes, site_mask,
                has_site, valid))
        value = {
            "lwp": lwp_g_m2,
            "dlr": block["msdwlwrf"].values[keep],
            "dlr_cs": block["msdwlwrfcs"].values[keep],
        }

        # --- sums and counts per (hour, slot) ---------------------------------
        for si, sm in enumerate(slot_masks):
            for s in STATES:
                n_state[s][rows, si] = (state[s] & sm).sum(axis=(1, 2))
            for q, s in QUANTS:
                v = (t_ice if s == "ice_only" else t_liq) if q == "tcld" else value[q]
                sel = state[s] & sm & np.isfinite(v)
                if cell_weight is None:
                    # Left as is, in the field's own float32, so uniform output is
                    # byte-identical to the files already delivered.
                    sums[(q, s)][rows, si] = np.where(sel, v, 0.0).sum(axis=(1, 2))
                    wsums[(q, s)][rows, si] = sel.sum(axis=(1, 2))
                else:
                    sums[(q, s)][rows, si] = np.where(sel, v * cell_weight, 0.0).sum(axis=(1, 2))
                    wsums[(q, s)][rows, si] = (sel * cell_weight).sum(axis=(1, 2))
                counts[(q, s)][rows, si] = sel.sum(axis=(1, 2))

    print(f"  pressure-level data matched {n_pl_hours:,} of {n_hour:,} hours")
    if flt is not None:
        print(flt.report())
    return {"sums": sums, "wsums": wsums, "cell_weighting": args.cell_weighting,
            "counts": counts, "n_state": n_state,
            "time": times[use_step], "seasons": list(used),
            "season_of_hour": np.asarray(layout["seasons"])[s_idx[use_step]],
            "n_pl_hours": n_pl_hours, "pl_matched": pl_matched, "site_lat": site_lat, "site_lon": site_lon,
            "has_site": has_site,
            "supercooled": flt.summary() if flt is not None else None,
            "supercooled_fractions": (flt.fractions_table(TALLY_GROUP_ORDER)
                                      if flt is not None else None)}


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def hourly_mean(R: dict, q: str, s: str, slot: int) -> np.ndarray:
    """Weighted mean over the slot's cells in the state; NaN where there are none."""
    n = R["counts"][(q, s)][:, slot]
    w = R["wsums"][(q, s)][:, slot]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, R["sums"][(q, s)][:, slot] / np.where(n > 0, w, 1.0), np.nan)


def active_slots(R: dict) -> list[tuple[int, str]]:
    """(index, name) of the slots this run writes: UTQ only if it is in the domain."""
    return [(si, name) for si, name in enumerate(SLOTS) if si != 0 or R["has_site"]]


def write_all(R: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cell_counts").mkdir(exist_ok=True)
    span = ov.span_tag(R["seasons"])
    dates = pd.to_datetime(R["time"]).strftime("%Y-%m-%d %H:%M:%S")
    written = []
    for si, name in active_slots(R):
        for fname, cols in FILES.items():
            df = pd.DataFrame({"date": dates})
            for q, s, col in cols:
                df[col] = hourly_mean(R, q, s, si)
            # No "_areaWeighted_" in the file name: the folder name
            # (era5_hourly_values_csv_areaWeighted) already says so, and the
            # names were getting long.
            path = out_dir / f"ERA5_{fname}_perHour_{span}_{name}.csv"
            df.to_csv(path, index=False, float_format="%.2f")   # template: 2 dp
            written.append(path)
        cnt = pd.DataFrame({"date": dates})
        for s in STATES:
            cnt[s] = R["n_state"][s][:, si]
        for s in CLOUD_STATES:
            cnt[f"cloudTemp_{s}"] = R["counts"][("tcld", s)][:, si]
        path = out_dir / "cell_counts" / f"ERA5_nCells_perHour_{span}_{name}.csv"
        cnt.to_csv(path, index=False)
        written.append(path)
    return written


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------
def check_against_earlier_files(R: dict, run: ov.RunConfig) -> None:
    """UTQ against the netCDF file, class state counts against the hour CSVs.

    Compares only with files from this same domain, seasons and storage, so a
    Barrow CSV is never used to judge a run over a different box.
    """
    import xarray as xr

    span = ov.span_tag(R["seasons"])
    nc = HERE / f"era5_utqiagvik_OV_figs1-2-4_filtered_{span.replace('_', '-')}.nc"
    if run.is_baseline and nc.exists():
        d = xr.open_dataset(nc)
        t_nc = d["valid_time"].values
        row = np.searchsorted(R["time"], t_nc)
        for s, flag in (("liquid_containing", "is_liquid_containing"),
                        ("liquid_only", "is_liquid_only"), ("ice_only", "is_ice_only")):
            mine = R["n_state"][s][:, 0] == 1
            ref = np.zeros_like(mine)
            ref[row[d[flag].values == 1]] = True
            assert np.array_equal(mine, ref), f"UTQ {s} hours differ from the netCDF"
        lc = d["is_liquid_containing"].values == 1
        for q, var, scale in (("lwp", "tclw", 1000.0), ("dlr", "msdwlwrf", 1.0),
                              ("dlr_cs", "msdwlwrfcs", 1.0)):
            got = hourly_mean(R, q, "liquid_containing", 0)[row[lc]]
            ref = d[var].values[lc] * scale
            assert np.allclose(got, ref, rtol=1e-6, atol=1e-6), f"UTQ {q} differs"
        print("  UTQ states and values match the netCDF file exactly")

    hc = run.out_dir("era5_hour_count_csv")
    n_compared = 0
    for name in SLOTS[1:]:
        f = hc / f"ERA5_totalHours_perSeason_{span}_{name}.csv"
        if not f.exists():
            continue
        n_compared += 1
        ref = pd.read_csv(f)
        si = SLOTS.index(name)
        for k, y in enumerate(R["seasons"]):
            sel = R["season_of_hour"] == y
            for s in CLOUD_STATES:
                got = int(R["n_state"][s][sel, si].sum())
                assert got == int(ref[s].iloc[k]), f"{name} {y} {s}: {got} vs {ref[s].iloc[k]}"
    if n_compared:
        print("  class cell-hours match era5_hour_count_csv exactly")
    else:
        print("  no era5_hour_count_csv tables for this run to compare against")


# ----------------------------------------------------------------------------
# readME
# ----------------------------------------------------------------------------
def write_readme(R: dict, args: argparse.Namespace, out_dir: Path) -> Path:
    span = ov.span_tag(R["seasons"])
    has_site = R["has_site"]
    class_names = " | ".join(name for _si, name in active_slots(R))
    # Share of each season's hours with pressure-level data.
    cov = []
    for y in R["seasons"]:
        sel = R["season_of_hour"] == y
        frac = R["pl_matched"][sel].mean()
        if frac > 0:
            cov.append(f"{y}/{(y + 1) % 100:02d} ({100 * frac:.0f}% of its hours)")
    n_clear = R["n_state"]["clear_sky"][:, 0].sum()
    mean_word = ("cos(latitude)-weighted mean" if R["cell_weighting"] == "area"
                 else "unweighted mean")
    clear_text = (f"Clear sky is rare in ERA5 at UTQ: {int(n_clear):,} of {len(R['time']):,} hours."
                  if has_site else "The ARM site is outside this domain, so there are no UTQ files.")
    site_text = (f"""UTQ is the single ERA5 grid cell containing the ARM site ({R['site_lat']:.2f} N, {abs(R['site_lon']):.2f} W):
its value is that cell's. For Land""" if has_site else "For Land")
    text = f"""HOURLY ERA5 LWP, CLOUD TEMPERATURE AND DLR BY SKY STATE AND SURFACE CLASS
=========================================================================

Andrew Buggee, Scripps Institution of Oceanography, UC San Diego
Generated {datetime.now(timezone.utc):%Y-%m-%d} by make_era5_hourly_values_csvs.py (repo {git_describe()})

Companion to ../era5_hour_count_csv/readME.txt, which describes the ERA5
data, the filters, the surface classes and the plot colours. The hours and
cloud types here are the same ones counted there.

{readme_note(R.get("supercooled"))}{"" if R.get("supercooled") is None else chr(10) + FRACTIONS_README}{"" if scene_defs(args).is_default() else chr(10) + scene_defs(args).readme_note()}

1. LAYOUT
---------
One row per hour, every hour of 1 Oct - 31 Mar, {R['seasons'][0]}/{(R['seasons'][0] + 1) % 100:02d}
through {R['seasons'][-1]}/{(R['seasons'][-1] + 1) % 100:02d} ({len(R['time']):,} hours, UTC; the time stamp is the
end of the hour for the fluxes). A cell is blank when no grid cell of the class
was in that sky state in that hour.

  ERA5_LWP_perHour_{span}_<CLASS>.csv        g m-2
      date, liquid_containing, liquid_only, ice_only
  ERA5_CloudTemp_perHour_{span}_<CLASS>.csv  deg C
      date, liquid_containing, liquid_only, ice_only
  ERA5_DLR_perHour_{span}_<CLASS>.csv        W m-2
      date, liquid_containing, liquid_only, ice_only, clear_sky,
      clear_sky_calc_liquid_containing, clear_sky_calc_liquid_only,
      clear_sky_calc_ice_only

  <CLASS> = {class_names}

  cell_counts/ERA5_nCells_perHour_{span}_<CLASS>.csv
      number of grid cells in each sky state in each hour (the cells behind
      each value), and the number of those with a cloud temperature.


2. SKY STATES
-------------
  liquid containing  tcc >= {args.min_cloud_fraction:g}, LWP or IWP above {args.min_lwp:g} g m-2,
                     tp < {args.precip_rate_max:g} mm hr-1, IWP/CWP < {args.ice_fraction_min:.2f}
  liquid only        as above with LWP/CWP >= {args.liquid_fraction_min:.2f} (a subset of liquid containing)
  ice only           as above with IWP/CWP >= {args.ice_fraction_min:.2f}
  clear sky          LWP <= {args.min_lwp:g} and IWP <= {args.min_iwp:g} g m-2, tcc < {DEFAULT_CLEAR_TCC_MAX:g},
                     tp < {args.precip_rate_max:g} mm hr-1

CWP = LWP + IWP after setting each path at or below its floor to zero.
{clear_text}


3. QUANTITIES
-------------
  LWP        1000 x tclw, total column cloud liquid water (g m-2).
  DLR        msdwlwrf, surface downward longwave, mean over the hour (W m-2).
  clear_sky_calc_<state>
             msdwlwrfcs, ERA5's clear-sky surface downward longwave: the same
             radiation calculation with the clouds removed, for the hours of
             that state (W m-2). DLR - clear_sky_calc is the longwave cloud
             radiative effect at the surface.
  CloudTemp  from ERA5 pressure-level data (temperature, cloud liquid water
             content clwc and cloud ice water content ciwc on 23 levels,
             1000-200 hPa): the condensate-weighted mean temperature of the
             column,

                 T = sum_l (q_l dp_l T_l) / sum_l (q_l dp_l)

             with q = clwc (liquid-weighted) for liquid containing and liquid
             only, and q = ciwc (ice-weighted) for ice only; dp_l is the
             pressure thickness of level l, clipped at the surface. It is the
             temperature of the cloud's liquid (or ice), weighted toward where
             most of it is -- not cloud-base or cloud-top temperature. A column
             with less than {CLOUD_T_MIN_LWP_G:g} g m-2 of the weighting species on the
             pressure levels has no value.

             COVERAGE in this version: pressure-level data were available for
             {'; '.join(cov) or 'no hours'}.
             CloudTemp is blank for every other hour.


4. ONE VALUE PER HOUR
---------------------
{site_text}, OpenOcean and PackIce the value is the
{mean_word} over every grid cell of the class in that sky state in that
hour. A box plot of these hourly values gives each HOUR equal weight; to give
each grid-cell-hour equal weight instead, weight each value by its count in
cell_counts/. OpenOcean has no cells at all in most mid-winter hours, so its
Dec-Mar columns are mostly blank.
"""
    path = out_dir / "readME.txt"
    # Written as is: the file names carry no weighting tag (the folder does).
    path.write_text(text)
    return path


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", type=Path, default=None,
                   help=f"output directory (default {OUT_PRODUCT}/, placed by ov_config)")
    ov.add_weighting_arg(p)
    ov.add_run_args(p)
    opts = p.parse_args(argv)
    run = ov.run_from_args(opts)
    out_dir = opts.out_dir or run.out_dir(OUT_PRODUCT + ov.weight_suffix(opts.cell_weighting))

    args = build_args({**SETTINGS, **run.settings(), "cell_weighting": opts.cell_weighting})
    print("=" * 72)
    print("Hourly ERA5 LWP / cloud temperature / DLR by sky state and class")
    print(run.report())
    print("=" * 72)
    R = accumulate(args)
    check_against_earlier_files(R, run)
    written = write_all(R, out_dir)
    if R.get("supercooled_fractions") is not None:
        written.append(write_supercooled_fractions(R, out_dir))
    readme = write_readme(R, args, out_dir)
    print(f"\n  -> {len(written)} CSV files + {readme.name} in {out_dir}")


if __name__ == "__main__":
    main()
