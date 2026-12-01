#!/usr/bin/env python3
"""CSV tables of ERA5 cloud cell-hours behind Ocean Visions figures 1, 2 and 4.

WHAT IT WRITES
==============
Counts of ERA5 cell-hours by cloud phase, for the ARM grid cell at Utqiagvik
(UTQ) and for each of the five surface classes of the Barrow domain, at three
time resolutions:

    per season   rows = 11 seasons,  cols = liquid containing / liquid only / ice only
                 ERA5_totalHours_perSeason_2014_2025_<class>.csv           (6 files)
    per month    rows = Oct..Mar,    cols = the 11 seasons; one file per phase
                 ERA5_totalHours_perMonth_2014_2025_<phase>_<class>.csv    (18 files)
    per day      rows = every day,   cols = date + the three phases
                 ERA5_totalHours_perDay_2014_2025_<class>.csv              (6 files)

    <class> in UTQ, Land, Coastal, OpenOcean, MarginalSeaIce, PackIce
    <phase> in liquidContaining, liquidOnly, iceOnly

plus, in ``normalization/``, the matching totals of ALL valid cell-hours in
each class (before any cloud filter), so a count can be turned into a
fraction of the class's area-time; and ``readME.txt``.

THE FILTER
==========
Identical to ``make_era5_utqiagvik_filtered_netcdf.py``, whose ``SETTINGS``
are imported rather than copied: overcast (tcc >= 0.95), cloud water above
the 0.01 g m-2 floors, not precipitating (tp < 0.05 mm hr-1), [with the
supercooled-only filter on -- the default with GDEX/S3, see cloud_temp_filter.py
-- liquid containing and liquid only also need cloud temperature < 0 C], 1 Oct - 31 Mar
of 2014/15 .. 2024/25. Phase from the floored liquid share LWP/CWP:
liquid containing IWP/CWP < 0.90, liquid only LWP/CWP >= 0.90, ice only
IWP/CWP >= 0.90.

COUNTS, NOT WEIGHTED MEANS
==========================
Every entry is a plain count of (cell, hour) pairs: at UTQ that is hours; for
a class it is summed over every cell that was in that class in that hour.
Two consequences worth stating in the readME:

* The class figures in the notebook show cos(latitude)-weighted occupancy
  scaled to hours per season -- "hours at a typical cell of the class" --
  not totals. Totals here grow with the class's size, which for the ocean
  classes changes hour by hour as the ice edge moves (siconc is hourly).
  The normalization/ files are the denominators for turning a total into an
  (unweighted) occupancy.
* A cell's class is decided hour by hour, so one cell can contribute to open
  ocean in October and pack ice in December.

HOW THE NUMBERS ARE MADE
========================
One streaming pass over the archive (about 4 minutes) accumulates counts per
(day, class, category); the monthly and seasonal tables are sums of the
daily ones, so the three resolutions cannot disagree. The loader, land-sea
mask, surface classifier, season calendar and phase classifier are the
modules' own functions -- the same ones ``lwph.prepare`` calls.

``--verify`` re-runs ``lwph.prepare`` with ``cell_weighting="uniform"``, under
which its monthly accumulators ARE plain cell-hour counts, and requires every
monthly entry to match exactly (another ~4 minutes).

Usage
-----
    python make_era5_hour_count_csvs.py
    python make_era5_hour_count_csvs.py --verify
    python make_era5_hour_count_csvs.py --out-dir /path/to/dir
    python make_era5_hour_count_csvs.py --box 82 -175 65 -110 --years 2014-2024

DOMAIN, YEARS AND DATA SOURCE
=============================
Set by ``ov_config.py``: its settings block, the OV_* environment variables, or
``--region`` / ``--box N W S E`` / ``--years`` / ``--storage`` here. On Casper
ERA5 is read in place from GDEX (d633000). Runs other than the local Barrow
2014-2024 record write to their own folder (see ``ov_config.py``).

A domain that does not contain the ARM site writes no UTQ tables.

INPUTS (command line)
=====================
  This script's own options (python make_era5_hour_count_csvs.py --help lists them too):
  --out-dir DIR       output folder (default <run folder>/era5_hour_count_csv)
  --verify            also require exact agreement with lwph.prepare (~4 min more;
                      only with the default definitions and the filter off)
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
from matplotlib.colors import to_hex, to_rgb

# The netCDF script holds the figure settings and puts the analysis modules on
# sys.path; importing it is what keeps the two products on one definition.
from make_era5_utqiagvik_filtered_netcdf import SETTINGS, build_args, git_describe
from cloud_temp_filter import FRACTIONS_README, SupercooledFilter, readme_note  # noqa: E402
from scene_definitions import AdjacentHour, ice_only_candidate, scene_defs  # noqa: E402

import plot_lwp_histogram_by_surface_class as lwph  # noqa: E402
from cloud_classification import fraction_phase_masks  # noqa: E402
from plot_surface_class_timeseries import (  # noqa: E402
    season_layout,
    select_seasons,
    site_cell_mask,
    site_in_grid,
)
from seb_analysis_common import load_seb_data, resolve_region_dir  # noqa: E402
from surface_classification import (  # noqa: E402
    CLASS_CODES,
    CLASS_ORDER,
    UNCLASSIFIED,
    align_lsm_to_grid,
    area_weights_2d,
    classify_cells,
    iter_time_blocks,
    load_land_sea_mask,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# Folder name of this product; ov_config decides which directory holds it.
OUT_PRODUCT = "era5_hour_count_csv"

# ----------------------------------------------------------------------------
# Axes of the count array
# ----------------------------------------------------------------------------
# Output name of each spatial slot. UTQ is NOT a sixth class: its cell is also
# counted in whichever class it falls in that hour (land or coastal).
SLOT_NAMES: tuple[str, ...] = ("UTQ", "Land", "Coastal", "OpenOcean",
                               "MarginalSeaIce", "PackIce")
# Module class name behind each class slot (pack ice is "sea_ice" there:
# siconc > 0.95).
SLOT_CLASS = {"Land": "land", "Coastal": "coastal", "OpenOcean": "open_ocean",
              "MarginalSeaIce": "marginal_ice", "PackIce": "sea_ice"}
I_UTQ = 0

# Categories counted per (day, slot). The last is the denominator: every
# valid cell-hour of the slot, before the cloud filters.
# overcast_no_condensate (cloudy, dry, but no cloud water above the floors)
# is not written to any table; it is counted only so the readME can state how
# far figure 1's ice-only bars (which include it) differ from ice_only here.
CATS: tuple[str, ...] = ("liquid_containing", "liquid_only", "ice_only",
                         "all_valid", "overcast_no_condensate")
FILE_TAG = {"liquid_containing": "liquidContaining", "liquid_only": "liquidOnly",
            "ice_only": "iceOnly"}
PHASE_CATS = CATS[:3]

# '1 Oct. 2014'. All six season months abbreviate to three letters + '.'.
MONTH_ABBR = {1: "Jan.", 2: "Feb.", 3: "Mar.", 4: "Apr.", 5: "May", 6: "Jun.",
              7: "Jul.", 8: "Aug.", 9: "Sep.", 10: "Oct.", 11: "Nov.", 12: "Dec."}


def active_slots(C: dict) -> list[tuple[int, str]]:
    """(index, name) of the slots this run writes: UTQ only if it is in the domain."""
    return [(s, name) for s, name in enumerate(SLOT_NAMES) if s != I_UTQ or C["has_site"]]


def season_label(y: int) -> str:
    """2014 -> '2014/15'."""
    return f"{y}/{(y + 1) % 100:02d}"


# ----------------------------------------------------------------------------
# Supercooled-filter bookkeeping (only used when the filter is on)
# ----------------------------------------------------------------------------
# Groups of the fractions table: the UTQ cell, the five classes, every cell.
TALLY_GROUP_ORDER = ["UTQ", *SLOT_CLASS, "AllCells"]


def supercooled_tally_groups(season_of_hour: np.ndarray, classes: np.ndarray,
                             site_mask: np.ndarray, has_site: bool,
                             valid: np.ndarray) -> dict:
    """The ``tally=`` argument of SupercooledFilter.apply for one block.

    ``classes`` (t, lat, lon) surface-class codes; ``site_mask`` (lat, lon) the
    UTQ cell; ``valid`` (t, lat, lon) the denominator. Shared with
    make_era5_hourly_values_csvs.py so both products tally identical groups.
    """
    groups = {name: classes == CLASS_CODES[cls] for name, cls in SLOT_CLASS.items()}
    groups["AllCells"] = np.ones(classes.shape, dtype=bool)
    if has_site:
        groups = {"UTQ": np.broadcast_to(site_mask, classes.shape), **groups}
    return {"season": season_of_hour, "groups": groups, "valid": valid}


def write_supercooled_fractions(C: dict, out_dir: Path) -> Path:
    """ERA5_supercooledFilter_fractions_<span>.csv: what the filter kept and dropped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"ERA5_supercooledFilter_fractions_{ov.span_tag(C['seasons'])}.csv"
    C["supercooled_fractions"].to_csv(path, index=False, float_format="%.6f")
    return path


# ----------------------------------------------------------------------------
# The streaming pass
# ----------------------------------------------------------------------------
def count_cell_hours(args: argparse.Namespace) -> dict:
    """Counts of cell-hours per (day, slot, category) over the whole domain.

    Returns ``counts`` shaped ``(n_day, n_slot, n_cat)`` (int64) with the day
    axis described by ``dates`` (datetime64[D], UTC calendar days),
    ``day_season`` (season start year) and ``day_month`` (calendar month).
    """
    region_dir = resolve_region_dir(args)
    ds = load_seb_data(args.region, None, None, region_dir.parent)

    # Land fraction on the archive's grid; time-invariant.
    lsm = align_lsm_to_grid(
        load_land_sea_mask(args.region,
                           lwph.resolve_data_root(args.storage, args.data_root),
                           args.mask_grid),
        ds,
    )

    # Season bookkeeping from the time axis only (same as the figures).
    layout = season_layout(ds, args)
    keep_idx, used, _label = select_seasons(layout, args)
    s_idx, in_window = layout["s_idx"], layout["in_window"]
    wanted = np.zeros(len(layout["seasons"]), dtype=bool)
    wanted[keep_idx] = True
    use_step = in_window & (s_idx >= 0) & wanted[np.clip(s_idx, 0, None)]

    # Day axis: every UTC calendar date holding at least one kept hour.
    times = np.asarray(ds["valid_time"].values)
    step_date = times.astype("datetime64[D]")
    dates, day_of_kept = np.unique(step_date[use_step], return_inverse=True)
    day_of_step = np.full(times.size, -1, dtype=np.intp)
    day_of_step[use_step] = day_of_kept
    season_years = np.asarray(layout["seasons"])
    # Season of each day from any of its hours (a day never straddles two).
    day_season = np.zeros(dates.size, dtype=int)
    day_season[day_of_kept] = season_years[s_idx[use_step]]

    site_mask, site_lat, site_lon = site_cell_mask(ds)
    has_site = site_in_grid(ds)
    if not has_site:
        print(f"  note: {args.region!r} does not contain the ARM site; no UTQ tables will "
              f"be written (the nearest edge cell is NOT used in its place)", flush=True)
    n_day, n_slot, n_cat = dates.size, len(SLOT_NAMES), len(CATS)
    counts = np.zeros((n_day, n_slot, n_cat), dtype=np.int64)
    # The same counts PER HOUR, for per-time-step normalisations (the number
    # of cells in an ocean class changes every hour). int32 is ample: one hour
    # holds at most 1440 x 721 cells, the whole globe. ~6 MB for eleven seasons.
    n_kept = int(use_step.sum())
    hourly = np.zeros((n_kept, n_slot, n_cat), dtype=np.int32)
    kept_idx_of_step = np.cumsum(use_step) - 1        # step -> row of `hourly`
    # The same table with each cell-hour counted as cos(latitude), the area of a
    # cell on a regular lat/lon grid up to a constant. Only built when asked for.
    # hourly stays a plain count in both modes, so N(t) > 0 still says whether the
    # class existed, and the count tables are unchanged.
    area_weighted = args.cell_weighting == "area"
    cell_weight = area_weights_2d(ds["latitude"].values, ds.sizes["longitude"])  # (lat, lon)
    hourly_w = np.zeros(hourly.shape) if area_weighted else None
    site_weight = float(cell_weight[site_mask][0])
    hour_time = times[use_step]
    n_unclassified = 0

    # Output slot of each module class code. Unclassified cells go to a
    # scratch slot (index n_slot) that is dropped after the bincount.
    slot_of_code = np.empty(len(CLASS_ORDER), dtype=np.intp)
    for slot_name, cls in SLOT_CLASS.items():
        slot_of_code[CLASS_CODES[cls]] = SLOT_NAMES.index(slot_name)
    SCRATCH = n_slot                                   # unclassified

    read_vars = ["tcc", args.liquid_var, "tciw", "tp", "siconc"]
    # Supercooled-only (ov_config SUPERCOOLED_ONLY): liquid containing and
    # liquid only keep only cloud temperature < 0 C. sp clips the lowest
    # pressure level at the ground in the cloud-temperature integral.
    flt = SupercooledFilter(args, ds) if getattr(args, "supercooled_only", False) else None
    if flt is not None:
        read_vars += ["sp", "t2m"]      # t2m: the surface fallback (cloud_temp_filter rule 2)
    # Ice only: scene_definitions (the default is Figure 7's kept & IWP/CWP >= 0.90).
    # With the adjacent-hour rule on, AdjacentHour supplies each block's outside
    # neighbours, so the counts are those of the whole-record rule.
    adjacent = AdjacentHour(ds, use_step, args) if scene_defs(args).ice_adjacent_hour else None
    print(f"  Streaming {int(use_step.sum()):,} hours x "
          f"{ds.sizes['latitude']} x {ds.sizes['longitude']} cells ...", flush=True)
    for i0, block in iter_time_blocks(ds, read_vars, args.block_hours,
                                      keep_mask=use_step):
        sl = slice(i0, i0 + block.sizes["valid_time"])
        keep = use_step[sl]
        if not keep.any():
            continue
        day = day_of_step[sl][keep]                              # (t,)
        rows = kept_idx_of_step[sl][keep]                        # (t,) rows of hourly
        n_t = rows.size

        # --- surface class of every cell-hour ------------------------------
        classes = classify_cells(lsm, block["siconc"].values, args.lsm_tol,
                                 args.open_ocean_max_siconc,
                                 args.sea_ice_min_siconc,
                                 args.land_max_siconc)[keep]     # (t, lat, lon)
        n_unclassified += int((classes == UNCLASSIFIED).sum())
        slot = np.where(classes == UNCLASSIFIED, SCRATCH,
                        slot_of_code[np.clip(classes, 0, None)])

        # --- the filters and the phase, exactly as the netCDF script -------
        tcc = block["tcc"].values[keep]                          # 0-1
        lwp_g_m2 = block[args.liquid_var].values[keep] * 1000.0  # kg -> g m-2
        iwp_g_m2 = block["tciw"].values[keep] * 1000.0
        rate_mm_hr = block["tp"].values[keep] * 1000.0           # m h-1 -> mm h-1
        valid = np.isfinite(tcc) & np.isfinite(lwp_g_m2) & np.isfinite(iwp_g_m2)
        f = fraction_phase_masks(lwp_g_m2, iwp_g_m2,
                                 args.liquid_fraction_min, args.ice_fraction_min,
                                 args.min_lwp, args.min_iwp)
        raining = np.isfinite(rate_mm_hr) & (rate_mm_hr >= args.precip_rate_max)
        kept = (valid & (tcc >= args.min_cloud_fraction)
                & (f["cwp_g"] > 0.0) & ~raining)
        masks = {
            "liquid_containing": kept & (f["liquid"] | f["mixed"]),
            "liquid_only": kept & f["liquid"],
            "ice_only": ice_only_candidate(args, tcc, lwp_g_m2, iwp_g_m2, rate_mm_hr),
            "all_valid": valid,
            "overcast_no_condensate": (valid & (tcc >= args.min_cloud_fraction)
                                       & (f["cwp_g"] == 0.0) & ~raining),
        }
        if adjacent is not None:
            masks["ice_only"] = adjacent.apply(i0, keep, masks["ice_only"])
        if flt is not None:
            # In place on masks["liquid_containing"] and masks["liquid_only"];
            # every table below (counts, per-cell, precip, cumulative) then
            # holds supercooled liquid-containing clouds only.
            flt.apply(times[sl][keep], block["sp"].values[keep], block["t2m"].values[keep],
                      masks, tally=supercooled_tally_groups(
                          season_years[s_idx[sl][keep]], classes, site_mask, has_site, valid))

        # --- accumulate: one bincount per category over (day, slot) --------
        # Flat index day * (n_slot + 1) + slot over every cell-hour.
        flat = (day[:, None, None] * (n_slot + 1) + slot).ravel()
        for ci, cat in enumerate(CATS):
            m = masks[cat]
            c = np.bincount(flat[m.ravel()], minlength=n_day * (n_slot + 1))
            counts[:, :, ci] += c.reshape(n_day, n_slot + 1)[:, :n_slot]
            # UTQ: the one site cell, added on top of its class slot.
            if has_site:
                counts[:, I_UTQ, ci] += np.bincount(
                    day[m[:, site_mask][:, 0]], minlength=n_day)
            # Per hour: the same bincount with the hour, not the day, as the
            # leading index.
            flat_h = (np.arange(n_t)[:, None, None] * (n_slot + 1) + slot).ravel()
            ch = np.bincount(flat_h[m.ravel()], minlength=n_t * (n_slot + 1))
            hourly[rows, :, ci] = ch.reshape(n_t, n_slot + 1)[:, :n_slot]
            if area_weighted:
                w_flat = np.broadcast_to(cell_weight, m.shape).ravel()   # (t * lat * lon,)
                chw = np.bincount(flat_h[m.ravel()], weights=w_flat[m.ravel()],
                                  minlength=n_t * (n_slot + 1))
                hourly_w[rows, :, ci] = chw.reshape(n_t, n_slot + 1)[:, :n_slot]
            if has_site:
                hourly[rows, I_UTQ, ci] = m[:, site_mask][:, 0]
                if area_weighted:
                    hourly_w[rows, I_UTQ, ci] = m[:, site_mask][:, 0] * site_weight

    if n_unclassified:
        print(f"  !! {n_unclassified:,} unclassified cell-hours (not in any class)")
    if flt is not None:
        print(flt.report())
    months = dates.astype("datetime64[M]").astype(int) % 12 + 1
    # The daily table must be exactly the hourly one summed by day.
    hour_day = day_of_step[use_step]
    daily_from_hourly = np.zeros_like(counts)
    np.add.at(daily_from_hourly, hour_day, hourly.astype(np.int64))
    if not np.array_equal(daily_from_hourly, counts):
        raise AssertionError("hourly counts do not sum to the daily counts")
    return {"counts": counts, "hourly": hourly, "hourly_w": hourly_w,
            "cell_weighting": args.cell_weighting, "hour_day": hour_day,
            "hour_time": hour_time,
            "dates": dates, "day_season": day_season,
            "day_month": months, "seasons": list(used),
            "keep_idx": list(keep_idx), "n_unclassified": n_unclassified,
            "site_lat": site_lat, "site_lon": site_lon, "has_site": has_site,
            "grid": (ds.sizes["latitude"], ds.sizes["longitude"]),
            "supercooled": flt.summary() if flt is not None else None,
            "scenes": scene_defs(args),
            "supercooled_fractions": (flt.fractions_table(TALLY_GROUP_ORDER)
                                      if flt is not None else None)}


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
SEASON_MONTHS = (10, 11, 12, 1, 2, 3)


def per_season(C: dict, slot: int, cats=PHASE_CATS) -> pd.DataFrame:
    """Rows = seasons, columns = categories."""
    rows = []
    for y in C["seasons"]:
        d = C["day_season"] == y
        rows.append([season_label(y)]
                    + [int(C["counts"][d, slot, CATS.index(c)].sum()) for c in cats])
    return pd.DataFrame(rows, columns=["season", *cats])


def per_month(C: dict, slot: int, cat: str) -> pd.DataFrame:
    """Rows = Oct..Mar, columns = seasons."""
    ci = CATS.index(cat)
    data = {"month": [MONTH_ABBR[m].rstrip(".") for m in SEASON_MONTHS]}
    for y in C["seasons"]:
        d_s = C["day_season"] == y
        data[season_label(y)] = [
            int(C["counts"][d_s & (C["day_month"] == m), slot, ci].sum())
            for m in SEASON_MONTHS]
    return pd.DataFrame(data)


def per_day(C: dict, slot: int, cats=PHASE_CATS) -> pd.DataFrame:
    """Rows = every day of the record, first column the date."""
    dt = pd.to_datetime(C["dates"])
    labels = [f"{d.day} {MONTH_ABBR[d.month]} {d.year}" for d in dt]
    out = pd.DataFrame({"date": labels})
    for c in cats:
        out[c] = C["counts"][:, slot, CATS.index(c)]
    return out


def write_all(C: dict, out_dir: Path) -> list[Path]:
    """Every CSV, the normalization tables and nothing else."""
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_dir = out_dir / "normalization"
    norm_dir.mkdir(exist_ok=True)
    span = ov.span_tag(C["seasons"])                        # 2014_2025
    written = []

    def save(df: pd.DataFrame, path: Path) -> None:
        df.to_csv(path, index=False)
        written.append(path)

    for s, name in active_slots(C):
        save(per_season(C, s), out_dir / f"ERA5_totalHours_perSeason_{span}_{name}.csv")
        for cat in PHASE_CATS:
            save(per_month(C, s, cat),
                 out_dir / f"ERA5_totalHours_perMonth_{span}_{FILE_TAG[cat]}_{name}.csv")
        save(per_day(C, s), out_dir / f"ERA5_totalHours_perDay_{span}_{name}.csv")

    # Denominators: all valid cell-hours of each slot, one column per slot.
    ai = CATS.index("all_valid")
    season_tbl = pd.DataFrame({"season": [season_label(y) for y in C["seasons"]]})
    for s, name in active_slots(C):
        season_tbl[name] = [int(C["counts"][C["day_season"] == y, s, ai].sum())
                            for y in C["seasons"]]
    save(season_tbl, norm_dir / f"ERA5_allValidCellHours_perSeason_{span}.csv")
    for s, name in active_slots(C):
        save(per_month(C, s, "all_valid"),
             norm_dir / f"ERA5_allValidCellHours_perMonth_{span}_{name}.csv")
    day_tbl = per_day(C, I_UTQ, cats=())
    for s, name in active_slots(C):
        day_tbl[name] = C["counts"][:, s, ai]
    save(day_tbl, norm_dir / f"ERA5_allValidCellHours_perDay_{span}.csv")
    return written


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------
def self_checks(C: dict) -> None:
    """Internal consistency that must hold whatever the data."""
    k = C["counts"]
    lc, lo, io, av = (k[..., CATS.index(c)] for c in CATS[:4])
    assert (lo <= lc).all(), "liquid only exceeds liquid containing"
    assert ((lc + io) <= av).all(), "phases exceed the valid cell-hours"
    # UTQ is one cell: at most 24 h per day of anything.
    assert (av[:, I_UTQ] <= 24).all(), "more than 24 h in a UTQ day"
    # The five classes cannot hold more cell-hours than the grid has.
    n_lat, n_lon = C["grid"]
    # Hours from the UTQ cell when there is one, which also excludes any hour
    # it has missing data; otherwise from the time axis.
    n_hours = int(av[:, I_UTQ].sum()) if C["has_site"] else C["hour_time"].size
    cap = n_lat * n_lon * n_hours
    assert int(av[:, 1:].sum()) + C["n_unclassified"] <= cap
    print(f"  checks OK: {int(av[:, 1:].sum()):,} valid classified cell-hours of "
          f"{cap:,} ({n_lat}x{n_lon} cells x {n_hours:,} h); "
          f"{C['n_unclassified']:,} unclassified")


def verify_against_module(C: dict, args: argparse.Namespace) -> None:
    """Every monthly entry against ``lwph.prepare(cell_weighting='uniform')``.

    With uniform weights the module's ``w_phase_month[season, month, class,
    phase]`` and ``w_valid_month`` are plain cell-hour counts of the same
    filtered population, so they must equal these tables exactly. Its ice
    phase is ``ice``; the overcast-but-empty hours it calls ``none`` are not
    part of ice only here and are not compared.
    """
    print("\n  --verify: lwph.prepare with cell_weighting='uniform' ...")
    args_u = argparse.Namespace(**{**vars(args), "cell_weighting": "uniform"})
    A = lwph.prepare(args=args_u)
    sec = A.sec
    months_mod = list(sec["months"])                    # calendar months, Oct..Mar
    P = {p: i for i, p in enumerate(lwph.PHASE_ORDER_ACC)}
    slot_code = {"UTQ": sec["site_code"]}
    slot_code.update({n: CLASS_CODES[c] for n, c in SLOT_CLASS.items()})

    worst = 0
    for s, name in active_slots(C):
        code = slot_code[name]
        for si_k, (y, si_mod) in enumerate(zip(C["seasons"], C["keep_idx"])):
            for m in SEASON_MONTHS:
                mi = months_mod.index(m)
                sel = (C["day_season"] == y) & (C["day_month"] == m)
                mine = {c: int(C["counts"][sel, s, CATS.index(c)].sum())
                        for c in CATS[:4]}
                ph = sec["w_phase_month"][si_mod, mi, code]
                ref = {
                    "liquid_containing": ph[P["liquid"]] + ph[P["mixed"]],
                    "liquid_only": ph[P["liquid"]],
                    "ice_only": ph[P["ice"]],
                    "all_valid": sec["w_valid_month"][si_mod, mi, code],
                }
                for c in CATS[:4]:
                    worst = max(worst, abs(mine[c] - int(round(ref[c]))))
    print(f"  max |CSV - module| over every class, season, month, category = {worst}")
    if worst != 0:
        raise AssertionError("the CSV counts do not reproduce the module's counts")
    print("  IDENTICAL")


# ----------------------------------------------------------------------------
# Plot colours, for the readME
# ----------------------------------------------------------------------------
# The fig-1 observed-mean line's halo opacity as drawn in the talk:
# ocean_visions_figures.ipynb calls fig_era5_vs_obs_simple_forOV(...,
# halo_alpha=0.7); the module default (lwph.DEFAULT_HALO_ALPHA) is 0.5.
HALO_ALPHA_OV = 0.7


def plot_color_rows() -> list[tuple[str, list[tuple[str, str, str]]]]:
    """(group title, [(label, matplotlib colour spec, note), ...]).

    Every colour is read from the constant the figures themselves use, so the
    readME cannot drift from the plots. Imported here rather than at the top
    because cloud_spatial_extent / cloud_level_wind are only needed for this.
    """
    import cloud_level_wind as clw
    import cloud_spatial_extent as cse
    import plot_surface_class_timeseries as sct
    from cloud_classification import PHASE_COLORS
    from surface_classification import CLASS_COLORS, CLASS_LABELS

    return [
        ("Cloud phase -- figures 1 and 2", [
            ("liquid containing", lwph.GENIE_LIQUID_COLOR,
             "fig 1 red bars; fig 2 ERA5 boxes (solid fill)"),
            ("ice only", lwph.GENIE_ICE_COLOR, "fig 1 blue bars"),
            ("ARM observed mean (fig 1)", lwph.GENIE_LIQUID_COLOR,
             "dashed line, drawn on the halo below"),
            ("  halo under the ARM line", lwph.DEFAULT_HALO_COLOR,
             f"opacity (alpha) {HALO_ALPHA_OV:g}"),
            ("ARM observations (fig 2)", lwph.GENIE_LIQUID_COLOR,
             "dotted box outline, white fill"),
        ]),
        ("Cloud phase -- working figures only (not in the talk)", [
            ("liquid only", PHASE_COLORS["liquid"],
             "SAME colour as OpenOcean below -- pick another if both appear"),
            ("mixed phase", PHASE_COLORS["mixed"], ""),
        ]),
        ("Surface classes -- plot_surface_class_timeseries.ipynb and the talk", [
            *[(tag, CLASS_COLORS[k], f"labelled '{CLASS_LABELS[k]}' in the figures")
              for tag, k in SLOT_CLASS.items()],
            ("ARM site (that notebook)", sct.SITE_COLOR, "dashed line"),
        ]),
        ("Figure 4", [
            ("ARM cell / cloud duration", cse.SITE_COLOR,
             "duration histogram and its axis"),
            ("cloud-level wind speed", clw.CLOUD_WIND_COLOR,
             "wind histogram and its axis"),
        ]),
    ]


def plot_colors_text() -> str:
    """The colour table as fixed-width text: RGB 0-255, RGB 0-1, hex."""
    lines = []
    head = (f"  {'element':<30s} {'RGB (0-255)':<15s} {'RGB (0-1)':<22s} "
            f"{'hex':<8s} {'matplotlib':<10s} note")
    for title, rows in plot_color_rows():
        lines += ["", f"{title}:", head, "  " + "-" * (len(head) + 10)]
        for label, spec, note in rows:
            r, g, b = to_rgb(spec)                         # floats on [0, 1]
            r255 = f"({round(255 * r)}, {round(255 * g)}, {round(255 * b)})"
            r01 = f"({r:.3f}, {g:.3f}, {b:.3f})"
            lines.append(f"  {label:<30s} {r255:<15s} {r01:<22s} "
                         f"{to_hex(spec):<8s} {str(spec):<10s} {note}".rstrip())
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# readME
# ----------------------------------------------------------------------------
def write_readme(C: dict, args: argparse.Namespace, out_dir: Path, run: ov.RunConfig) -> Path:
    s0, s1 = C["seasons"][0], C["seasons"][-1]
    span = ov.span_tag(C["seasons"])
    has_site = C["has_site"]
    n_slots = len(active_slots(C))
    class_names = " | ".join(name for _s, name in active_slots(C))
    # The words that depend on the domain. Each first branch is the wording of
    # the original Barrow readME, so that record's file does not change.
    is_barrow = run.domain.name == "barrow"
    title_domain = "THE BARROW DOMAIN" if is_barrow else f"THE {run.domain.name} DOMAIN"
    title = (f"ERA5 CLOUD CELL-HOUR COUNTS, UTQIAGVIK AND {title_domain}" if has_site
             else f"ERA5 CLOUD CELL-HOUR COUNTS, {title_domain}")
    site_text = (f"""UTQ is the single ERA5 cell nearest the DOE ARM North Slope of Alaska central
facility (71.323 N, 156.609 W); its centre is {C['site_lat']:.2f} N,
{abs(C['site_lon']):.2f} W.""" if has_site else
                 """This domain does not contain the DOE ARM North Slope of Alaska central
facility (71.323 N, 156.609 W), so there are no UTQ tables here.""")
    utq_class_text = ("""The UTQ
cell is also counted within its own class (Land or Coastal) in the class
tables; it is not a separate area.""" if has_site else "")
    utq_units_text = ("For UTQ (one cell) this is simply hours. " if has_site else "")
    weight_text = ("""notebook's domain figures use cos(latitude)-weighted fractions, which differ
slightly from these unweighted ones because pack ice lies further north."""
                   if is_barrow else
                   """notebook's domain figures use cos(latitude)-weighted fractions. A grid cell
near the pole covers far less area than one further south, so over a domain
with a wide latitude range these unweighted values can differ from area-weighted
ones by more than they do over the 70-80 N Barrow strip.""")
    k = C["counts"]
    utq_tot = {c: int(k[:, I_UTQ, CATS.index(c)].sum()) for c in CATS}
    # The ARM season-months figure 2 drops: Genie's flagged list plus the
    # month her precipitation-filtered monthly file leaves blank (Dec 2018),
    # i.e. the union used with MONTHLY_OBS_SOURCE = "noprecip".
    dropped = sorted(set(lwph.GENIE_EXCLUDED_MONTHS) | {(2018, 12)})
    dropped_txt = ", ".join(f"{MONTH_ABBR[m]} {y}" for y, m in dropped)
    source_wrapped = ("the Copernicus Climate Data\nStore" if run.storage in ("local", "external")
                      else run.source_text())
    if has_site:
        figures_text = f"""UTQ totals over all {len(C['seasons'])} seasons: {utq_tot['liquid_containing']:,} h liquid containing,
{utq_tot['liquid_only']:,} h liquid only, {utq_tot['ice_only']:,} h ice only.

Figure 1 (hours per season, UTQ): the red bars are the liquid_containing
column of the UTQ per-season file. The blue ice-only bars additionally
include the few cloudy, non-precipitating hours with NO cloud water above
the floors ({utq_tot['overcast_no_condensate']} hours over all seasons), which these tables leave out.

Figure 2 (monthly box plots, UTQ): ERA5 boxes are built from the UTQ
liquidContaining monthly table (one value per season per month). The figure
omits the {len(dropped)} season-months for which the ARM record is incomplete
({dropped_txt}) from both ERA5 and the observations; these tables include
every month.

Figure 4 (cloud duration / hours per day, UTQ): the daily-mode histogram is
the distribution of the liquid_containing column of the UTQ per-day file.

The thresholds are the same for the class tables; the class tables are not
shown in figures 1, 2 or 4."""
    else:
        figures_text = """Figures 1, 2 and 4 of the research update use the ARM cell, which is outside
this domain. The thresholds here are the same as theirs."""
    # Only when the filter is on, so an unfiltered readME (the Barrow
    # baseline included) is word for word what it was.
    supercooled_text = ("" if C.get("supercooled") is None else
                        "\n\nWith the supercooled filter on, the dropped liquid-containing cell-hours are\n"
                        "in neither category, so that sentence no longer holds.\n\n"
                        + readme_note(C["supercooled"]).rstrip("\n")
                        + "\n\n" + FRACTIONS_README.rstrip("\n"))
    # Changed clear-sky / ice-only definitions: stated only when changed, so a
    # default readME is word for word what it was. It overrides the ice-only
    # wording elsewhere in the file, and covers the class_normalized,
    # precipitation and cumulative readMEs, which refer back to this one.
    if not C["scenes"].is_default():
        supercooled_text += "\n\n" + C["scenes"].readme_note().rstrip("\n")
    text = f"""{title}
=============================================================

Andrew Buggee, Scripps Institution of Oceanography, UC San Diego
Generated {datetime.now(timezone.utc):%Y-%m-%d} by make_era5_hour_count_csvs.py (repo {git_describe()})

These tables are the ERA5 statistics behind figures 1, 2 and 4 of the Ocean
Visions research update (28 Sept. 2026), extended to the five surface classes
of the surrounding domain.


1. DATA
-------
ERA5 hourly data on single levels (Hersbach et al. 2020, Q. J. R. Meteorol.
Soc., doi:10.1002/qj.3803), 0.25 deg grid, from {source_wrapped}. Domain: {C['grid'][0]} x {C['grid'][1]} cells, {run.domain.describe()}.
Fields used: total cloud cover (tcc), total column cloud liquid water (tclw),
total column cloud ice water (tciw), total precipitation (tp), sea ice area
fraction (siconc), and the ERA5 land-sea mask (lsm).

{site_text}

Time: hourly, UTC. A "day" is a UTC calendar day.


2. WHICH HOURS ARE COUNTED
--------------------------
Every cell-hour is tested independently. It is counted when ALL hold:

  a. Season window   1 Oct - 31 Mar (inclusive), seasons {season_label(s0)} through
                     {season_label(s1)} ({len(C['seasons'])} seasons).
  b. Cloudy          tcc >= {args.min_cloud_fraction:g}.
  c. Cloud water     LWP = 1000*tclw and IWP = 1000*tciw (g m-2). Each path
                     at or below its floor ({args.min_lwp:g} g m-2 for liquid,
                     {args.min_iwp:g} g m-2 for ice) is set to zero, and the
                     hour must keep a condensed water path CWP = LWP + IWP > 0.
  d. No precipitation  tp < {args.precip_rate_max:g} mm hr-1 (tp is the
                     accumulation over the hour ending at the time stamp).

Each counted hour is then labelled by the share of CWP that is liquid or ice
(using the floored paths):

  liquid containing  IWP/CWP <  {args.ice_fraction_min:.2f}   (liquid only + mixed phase)
  liquid only        LWP/CWP >= {args.liquid_fraction_min:.2f}   (a subset of liquid containing)
  ice only           IWP/CWP >= {args.ice_fraction_min:.2f}

Liquid containing and ice only together make up every counted hour; mixed
phase = liquid containing - liquid only.{supercooled_text}


3. SURFACE CLASSES
------------------
Each cell is classified EVERY HOUR, from the static land fraction and that
hour's sea ice concentration:

  Land            lsm >= {1 - args.lsm_tol:g} (and siconc undefined or < {args.land_max_siconc:g})
  Coastal         {args.lsm_tol:g} < lsm < {1 - args.lsm_tol:g} (mixed land/sea cells)
  OpenOcean       lsm <= {args.lsm_tol:g} and siconc < {args.open_ocean_max_siconc:g}
  MarginalSeaIce  lsm <= {args.lsm_tol:g} and {args.open_ocean_max_siconc:g} <= siconc <= {args.sea_ice_min_siconc:g}
  PackIce         lsm <= {args.lsm_tol:g} and siconc > {args.sea_ice_min_siconc:g}

So a cell can move between the three ocean classes as the ice edge moves, and
the number of cells in each ocean class changes from hour to hour. {utq_class_text}


4. UNITS: CELL-HOURS (PLAIN COUNTS)
-----------------------------------
Every entry is the number of (grid cell, hour) pairs meeting the criteria.
{utq_units_text}For a surface class it is summed
over every cell that belonged to the class in that hour: no area weighting,
no averaging over cells, no rescaling for missing data (there are no gaps in
the archive over these seasons).

A class total therefore grows with the size of the class. To compare classes,
divide by the class's total valid cell-hours in the same period, given in
normalization/ (same rows and layout; "all valid" = every cell-hour of the
class with finite tcc, tclw and tciw, before filters b-d). That gives the
unweighted fraction of the class's area-time in each state. Note that the
{weight_text}


5. FILES
--------
Per season ({n_slots} files), rows = seasons, columns = liquid_containing,
liquid_only, ice_only:
    ERA5_totalHours_perSeason_{span}_<CLASS>.csv

Per month ({n_slots * 3} files), rows = Oct ... Mar, columns = seasons
{season_label(s0)} ... {season_label(s1)}; one file per cloud type:
    ERA5_totalHours_perMonth_{span}_<TYPE>_<CLASS>.csv
    <TYPE> = liquidContaining | liquidOnly | iceOnly

Per day ({n_slots} files), one row per day of the record
({C['dates'].size} days, days with no cloud included as 0), columns = date
('1 Oct. 2014'), liquid_containing, liquid_only, ice_only:
    ERA5_totalHours_perDay_{span}_<CLASS>.csv

<CLASS> = {class_names}

normalization/ : all valid cell-hours per class, per season (one file,
one column per class), per month (one file per class, same layout as the
monthly tables) and per day (one file, one column per class).

The monthly and seasonal tables are sums of the daily ones.


6. RELATION TO THE FIGURES
--------------------------
{figures_text}


7. PLOT COLORS
--------------
The colours used in the Ocean Visions figures and the surface-class figures,
so plots made from these tables can match. RGB is given on both the 0-255
and 0-1 scales; "matplotlib" is the colour as written in the plotting code
(a name, a hex string, or a grey level between 0 and 1).
{plot_colors_text()}
"""
    path = out_dir / "readME.txt"
    path.write_text(text)
    return path


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", type=Path, default=None,
                   help=f"output directory (default {OUT_PRODUCT}/, placed by ov_config)")
    p.add_argument("--verify", action="store_true",
                   help="also require exact agreement with lwph.prepare (~4 min more)")
    ov.add_run_args(p)
    opts = p.parse_args(argv)
    run = ov.run_from_args(opts)
    out_dir = opts.out_dir or run.out_dir(OUT_PRODUCT)

    # These tables are plain counts, so the weighted accumulation is not needed.
    args = build_args({**SETTINGS, **run.settings(), "cell_weighting": "uniform"})
    print("=" * 72)
    print("ERA5 cloud cell-hour counts: UTQ + five surface classes")
    print(run.report())
    print("=" * 72)
    C = count_cell_hours(args)
    self_checks(C)
    if opts.verify and not run.scenes_are_default:
        raise SystemExit("--verify compares with lwph.prepare, which uses the Figure 7 "
                         "definitions; rerun without the --clear-*/--ice-* settings to verify")
    if opts.verify and run.supercooled_only:
        raise SystemExit("--verify compares with lwph.prepare, which has no supercooled "
                         "filter; rerun with --supercooled-only off to verify")
    if opts.verify:
        verify_against_module(C, args)

    written = write_all(C, out_dir)
    if C.get("supercooled_fractions") is not None:
        written.append(write_supercooled_fractions(C, out_dir))
    readme = write_readme(C, args, out_dir, run)
    print(f"\n  -> {len(written)} CSV files + {readme.name} in {out_dir}")
    if C["has_site"]:
        print(per_season(C, I_UTQ).to_string(index=False))


if __name__ == "__main__":
    main()
