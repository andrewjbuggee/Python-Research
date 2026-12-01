#!/usr/bin/env python3
"""Write the filtered ERA5 record behind Ocean Visions figures 1, 2 and 4 to netCDF.

WHAT THIS FILE IS
=================
Figures 1, 2 and 4 of ``ocean_visions_figures.ipynb`` compare ERA5 against the
DOE ARM North Slope of Alaska observations at Utqiagvik. All three read the
single ERA5 grid cell that holds the ARM central facility, and all three use
the precipitation-filtered run (``A_precip`` for figures 1-2 -- figure 2 pairs
it with Genie's precipitation-filtered monthly counts, ``MONTHLY_OBS_SOURCE =
"noprecip"`` -- and ``E`` for figure 4, built with the same settings).

This script writes every hour of that cell that survives the figures' filters,
with EVERY variable in the raw single-level archive at that cell, plus the
derived quantities the classification used and a phase label per hour:

    1. season window      1 Oct - 31 Mar, seasons 2014/15 .. 2024/25 (11)
    2. overcast           tcc >= 0.95
    3. condensate         LWP > 0.01 g m-2 or IWP > 0.01 g m-2 (CWP > 0 after
                          each species is floored at its own minimum)
    4. not precipitating  tp < 0.05 mm hr-1

and then, within the kept hours, by the liquid share of the floored cloud
water path, f_liq = LWP / (LWP + IWP):

    liquid containing     IWP/CWP < 0.90    <=>  f_liq >  0.10
    liquid only (subset)  LWP/CWP >= 0.90   <=>  f_liq >= 0.90
    ice only              IWP/CWP >= 0.90   <=>  f_liq <= 0.10

Liquid containing = liquid only + mixed phase; liquid containing and ice only
partition the kept hours exactly.

NOTHING HERE IS RE-DERIVED
==========================
The archive loader, the site-cell picker, the season calendar and the phase
classifier are imported from ``ERA5/surface_energy_budget`` -- the same
functions ``lwph.prepare`` and ``fit_cloud_thresholds.extract_site_series``
call -- and the thresholds are copied from the notebook's settings cell
(``COMMON``, ``PRECIP``, ``ICE_FRACTION_MIN_COMPARISON``). ``--verify``
re-runs the figures' own pipeline and checks, hour by hour, that this file's
liquid-containing and ice-only hours are the figures' hours.

ONE CONVENTION TO KNOW
======================
Figures 1-2 fold the overcast hours that hold NO condensate above the floors
into the ice-only bar, so that liquid + ice sums to the overcast total
(``fit_cloud_thresholds._phase_hit``, ``want="ice"``). Step 3 above excludes
those hours from this file, which is the filter as described for the
collaborator; the script prints how many there were so the bar heights can be
reconciled. Figure 4 (event durations) uses liquid-containing hours only and
is unaffected.

Usage
-----
    python make_era5_utqiagvik_filtered_netcdf.py
    python make_era5_utqiagvik_filtered_netcdf.py --verify      # + exact check, ~10 min
    python make_era5_utqiagvik_filtered_netcdf.py --out /path/to/file.nc
    python make_era5_utqiagvik_filtered_netcdf.py --years 2020-2024

DOMAIN, YEARS AND DATA SOURCE
=============================
Set by ``ov_config.py``: its settings block, the OV_* environment variables, or
``--region`` / ``--box N W S E`` / ``--years`` / ``--storage`` here. On Casper
ERA5 is read in place from GDEX (d633000). Runs other than the local Barrow
2014-2024 record write to their own folder (see ``ov_config.py``).

This file is one grid cell, so the domain only has to contain it; the script
stops if it does not.

INPUTS (command line)
=====================
  This script's own options (python make_era5_utqiagvik_filtered_netcdf.py --help lists them too):
  --out PATH          output netCDF file (default set by ov_config.RunConfig)
  --verify            also run the figures' pipeline and require identical hours
                      (~10 min; only with the default definitions and the filter off)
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
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path

# First, before numpy: on Casper it sets the thread limits and the cache
# location, and it puts the analysis modules on sys.path.
import ov_config as ov

import numpy as np
import xarray as xr


# Paths come from ov_config, which also works on a tree copied without .git.
HERE = ov.HERE
REPO_ROOT = ov.REPO_ROOT

import plot_lwp_histogram_by_surface_class as lwph  # noqa: E402  args, loader
from cloud_classification import fraction_phase_masks  # noqa: E402  phase rule
from scene_definitions import scene_defs  # noqa: E402
from plot_surface_class_timeseries import (  # noqa: E402
    SITE_LAT,          # deg N, ARM NSA central facility
    SITE_LON,          # deg E (negative = W)
    season_layout,     # time step -> (season, day-of-season slot)
    select_seasons,    # which seasons the run keeps
    site_cell_mask,    # nearest ERA5 cell to the facility
    site_in_grid,      # is the facility inside this domain at all?
)
from seb_analysis_common import load_seb_data, resolve_region_dir  # noqa: E402

# open_mfdataset warns about join/compat defaults changing; load_seb_data pins
# both explicitly, so the warning is noise (same filter as the notebook).
warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------------------------------------------------------
# The settings of figures 1, 2 and 4
# ----------------------------------------------------------------------------
# Copied from ocean_visions_figures.ipynb, "Shared settings" cell: COMMON,
# PRECIP and ICE_FRACTION_MIN_COMPARISON (the ARM-cell value, 0.90). Figure 4's
# extent run E uses exactly these too (cse.prepare_extent(**COMMON, **PRECIP,
# ice_fraction_min=ICE_FRACTION_MIN_COMPARISON)). If the notebook changes,
# change these to match -- --verify will fail loudly if they drift apart.
# The domain, years and storage are not here: they come from ov_config.
SETTINGS = dict(
    season_start=(10, 1),             # (month, day), inclusive
    season_end=(3, 31),               # (month, day), inclusive; wraps the year
    phase_mode="fraction",
    liquid_fraction_min=0.90,         # LWP/CWP >= this: liquid only
    ice_fraction_min=0.90,            # IWP/CWP >= this: ice only
    min_lwp=0.01,                     # g m-2; liquid at or below counts as absent
    min_iwp=0.01,                     # g m-2; ice at or below counts as absent
    min_cloud_fraction=0.95,          # overcast gate: tcc >= this
    lsm_tol=0.01,                     # unused at one cell; kept for --verify parity
    no_precip=True,                   # precipitation filter on
    precip_var="rate",                # filter on tp (hourly accumulation)
    precip_rate_max=0.05,             # mm hr-1; an hour AT or above is dropped
)



def default_out(run: ov.RunConfig) -> Path:
    """Beside this script for the baseline record, else in the run's folder."""
    span = ov.span_tag(run.years).replace("_", "-")
    name = f"era5_utqiagvik_OV_figs1-2-4_filtered_{span}.nc"
    return HERE / name if run.is_baseline else run.out_dir("era5_utqiagvik_netcdf") / name


# Integer phase label written per hour. Values are CF flag_values; the
# meanings string below is the matching flag_meanings attribute.
PHASE_LIQUID_ONLY = 1
PHASE_MIXED = 2
PHASE_ICE_ONLY = 3


def build_args(overrides: dict) -> argparse.Namespace:
    """The module's own argument namespace with the figure settings applied.

    Starting from ``lwph.parse_args([])`` means every option this script does
    not name (block size, liquid variable = tclw, ...) takes the same default
    the figures took.
    """
    args = lwph.parse_args([])
    # supercooled_only is ours, not an lwph option (cloud_temp_filter.py reads
    # it), so it is set directly rather than through the unknown-option check.
    overrides = dict(overrides)
    args.supercooled_only = bool(overrides.pop("supercooled_only", False))
    # Clear-sky / ice-only thresholds (scene_definitions.py), also ours; None
    # means the defaults, which reproduce the files made before they existed.
    args.scenes = overrides.pop("scenes", None)
    for k, v in overrides.items():
        if not hasattr(args, k):
            raise TypeError(f"unknown option {k!r}")
        setattr(args, k, v)
    return args


# ----------------------------------------------------------------------------
# Read the ARM cell
# ----------------------------------------------------------------------------
def read_site_cell(args: argparse.Namespace) -> tuple[xr.Dataset, dict]:
    """Every in-window hour of the selected seasons at the ARM grid cell.

    Returns the dataset (all archive variables, dims ``(valid_time,)``) and a
    dict of bookkeeping: the season start year of each hour and the cell
    centre.
    """
    region_dir = resolve_region_dir(args)
    # Opens lazily; nothing is read until .load() below.
    ds = load_seb_data(args.region, None, None, region_dir.parent)
    if not site_in_grid(ds):
        raise SystemExit(f"Domain {args.region!r} does not contain the ARM site at "
                         f"{SITE_LAT:.3f} N, {SITE_LON:.3f} E, so there is no UTQ cell to write.")

    # Season bookkeeping from the time axis alone -- the same objects the
    # figures used, so this file and the figures agree on which hours exist.
    layout = season_layout(ds, args)
    keep_idx, used, _label = select_seasons(layout, args)

    # Hours inside the Oct-Mar window AND in one of the selected seasons.
    # Identical to use_step in fit_cloud_thresholds.extract_site_series.
    s_idx, in_window = layout["s_idx"], layout["in_window"]
    wanted = np.zeros(len(layout["seasons"]), dtype=bool)
    wanted[keep_idx] = True
    use_step = in_window & (s_idx >= 0) & wanted[np.clip(s_idx, 0, None)]

    # Nearest-neighbour ERA5 cell to the ARM facility (exactly one True).
    site_mask, cell_lat_deg, cell_lon_deg = site_cell_mask(ds)
    i_lat, j_lon = (int(v) for v in np.argwhere(site_mask)[0])

    # Read in blocks of hours, then join. The GDEX/S3 reader decodes the WHOLE
    # domain window for every requested hour before it applies the lat/lon
    # point selection, so one .load() of all 48,120 hours materialises
    # (hours x n_lat x n_lon) per variable. On the 9,821-cell Rui-region box
    # that ran a 16 GB job out of memory (job 6556571, qhist Mem 16.00 GB).
    # args.block_hours is the block size ov_config sizes to the domain for the
    # other scripts, so each read here holds at most one such block per
    # variable. The values are identical either way: only the batching changes.
    t_sel = np.flatnonzero(use_step)
    block_h = max(1, int(args.block_hours))
    print(f"  Reading {t_sel.size:,} hours x {len(ds.data_vars)} variables at "
          f"cell ({cell_lat_deg:.2f} N, {cell_lon_deg:.2f} E), "
          f"{block_h} h per read ...", flush=True)
    pieces = [
        ds.isel(latitude=i_lat, longitude=j_lon,
                valid_time=t_sel[start:start + block_h]).load()
        for start in range(0, t_sel.size, block_h)
    ]
    # "minimal"/"override": only variables that have valid_time are joined
    # along it; scalar coordinates (the cell's latitude and longitude) are the
    # same in every piece and are taken from the first.
    cell = xr.concat(pieces, dim="valid_time", data_vars="minimal",
                     coords="minimal", compat="override", join="override")

    # Season START year of each kept hour (2014 = the 2014/15 season).
    season_year = np.asarray(layout["seasons"])[s_idx[t_sel]]
    return cell, {
        "season_year": season_year.astype(np.int32),
        "seasons_used": list(used),
        "cell_lat_deg": cell_lat_deg,
        "cell_lon_deg": cell_lon_deg,
        # For the supercooled filter: the single-level grid and the cell's index.
        "ds": ds,
        "cell_index": (i_lat, j_lon),
    }


# ----------------------------------------------------------------------------
# Classify, exactly as the figures do
# ----------------------------------------------------------------------------
def classify(cell: xr.Dataset, args: argparse.Namespace) -> dict:
    """Per-hour masks and derived paths for the filters and the phase split.

    Mirrors ``fit_cloud_thresholds.extract_site_series`` + ``_phase_hit``:
    LWP and IWP are each floored at their own minimum (a species at or below
    its floor contributes nothing to CWP), then the phase is the floored
    share via ``cloud_classification.fraction_phase_masks``.
    """
    tcc = cell["tcc"].values                             # (time,) 0-1
    lwp_g_m2 = cell[args.liquid_var].values * 1000.0     # kg m-2 -> g m-2
    iwp_g_m2 = cell["tciw"].values * 1000.0              # kg m-2 -> g m-2
    # tp is the accumulation over the hour ENDING at valid_time, in metres of
    # water; 1 m h-1 = 1000 mm h-1.
    precip_rate_mm_hr = cell["tp"].values * 1000.0

    valid = np.isfinite(tcc) & np.isfinite(lwp_g_m2) & np.isfinite(iwp_g_m2)

    # Liquid only / mixed / ice only, plus the floored CWP and liquid share.
    f = fraction_phase_masks(
        lwp_g_m2, iwp_g_m2,
        args.liquid_fraction_min, args.ice_fraction_min,
        args.min_lwp, args.min_iwp,
    )
    has_condensate = valid & (f["cwp_g"] > 0.0)

    # The floored paths, as the classifier saw them.
    with np.errstate(invalid="ignore"):
        lwp_eff_g_m2 = np.where(valid & (lwp_g_m2 > args.min_lwp), lwp_g_m2, 0.0)
        iwp_eff_g_m2 = np.where(valid & (iwp_g_m2 > args.min_iwp), iwp_g_m2, 0.0)

    overcast = valid & (tcc >= args.min_cloud_fraction)
    raining = np.isfinite(precip_rate_mm_hr) & (precip_rate_mm_hr >= args.precip_rate_max)

    keep = overcast & has_condensate & ~raining
    liquid_containing = keep & ~f["ice"]                 # liquid only + mixed
    return {
        "valid": valid,
        "overcast": overcast,
        "raining": raining,
        "has_condensate": has_condensate,
        "keep": keep,
        "liquid_only": keep & f["liquid"],
        "mixed": keep & f["mixed"],
        # Always the Figure 7 ice-only test, even when the run changes the ice-only
        # definition (scene_definitions.py): this file holds only the kept
        # (overcast, dry, cloud-water-bearing) hours, and "phase" must split
        # exactly those into liquid only / mixed / ice only. A looser tcc, a
        # stricter IWP/CWP or the adjacent-hour rule cannot be expressed that way.
        "ice_only": keep & f["ice"],
        "liquid_containing": liquid_containing,
        "lwp_eff_g_m2": lwp_eff_g_m2,
        "iwp_eff_g_m2": iwp_eff_g_m2,
        "cwp_g_m2": f["cwp_g"],
        "liquid_fraction": f["liquid_fraction"],
        "precip_rate_mm_hr": precip_rate_mm_hr,
        # Overcast, dry, but no condensate above the floors: figures 1-2 count
        # these as ice only; this file excludes them.
        "overcast_no_condensate": overcast & ~raining & valid & ~has_condensate,
    }


# ----------------------------------------------------------------------------
# Assemble the output
# ----------------------------------------------------------------------------
def git_describe() -> str:
    """Short commit hash of the repository, with '-dirty' if uncommitted."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "describe", "--always", "--dirty"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def apply_supercooled(cell: xr.Dataset, book: dict, m: dict,
                      args: argparse.Namespace) -> dict:
    """Drop liquid-containing hours whose cloud temperature is not < 0 C, in place.

    Cloud temperature is the liquid-weighted mean of the column at this cell
    (cloud_temp_filter.py). A dropped hour leaves the file entirely: it is not
    a supercooled liquid-containing cloud, and relabelling it ice only would be
    wrong. Ice-only hours are unchanged. Adds ``m["cloud_temp_C"]`` (every
    in-window hour; NaN where not computed) and returns the filter's tallies.
    """
    from cloud_temp_filter import SupercooledFilter

    flt = SupercooledFilter(args, book["ds"], cell=book["cell_index"])
    times = cell["valid_time"].values
    sp_pa = cell["sp"].values.astype(float)[:, None, None]       # (t, 1, 1) Pa
    keys = ("liquid_containing", "liquid_only", "mixed")
    masks = {k: m[k][:, None, None] for k in keys}               # the filter's (t, lat, lon)
    t2m_k = cell["t2m"].values.astype(float)[:, None, None]      # (t, 1, 1) K
    t_C = flt.apply(times, sp_pa, t2m_k, masks, keys=keys)[:, 0, 0]
    warm = m["liquid_containing"] & ~masks["liquid_containing"][:, 0, 0]
    for k in keys:
        m[k] = masks[k][:, 0, 0]
    m["keep"] = m["keep"] & ~warm
    m["cloud_temp_C"] = t_C
    print(flt.report())
    return flt.summary()


def build_output(cell: xr.Dataset, book: dict, m: dict,
                 args: argparse.Namespace) -> xr.Dataset:
    """Kept hours only: every archive variable plus derived fields and labels."""
    k = m["keep"]

    # --- 1. Every raw archive variable, unchanged, at the kept hours. --------
    # Drop the scalar GRIB coordinate 'number' (ensemble member, always 0)
    # and the per-cell lat/lon coords, which are re-attached as scalars below.
    out = cell.isel(valid_time=np.flatnonzero(k))
    out = out.drop_vars([c for c in ("number", "latitude", "longitude")
                         if c in out.coords])
    for v in out.data_vars:
        # Strip on-disk encodings inherited from the source files (chunk
        # shapes for a 3-D grid, packing) so the 1-D output encodes cleanly.
        out[v].encoding = {}
        out[v].attrs["source"] = "ERA5 single levels, unmodified value at the ARM grid cell"

    # --- 2. Season bookkeeping. ---------------------------------------------
    out["season_start_year"] = ("valid_time", book["season_year"][k])
    out["season_start_year"].attrs = {
        "long_name": "start year of the Oct-Mar cold season",
        "comment": "2014 = the 2014/15 season (1 Oct 2014 - 31 Mar 2015)",
        "units": "1",
    }

    # --- 3. Derived quantities the classification used. ---------------------
    derived = {
        "lwp_floored_g_m2": (m["lwp_eff_g_m2"], {
            "long_name": "cloud liquid water path, floored",
            "units": "g m-2",
            "comment": (f"1000 * {args.liquid_var}; set to 0 where <= "
                        f"{args.min_lwp:g} g m-2 (liquid treated as absent)"),
        }),
        "iwp_floored_g_m2": (m["iwp_eff_g_m2"], {
            "long_name": "cloud ice water path, floored",
            "units": "g m-2",
            "comment": f"1000 * tciw; set to 0 where <= {args.min_iwp:g} g m-2",
        }),
        "cwp_g_m2": (m["cwp_g_m2"], {
            "long_name": "total condensed (cloud) water path",
            "units": "g m-2",
            "comment": "lwp_floored_g_m2 + iwp_floored_g_m2",
        }),
        "liquid_fraction": (m["liquid_fraction"], {
            "long_name": "liquid share of the cloud water path, LWP/CWP",
            "units": "1",
            "comment": "from the floored paths; ice share = 1 - liquid_fraction",
        }),
        "precip_rate_mm_hr": (m["precip_rate_mm_hr"], {
            "long_name": "total precipitation rate",
            "units": "mm hr-1",
            "comment": "1000 * tp; tp is the accumulation over the hour ending at valid_time",
        }),
    }
    if "cloud_temp_C" in m:
        derived["cloud_temperature_liquid_C"] = (m["cloud_temp_C"], {
            "long_name": "liquid-water-path-weighted mean cloud temperature",
            "units": "degC",
            "comment": ("sum_l(clwc_l dp_l T_l) / sum_l(clwc_l dp_l) over the ERA5 pressure "
                        "levels (dp_l clipped at the surface); computed for hours with "
                        "liquid-containing cloud; NaN otherwise, and NaN where the liquid "
                        "lies below the lowest pressure level (1000 hPa). Liquid-containing "
                        "hours are kept where it is < 0 degC or, where it is NaN, where "
                        "both t2m and the lowest above-ground pressure level are < 0 degC"),
        })
    for name, (arr, attrs) in derived.items():
        out[name] = ("valid_time", np.asarray(arr[k], dtype=np.float32))
        out[name].attrs = attrs

    # --- 4. Phase labels. ---------------------------------------------------
    phase = np.zeros(k.sum(), dtype=np.int8)
    phase[m["liquid_only"][k]] = PHASE_LIQUID_ONLY
    phase[m["mixed"][k]] = PHASE_MIXED
    phase[m["ice_only"][k]] = PHASE_ICE_ONLY
    if (phase == 0).any():
        raise AssertionError("a kept hour fell in no phase category")
    out["phase"] = ("valid_time", phase)
    out["phase"].attrs = {
        "long_name": "cloud phase from the liquid share of the cloud water path",
        "flag_values": np.array([PHASE_LIQUID_ONLY, PHASE_MIXED, PHASE_ICE_ONLY],
                                dtype=np.int8),
        "flag_meanings": "liquid_only mixed_phase ice_only",
        "comment": (f"liquid_only: LWP/CWP >= {args.liquid_fraction_min:g}; "
                    f"ice_only: IWP/CWP >= {args.ice_fraction_min:g}; "
                    f"mixed_phase: everything between. "
                    f"Liquid containing = liquid_only OR mixed_phase."),
    }
    # Convenience booleans (stored as int8 0/1; netCDF has no bool type).
    for name, mask, desc in (
        ("is_liquid_containing", m["liquid_containing"],
         f"liquid containing: IWP/CWP < {args.ice_fraction_min:g} "
         f"(liquid only + mixed phase); the red bars/boxes of figures 1-2 and "
         f"the events of figure 4"),
        ("is_liquid_only", m["liquid_only"],
         f"liquid only: LWP/CWP >= {args.liquid_fraction_min:g}; a subset of "
         f"liquid containing"),
        ("is_ice_only", m["ice_only"],
         f"ice only: IWP/CWP >= {args.ice_fraction_min:g}; the blue bars of "
         f"figure 1"),
    ):
        out[name] = ("valid_time", mask[k].astype(np.int8))
        out[name].attrs = {"long_name": desc, "flag_values": np.array([0, 1], dtype=np.int8),
                           "flag_meanings": "false true"}

    # --- 5. Where this cell is. ---------------------------------------------
    out = out.assign_coords(
        latitude=np.float32(book["cell_lat_deg"]),
        longitude=np.float32(book["cell_lon_deg"]),
    )
    out["latitude"].attrs = {"units": "degrees_north",
                             "long_name": "latitude of the ERA5 grid-cell centre"}
    out["longitude"].attrs = {"units": "degrees_east",
                              "long_name": "longitude of the ERA5 grid-cell centre"}
    out["valid_time"].attrs.update({
        "long_name": "ERA5 valid time (UTC)",
        "comment": ("instantaneous fields are at valid_time; tp and the "
                    "time-mean fluxes (ms*) are over the hour ending at valid_time"),
    })

    # --- 6. Provenance and the exact filter, in the global attributes. ------
    s0, s1 = book["seasons_used"][0], book["seasons_used"][-1]
    out.attrs = {
        "title": "ERA5 hourly single-level data at the ERA5 grid cell containing "
                 "Utqiagvik, Alaska (DOE ARM NSA), filtered for overcast, "
                 "non-precipitating, cloud-water-bearing cold-season hours",
        "source": "ERA5 hourly data on single levels (Hersbach et al. 2020, "
                  f"doi:10.1002/qj.3803), via {book['source_text']}",
        "site": (f"ARM NSA central facility {SITE_LAT:.3f} N, {SITE_LON:.3f} E; "
                 f"nearest ERA5 0.25-deg cell centre {book['cell_lat_deg']:.2f} N, "
                 f"{book['cell_lon_deg']:.2f} E"),
        "seasons": f"{s0}/{s0 + 1} - {s1}/{s1 + 1} ({len(book['seasons_used'])} seasons)",
        "season_window": (f"{args.season_start[0]:02d}-{args.season_start[1]:02d} to "
                          f"{args.season_end[0]:02d}-{args.season_end[1]:02d}, inclusive"),
        "filter_1_overcast": f"tcc >= {args.min_cloud_fraction:g}",
        "filter_2_condensate": (f"LWP > {args.min_lwp:g} g m-2 or IWP > {args.min_iwp:g} "
                                f"g m-2 (each species floored at its own minimum; "
                                f"CWP of the floored paths > 0)"),
        "filter_3_no_precipitation": f"tp < {args.precip_rate_max:g} mm hr-1",
        **({} if book.get("supercooled") is None else {
            "filter_4_supercooled": (
                "liquid-containing hours kept only if cloud_temperature_liquid_C < 0 degC, "
                "or, where it is undefined (liquid below 1000 hPa), if t2m and the lowest "
                "above-ground pressure level are both < 0 degC; "
                f"{book['supercooled']['n_kept']} of {book['supercooled']['n_checked']} kept "
                f"({book['supercooled']['n_kept_fallback']} by that fallback)")}),
        "phase_liquid_containing": f"IWP/CWP < {args.ice_fraction_min:g}",
        "phase_liquid_only": f"LWP/CWP >= {args.liquid_fraction_min:g}",
        "phase_ice_only": f"IWP/CWP >= {args.ice_fraction_min:g}",
        **({} if scene_defs(args).ice_is_default() else {
            "note_ice_only_definition": (
                "This run's CSV products use a changed ice-only definition ("
                + scene_defs(args).ice_text() + "). This file does NOT: its phase "
                "labels split the kept hours above with the Figure 7 rule.")}),
        "liquid_variable": f"{args.liquid_var} (total column cloud liquid water)",
        "n_hours_kept": int(k.sum()),
        "n_hours_in_window": int(m["valid"].size),
        "note_overcast_no_condensate": (
            f"{int(m['overcast_no_condensate'].sum())} overcast, non-precipitating "
            f"hours with no condensate above the floors are excluded here; the "
            f"seasonal ice-only bars of the source figures count them as ice only"),
        "note_gaps": ("hours missing from the source archive are simply absent; "
                      "check valid_time for gaps before computing durations"),
        "history": (f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC: "
                    f"{Path(__file__).name} (repo {git_describe()})"),
        "contact": "Andrew Buggee, Scripps Institution of Oceanography, UC San Diego",
    }
    return out


def print_summary(out: xr.Dataset, m: dict) -> None:
    """Hours removed at each step and kept per season and phase."""
    n_win = m["valid"].size
    n_ovc = int(m["overcast"].sum())
    n_cond = int((m["overcast"] & m["has_condensate"]).sum())
    n_keep = int(m["keep"].sum())
    print(f"\n  in-window hours            {n_win:7,d}")
    print(f"  overcast (tcc gate)        {n_ovc:7,d}")
    print(f"   + condensate above floors {n_cond:7,d}")
    print(f"   + not precipitating       {n_keep:7,d}   <- written")
    print(f"  (overcast, dry, no condensate -- excluded, counted as ice only in "
          f"figs 1-2: {int(m['overcast_no_condensate'].sum())})")

    seasons = np.unique(out["season_start_year"].values)
    print(f"\n  {'season':>9s} {'kept':>6s} {'liq-cont':>9s} {'liq-only':>9s} "
          f"{'mixed':>6s} {'ice-only':>9s}")
    for s in seasons:
        sel = out["season_start_year"].values == s
        ph = out["phase"].values[sel]
        print(f"  {s}/{(s + 1) % 100:02d} {sel.sum():6d} "
              f"{int(out['is_liquid_containing'].values[sel].sum()):9d} "
              f"{int((ph == PHASE_LIQUID_ONLY).sum()):9d} "
              f"{int((ph == PHASE_MIXED).sum()):6d} "
              f"{int((ph == PHASE_ICE_ONLY).sum()):9d}")


# ----------------------------------------------------------------------------
# Optional: exact check against the figures' own pipeline
# ----------------------------------------------------------------------------
def verify_against_figures(out: xr.Dataset, args: argparse.Namespace) -> None:
    """Hour-by-hour comparison with ``lwph.prepare`` + ``extract_site_series``.

    Runs the figures' pipeline with the same settings (several minutes: it
    streams the whole domain) and requires the SAME timestamps in each
    category. Figure 1/2's ice-only population includes the overcast hours
    with no condensate, so the comparison restricts it to hours that hold
    cloud water, which is this file's definition.
    """
    import fit_cloud_thresholds as fit

    print("\n  --verify: running lwph.prepare with the figure settings ...")
    A = lwph.prepare(args=args)
    S = fit.extract_site_series(A)
    tcc0 = float(args.min_cloud_fraction)
    ifm0 = float(args.ice_fraction_min)

    liq_ref = fit._phase_hit(S, tcc0, ifm0, True, "liquid")
    ice_ref = fit._phase_hit(S, tcc0, ifm0, True, "ice") & S["has_cloud"]

    t = out["valid_time"].values
    ok = True
    for label, ref, mine in (
        ("liquid containing", liq_ref, out["is_liquid_containing"].values == 1),
        ("ice only", ice_ref, out["is_ice_only"].values == 1),
    ):
        a = np.sort(S["time"][ref])
        b = np.sort(t[mine])
        same = a.size == b.size and bool(np.all(a == b))
        print(f"    {label:18s} figures {a.size:6,d} h | file {b.size:6,d} h | "
              f"{'IDENTICAL' if same else 'MISMATCH'}")
        ok &= same
    if not ok:
        raise AssertionError("the file does not reproduce the figures' hours")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=None,
                   help="output netCDF path (default set by ov_config.RunConfig)")
    p.add_argument("--verify", action="store_true",
                   help="also run the figures' pipeline and require identical hours (~10 min)")
    ov.add_run_args(p)
    opts = p.parse_args(argv)
    run = ov.run_from_args(opts)
    out_path = opts.out or default_out(run)

    args = build_args({**SETTINGS, **run.settings()})
    print("=" * 72)
    print("ERA5 at the Utqiagvik cell, filtered as Ocean Visions figures 1, 2, 4")
    print(run.report())
    print("=" * 72)

    cell, book = read_site_cell(args)
    book["source_text"] = run.source_text()
    m = classify(cell, args)
    if not scene_defs(args).ice_is_default():
        print("  note: this run changes the ice-only definition, but this netCDF keeps the\n"
              "        Figure 7 phase split of its overcast hours (see classify); the hour-\n"
              "        count and hourly CSVs carry the changed definition.", flush=True)
    book["supercooled"] = (apply_supercooled(cell, book, m, args)
                           if args.supercooled_only else None)
    if opts.verify and args.supercooled_only:
        raise SystemExit("--verify compares with the figures' pipeline, which has no "
                         "supercooled filter; rerun with --supercooled-only off to verify")
    out = build_output(cell, book, m, args)
    print_summary(out, m)

    if opts.verify:
        verify_against_figures(out, args)

    # zlib level 4 on every variable: a ~50k-hour 1-D record compresses to a
    # few MB. float32 is kept as in the archive.
    enc = {v: {"zlib": True, "complevel": 4} for v in out.data_vars}
    enc["valid_time"] = {"units": "hours since 1970-01-01 00:00:00",
                         "calendar": "proleptic_gregorian", "dtype": "int64"}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(out_path, encoding=enc, format="NETCDF4")
    size_mb = out_path.stat().st_size / 1e6
    print(f"\n  -> {out_path}  ({size_mb:.1f} MB, {out.sizes['valid_time']:,} hours, "
          f"{len(out.data_vars)} variables)")


if __name__ == "__main__":
    main()
