#!/usr/bin/env python3
"""Figure 6 of ocean_visions_figures.ipynb on its own, with the cloud-temperature filter.

WHAT IT MAKES
=============
For one cold season, month by month (October to March), two rows of maps on the
native ERA5 grid:

    top row     fraction of the month with liquid-containing cloud    [%]
    bottom row  mean LWP of those liquid-containing hours             [g m-2]

Every panel carries the monthly-mean sea-ice concentration contoured at 0.05
(ice edge, dashed) and 0.95 (pack ice, solid). This is the notebook's figure 6
(``map_liquid_hours.fig_season_monthly_maps``). The drawing code is that same
function: this script only replaces the data pass, so the layout, colours and
contours cannot drift from the notebook.

It also draws the notebook's figure 5 (``fig_fraction_and_lwp``: season-mean
fraction beside mean LWP, averaged over every season of the run), which costs
nothing extra because it is a sum over the same monthly counts.

WHY A SEPARATE SCRIPT
=====================
The notebook and ``run_analysis.py --stages maps`` build the maps with
``map_liquid_hours.prepare_maps``, which has no cloud-temperature filter. The
CSV products Genie uses (make_era5_hour_count_csvs.py and the rest) keep only
SUPERCOOLED liquid-containing cell-hours when the filter is on (GDEX on Casper,
or S3). A map drawn without the filter would count liquid clouds at or above
0 deg C that are not in those CSVs. This script applies the same filter, with
the same code (cloud_temp_filter.SupercooledFilter), to the same population.

DEFINITIONS (identical to the CSV products)
===========================================
Settings come from make_era5_utqiagvik_filtered_netcdf.SETTINGS, the dict every
make_era5_*.py product uses. A cell-hour is

    valid              tcc, tclw and tciw all finite
    liquid containing  valid, tcc >= 0.95, tp < 0.05 mm hr-1, cloud water above the
                       0.01 g m-2 floors, IWP/CWP < 0.90 (liquid only or mixed),
                       and -- when the filter is on -- supercooled
                       (cloud_temp_filter.py: T_cloud < 0 C, or no T_cloud and
                       t2m and the lowest pressure level both < 0 C)

This is the "liquid_containing" mask of make_era5_hour_count_csvs.count_cell_hours,
built from the same fraction_phase_masks call. For one cell, season s and month m:

    fraction [%]       = 100 * n_lc(s, m) / n_valid(s, m)
    mean LWP [g m-2]   = sum of tclw over the n_lc hours / n_lc(s, m)
    sea ice            = mean of siconc over the month's finite values

Figure 5 sums the monthly counts over the months and seasons first:

    season-mean fraction = mean over seasons of 100 * n_lc(s) / n_valid(s)
    mean LWP             = sum of LWP over every lc hour / total n_lc

which is exactly what prepare_maps computes (fraction_pct_mean, lwp_mean_all).
Every number is per cell, so there is no area weighting anywhere here.

WHAT THE FILTER DOES NOT TOUCH
==============================
The denominator n_valid (all valid cell-hours) and the sea-ice contours. A
dropped cell-hour leaves the liquid-containing count and is counted nowhere
else, as in the CSV products.

OUTPUT
======
In ``<run folder>/era5_monthly_maps/`` (ov_config places the run folder; a
filtered run has "_supercooled" in its folder name):

    ERA5_monthlyMapCounts_<span>.nc   the per-cell monthly counts and sums, so the
                                      figures can be redrawn with --plot-only
    <region>_map_monthly_<season>_<filter tag>.png      figure 6
    <region>_map_fraction_and_lwp_<filter tag>.png      figure 5
    <region>_map_monthly_allSeasons_<filter tag>.png    figure 6 averaged over every
                                      season (only with more than one season)
    <region>_map_monthly_print_<years>_<filter tag>.png
                                      figure 6 for a printed 8.5 x 11 in page: 6.5 in
                                      wide, all text 10 pt Times New Roman, no title.
                                      Averaged over every season of the run (or the one
                                      season of a one-season run). Place it at 100 %
                                      size, or the text is no longer 10 pt.
    readME.txt

USAGE
=====
    python make_era5_monthly_maps.py --storage glade --region Rui-region --years 2014-2024
    python make_era5_monthly_maps.py ... --map-season 2020      # draw another season
    python make_era5_monthly_maps.py ... --plot-only            # redraw from the .nc
    python make_era5_monthly_maps.py ... --first-days 3         # smoke test: 3 days per season

On Casper: ./submit.sh --region Rui-region --years 2014-2024 --csvs monthly_maps

Nothing here is stochastic, so there is no random seed.

INPUTS (command line)
=====================
  This script's own options (python make_era5_monthly_maps.py --help lists them too):
  --out-dir DIR       output (and --plot-only input) folder
                      (default <run folder>/era5_monthly_maps)
  --map-season YEAR   season drawn month by month (default: the last of --years)
  --plot-only         redraw from ERA5_monthlyMapCounts_<span>.nc; no ERA5 read
  --first-days N      TESTING: keep only the first N days of each season
  --dpi N             PNG resolution (default 350)
  --print-cols 3|6    panels per row of the printed-page figure: 3 (default) stacks
                      2 x 3 blocks for (a) fraction and (b) LWP; 6 is the 2 x 6 layout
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
  To redraw from a finished run (no ERA5 read), e.g. one copied from Casper:
    python make_era5_monthly_maps.py --plot-only --results-dir <run or job folder>
        --region <domain> --years <years> --supercooled-only <as the run>
  or name the product folder itself with --out-dir.
"""

from __future__ import annotations

import argparse
import warnings
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

# First, before numpy: on Casper it sets thread limits and the cache location,
# and it puts the analysis modules on sys.path.
import ov_config as ov

import numpy as np
import pandas as pd
import xarray as xr

# The netCDF script holds the shared science settings; importing it is what keeps
# this product on the same definitions as the CSVs.
from make_era5_utqiagvik_filtered_netcdf import SETTINGS, build_args, git_describe
from cloud_temp_filter import SupercooledFilter, readme_note  # noqa: E402

import map_liquid_hours as mlh  # noqa: E402  the figure-6 drawing code
from cloud_classification import fraction_phase_masks  # noqa: E402
from plot_lwp_histogram_by_surface_class import resolve_phase_thresholds  # noqa: E402
from plot_surface_class_timeseries import (  # noqa: E402
    season_layout,
    select_seasons,
    site_cell_mask,
)
from seb_analysis_common import load_seb_data, resolve_region_dir  # noqa: E402
from surface_classification import iter_time_blocks  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

# Folder name of this product; ov_config decides which directory holds it.
OUT_PRODUCT = "era5_monthly_maps"

# Calendar months of the October-March season, in season order. The month axis
# of every array below follows this order.
SEASON_MONTHS: tuple[int, ...] = (10, 11, 12, 1, 2, 3)

# Per-cell accumulators, each (season, month, lat, lon). Names are also the
# netCDF variable names.
ACCUMULATORS = {
    "n_valid": "valid cell-hours (finite tcc, tclw, tciw)",
    "n_liquid_containing": "liquid-containing cell-hours (after the supercooled filter, if on)",
    "sum_lwp_g_m2": "sum of tclw over the liquid-containing cell-hours, g m-2",
    "sum_siconc": "sum of finite siconc values, fraction 0-1",
    "n_siconc": "number of finite siconc values",
}


def span_tag(years) -> str:
    return ov.span_tag(years)


def names(region: str, span: str) -> dict:
    """Output file names of one run."""
    return {"nc": f"ERA5_monthlyMapCounts_{span}.nc"}


# ----------------------------------------------------------------------------
# The data pass
# ----------------------------------------------------------------------------
def accumulate(args: argparse.Namespace, first_days: int | None = None) -> dict:
    """Stream the archive once; per-cell counts per (season, month).

    ``first_days`` (testing only) keeps the first N days of each season.
    """
    region_dir = resolve_region_dir(args)
    ds = load_seb_data(args.region, None, None, region_dir.parent)

    # Season bookkeeping from the time axis only, as in the CSV products.
    layout = season_layout(ds, args)
    keep_idx, used, _label = select_seasons(layout, args)
    s_idx, in_window = layout["s_idx"], layout["in_window"]
    wanted = np.zeros(len(layout["seasons"]), dtype=bool)
    wanted[keep_idx] = True
    use_step = in_window & (s_idx >= 0) & wanted[np.clip(s_idx, 0, None)]

    times = np.asarray(ds["valid_time"].values)
    time_index = pd.DatetimeIndex(times)
    season_years = np.asarray(layout["seasons"])
    if first_days is not None:
        # Hours since 1 October of each step's own season; keep the first N days.
        start = pd.to_datetime([f"{season_years[max(k, 0)]}-10-01" for k in s_idx])
        age_h = (time_index - start) / pd.Timedelta(hours=1)
        use_step &= np.asarray(age_h) < 24 * first_days
    if not use_step.any():
        raise ValueError("no time steps left after the season selection")

    # Selected seasons, in order; archive season index -> row of the output.
    seasons = sorted(int(y) for y in season_years[keep_idx])
    row_of_season = {y: i for i, y in enumerate(seasons)}
    month_slot = {m: i for i, m in enumerate(SEASON_MONTHS)}

    n_y, n_x = ds.sizes["latitude"], ds.sizes["longitude"]
    shape = (len(seasons), len(SEASON_MONTHS), n_y, n_x)
    acc = {k: np.zeros(shape) for k in ACCUMULATORS}

    read_vars = ["tcc", args.liquid_var, "tciw", "tp", "siconc"]
    # Supercooled-only (ov_config SUPERCOOLED_ONLY): sp clips the lowest pressure
    # level in the cloud-temperature integral; t2m is the surface fallback.
    flt = SupercooledFilter(args, ds) if getattr(args, "supercooled_only", False) else None
    if flt is not None:
        read_vars += ["sp", "t2m"]

    print(f"  Streaming {int(use_step.sum()):,} hours x {n_y} x {n_x} cells, "
          f"seasons {seasons[0]}-{seasons[-1]} ...", flush=True)
    for i0, block in iter_time_blocks(ds, read_vars, args.block_hours, keep_mask=use_step):
        sl = slice(i0, i0 + block.sizes["valid_time"])
        keep = use_step[sl]
        if not keep.any():
            continue
        # (season row, month slot) of every kept hour; both (t,)
        si = np.array([row_of_season[int(y)] for y in season_years[s_idx[sl][keep]]])
        mi = np.array([month_slot[int(m)] for m in time_index.month[sl][keep]])

        # --- the filters and the phase, exactly as count_cell_hours ---------
        tcc = block["tcc"].values[keep]                          # fraction 0-1
        lwp_g_m2 = block[args.liquid_var].values[keep] * 1000.0  # kg m-2 -> g m-2
        iwp_g_m2 = block["tciw"].values[keep] * 1000.0           # kg m-2 -> g m-2
        rate_mm_hr = block["tp"].values[keep] * 1000.0           # m h-1 -> mm h-1
        valid = np.isfinite(tcc) & np.isfinite(lwp_g_m2) & np.isfinite(iwp_g_m2)
        f = fraction_phase_masks(lwp_g_m2, iwp_g_m2,
                                 args.liquid_fraction_min, args.ice_fraction_min,
                                 args.min_lwp, args.min_iwp)
        raining = np.isfinite(rate_mm_hr) & (rate_mm_hr >= args.precip_rate_max)
        kept = (valid & (tcc >= args.min_cloud_fraction)
                & (f["cwp_g"] > 0.0) & ~raining)
        masks = {"liquid_containing": kept & (f["liquid"] | f["mixed"])}
        if flt is not None:
            # In place on masks["liquid_containing"]; reads the pressure levels
            # only for hours holding at least one liquid-containing cell.
            flt.apply(times[sl][keep], block["sp"].values[keep],
                      block["t2m"].values[keep], masks, keys=("liquid_containing",))
        lc = masks["liquid_containing"]                          # (t, lat, lon)

        sic = block["siconc"].values[keep]                       # fraction 0-1
        sic_ok = np.isfinite(sic)

        # np.add.at on (season, month): a block can straddle two months or seasons.
        idx = (si, mi)
        np.add.at(acc["n_valid"], idx, valid)
        np.add.at(acc["n_liquid_containing"], idx, lc)
        np.add.at(acc["sum_lwp_g_m2"], idx, np.where(lc, lwp_g_m2, 0.0))
        np.add.at(acc["sum_siconc"], idx, np.where(sic_ok, sic, 0.0))
        np.add.at(acc["n_siconc"], idx, sic_ok)

    if flt is not None:
        print(flt.report())
    return {"acc": acc, "seasons": seasons,
            "lat": np.asarray(ds["latitude"].values, dtype=float),
            "lon": np.asarray(ds["longitude"].values, dtype=float),
            "site": site_cell_mask(ds),
            "supercooled_on": flt is not None,
            "supercooled": flt.summary() if flt is not None else None}


# ----------------------------------------------------------------------------
# netCDF of the counts (so the figures can be redrawn without a data pass)
# ----------------------------------------------------------------------------
def write_counts(R: dict, path: Path, run: ov.RunConfig) -> Path:
    dims = ("season", "month", "latitude", "longitude")
    data = {k: (dims, R["acc"][k], {"long_name": v}) for k, v in ACCUMULATORS.items()}
    ds = xr.Dataset(
        data,
        coords={"season": ("season", np.asarray(R["seasons"]),
                           {"long_name": "season start year (October)"}),
                "month": ("month", np.asarray(SEASON_MONTHS), {"long_name": "calendar month"}),
                "latitude": ("latitude", R["lat"], {"units": "degrees_north"}),
                "longitude": ("longitude", R["lon"], {"units": "degrees_east"})},
        attrs={"history": f"make_era5_monthly_maps.py, repo {git_describe()}, "
                          f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}",
               "region": run.domain.name, "storage": run.storage,
               "supercooled_only": int(R["supercooled_on"])},
    )
    if R["supercooled"] is not None:
        for k, v in R["supercooled"].items():
            ds.attrs[f"supercooled_{k}"] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    print(f"  -> {path}")
    return path


def read_counts(path: Path) -> dict:
    with xr.open_dataset(path) as ds:
        acc = {k: ds[k].values for k in ACCUMULATORS}
        sc = ({k[len("supercooled_"):]: v for k, v in ds.attrs.items()
               if k.startswith("supercooled_") and k != "supercooled_only"}
              if ds.attrs.get("supercooled_only") else None)
        return {"acc": acc, "seasons": [int(s) for s in ds["season"].values],
                "supercooled_on": bool(ds.attrs.get("supercooled_only", 0)),
                "lat": ds["latitude"].values, "lon": ds["longitude"].values,
                "supercooled": sc or None}


# ----------------------------------------------------------------------------
# The object map_liquid_hours' figure functions draw from
# ----------------------------------------------------------------------------
def build_map_analysis(R: dict, args: argparse.Namespace, ds_grid=None) -> SimpleNamespace:
    """A MapAnalysis carrying exactly the attributes figures 5 and 6 read.

    Same formulas as map_liquid_hours.prepare_maps (month_* arrays for figure 6;
    fraction_pct_mean and lwp_mean_all for figure 5), from the counts above.
    """
    a = R["acc"]
    n_valid, n_lc, s_lwp = a["n_valid"], a["n_liquid_containing"], a["sum_lwp_g_m2"]
    with np.errstate(invalid="ignore", divide="ignore"):
        # Figure 6: per (season, month, y, x)
        m_fraction_pct = 100.0 * n_lc / np.where(n_valid > 0, n_valid, np.nan)
        m_lwp_mean = np.where(n_lc > 0, s_lwp / np.where(n_lc > 0, n_lc, 1), np.nan)
        m_sic_mean = np.where(a["n_siconc"] > 0,
                              a["sum_siconc"] / np.where(a["n_siconc"] > 0, a["n_siconc"], 1),
                              np.nan)
        # Figure 5: season totals = sums over the months of the season
        sv, sl, sw = n_valid.sum(axis=1), n_lc.sum(axis=1), s_lwp.sum(axis=1)  # (s, y, x)
        fraction_pct = 100.0 * sl / np.where(sv > 0, sv, np.nan)
        tot = sl.sum(axis=0)
        lwp_mean_all = np.where(tot > 0, sw.sum(axis=0) / np.where(tot > 0, tot, 1), np.nan)
    if "site" in R:
        site_mask, site_lat, site_lon = R["site"]
    else:   # --plot-only: rebuild from the grid, same nearest-cell rule
        grid = xr.Dataset(coords={"latitude": R["lat"], "longitude": R["lon"]})
        site_mask, site_lat, site_lon = site_cell_mask(grid)
    seasons = list(R["seasons"])
    return SimpleNamespace(
        args=args, phase_kw=resolve_phase_thresholds(args),
        lat=np.asarray(R["lat"], float), lon=np.asarray(R["lon"], float),
        used=seasons, months=list(SEASON_MONTHS),
        month_fraction_pct=m_fraction_pct, month_lwp_mean=m_lwp_mean,
        month_siconc_mean=m_sic_mean, month_n_valid=n_valid,
        fraction_pct_mean=np.nanmean(fraction_pct, axis=0), lwp_mean_all=lwp_mean_all,
        site_mask=site_mask, site_lat=site_lat, site_lon=site_lon,
        tag=(f"season{seasons[0]}" if len(seasons) == 1 else f"mean{seasons[0]}-{seasons[-1]}"),
    )


def filter_line(supercooled_on: bool) -> str:
    """The extra title line that says whether the temperature filter was applied."""
    if supercooled_on:
        return ("SUPERCOOLED ONLY: liquid-weighted cloud temperature $<$ 0$\\degree$C "
                "(or, with no pressure-level liquid, t2m and lowest level $<$ 0$\\degree$C)")
    return "NO cloud-temperature filter (liquid at any temperature)"


def draw(M: SimpleNamespace, season: int, out_dir: Path, supercooled_on: bool,
         dpi: int, print_cols: int = 3) -> list[Path]:
    """Figures 6 and 5 via map_liquid_hours, with the filter named in the title."""
    import matplotlib.pyplot as plt

    tag = "supercooled" if supercooled_on else "noTempFilter"
    precip = mlh.precip_suffix(M.args)
    out = []
    figs = [
        (mlh.fig_season_monthly_maps(M, season=season), f"map_monthly_{season}"),
        (mlh.fig_fraction_and_lwp(M), f"map_fraction_and_lwp_{M.tag}"),
    ]
    if len(M.used) > 1:
        # Figure 6 averaged month by month over every season of the run.
        figs.append((mlh.fig_season_monthly_maps(M, season=mlh.ALL_SEASONS),
                     f"map_monthly_allSeasons_{M.tag}"))
    for fig, stem in figs:
        st = fig._suptitle
        st.set_text(st.get_text() + "\n" + filter_line(supercooled_on))
        # The title hangs from its top edge, so the added line would fall onto the
        # panel titles. Raise it by one line height (1.4 x font size, in figure
        # fraction); bbox_inches="tight" then grows the canvas to fit.
        line_frac = 1.4 * st.get_fontsize() / 72.0 / fig.get_figheight()
        st.set_y(st.get_position()[1] + line_frac)
        path = out_dir / f"{M.args.region}_{stem}_{precip}_{tag}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  -> {path}")
        out.append(path)

    # The printed-page version. Saved at its exact size: bbox_inches="tight" would
    # change the width, and with it the printed size of the 10 pt text.
    fig = mlh.fig_monthly_maps_print(
        M, season=mlh.ALL_SEASONS if len(M.used) > 1 else M.used[0], n_cols=print_cols)
    path = out_dir / f"{M.args.region}_map_monthly_print_{M.tag}_{precip}_{tag}.png"
    fig.savefig(path, dpi=dpi)
    width_in, height_in = fig.get_size_inches()
    plt.close(fig)
    print(f"  -> {path}\n     {width_in:.2f} x {height_in:.2f} in, {mlh._print_font()} 10 pt")
    out.append(path)
    return out


# ----------------------------------------------------------------------------
# readME
# ----------------------------------------------------------------------------
def write_readme(out_dir: Path, run: ov.RunConfig, R: dict, args, season: int,
                 pngs: list[Path], nc: Path) -> Path:
    s = SETTINGS
    text = f"""ERA5 monthly maps of liquid-containing cloud (figure 6 of ocean_visions_figures.ipynb)
Written {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} by make_era5_monthly_maps.py (repo {git_describe()})

DOMAIN AND DATA
  region {run.domain.name}, {R['lat'].size} x {R['lon'].size} cells, seasons {R['seasons'][0]}/{(R['seasons'][0] + 1) % 100:02d}-{R['seasons'][-1]}/{(R['seasons'][-1] + 1) % 100:02d} ({len(R['seasons'])}), storage {run.storage}

DEFINITIONS (make_era5_utqiagvik_filtered_netcdf.SETTINGS, as every CSV product)
  liquid containing: tcc >= {s['min_cloud_fraction']}, tp < {s['precip_rate_max']} mm hr-1,
  cloud water above {s['min_lwp']}/{s['min_iwp']} g m-2 (LWP/IWP floors), IWP/CWP < {s['ice_fraction_min']}
  fraction of the month [%] = 100 x liquid-containing hours / valid hours, per cell
  mean LWP [g m-2]          = mean tclw over the liquid-containing hours, per cell
  sea ice contours          = monthly-mean siconc at 0.05 (dashed) and 0.95 (solid)
  No area weighting: every number is per cell.

{readme_note(R['supercooled'])}
FILES
  {nc.name}   per-cell counts and sums per (season, month); redraw with --plot-only
  {chr(10).join('  ' + p.name for p in pngs).lstrip()}
  Figure 6 draws season {season}/{(season + 1) % 100:02d}; figure 5 is the mean over all seasons.
  map_monthly_allSeasons (if present) is figure 6 averaged over all seasons: the
  fraction is the mean of the seasons' fractions, the LWP is pooled over every
  liquid-containing hour, and the ice contours are of the season-median
  concentration, i.e. the median position of the 0.05 and 0.95 lines.
  map_monthly_print is the same figure for an 8.5 x 11 in page: insert it at 100 %
  size (6.5 in wide) and its text prints at 10 pt.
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
    p.add_argument("--map-season", type=int, default=None,
                   help="season start year drawn month by month (default: last of --years)")
    p.add_argument("--plot-only", action="store_true",
                   help="redraw from the counts netCDF; no ERA5 read")
    p.add_argument("--first-days", type=int, default=None,
                   help="TESTING: keep only the first N days of each season")
    p.add_argument("--dpi", type=int, default=350)
    p.add_argument("--print-cols", type=int, choices=(3, 6), default=3,
                   help="panels per row of the printed-page figure (default 3)")
    ov.add_run_args(p)
    opts = p.parse_args(argv)
    # --plot-only reads a finished run (--results-dir): no ERA5, so no local-data check.
    run = ov.run_from_args(opts, plot_only=opts.plot_only)
    out_dir = opts.out_dir or run.out_dir(OUT_PRODUCT)
    out_dir.mkdir(parents=True, exist_ok=True)
    span = span_tag(run.years)
    nc = out_dir / names(run.domain.name, span)["nc"]

    args = build_args({**SETTINGS, **run.settings()})
    print("=" * 72)
    print("ERA5 monthly maps of liquid-containing cloud (figure 6)")
    print(run.report())
    print("=" * 72)

    if opts.plot_only:
        R = read_counts(nc)
    else:
        R = accumulate(args, first_days=opts.first_days)
        write_counts(R, nc, run)

    season = opts.map_season if opts.map_season is not None else R["seasons"][-1]
    M = build_map_analysis(R, args)
    # From the counts themselves, so --plot-only labels a file by how it was made.
    pngs = draw(M, season, out_dir, R["supercooled_on"], opts.dpi,
                opts.print_cols)
    readme = write_readme(out_dir, run, R, args, season, pngs, nc)
    print(f"  -> {readme}")


if __name__ == "__main__":
    main()
