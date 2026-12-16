#!/usr/bin/env python3
"""Spatial maps of liquid-containing cloud hours over the Barrow region.

WHAT THIS COMPUTES
==================
The single-cell analysis in ``comparison_with_Genie_Obs.ipynb`` collapses the
domain to the one grid cell holding the ARM facility. This module keeps the
(latitude, longitude) axes instead, so every cell gets its own answer, using the
IDENTICAL definitions: the same ``tcc`` gate, the same fractional LWP/IWP
boundaries, the same minimum water paths, the same season window.

Two quantities per cell, per season:

    hours     n_liq / n_valid * season_hours[s]        [h]
    fraction  100 * n_liq / n_valid                    [% of the season]

They carry the same information -- ``hours = fraction/100 * season_hours`` --
but the season length differs between leap and common years, so the two maps are
not simply a rescaling of one another across seasons.

WHY THE NORMALISATION IS A RATIO AND NOT A RAW COUNT
====================================================
Dividing by the cell's own valid hours before scaling to the nominal window
means a season with missing files is scaled UP rather than counted short, which
is what the rest of this project does (see ``to_hours_per_season``). It also
makes the invariant below hold exactly per cell rather than approximately:

    liquid-containing fraction  <=  cloudy fraction

because liquid-containing is a subset of cloudy by construction and both are
divided by the same denominator. :func:`check_invariants` asserts it.

AREA WEIGHTING DOES NOT APPEAR HERE, DELIBERATELY
=================================================
Every number is per cell, so no cos(latitude) weighting is involved: that
weighting exists to average correctly OVER cells, and nothing here averages over
cells. It would be a bug to apply it. The one place it would matter -- a
domain-mean figure -- is not drawn.
"""

from __future__ import annotations

import calendar

import numpy as np

import plot_lwp_histogram_by_surface_class as lwph
from plot_lwp_histogram_by_surface_class import (
    LIQUID_VAR_LABEL,
    iter_time_blocks,
    parse_utc_hours,
    phase_masks,
    season_month_axis,
    precip_mask,
    resolve_phase_thresholds,
    season_layout,
    season_window_hours,
    select_seasons,
    site_cell_mask,
    utc_hour_mask,
    window_label,
)
from plot_surface_class_timeseries import site_in_lat_lon
from seb_analysis_common import load_seb_data, resolve_region_dir
from types import SimpleNamespace

# The phases whose union is "liquid containing", matching season_phase_binary.
LIQUID_CONTAINING: tuple[str, ...] = ("liquid", "mixed")


class MapAnalysis(SimpleNamespace):
    """Per-cell, per-season cloud statistics. Built by :func:`prepare_maps`."""


def prepare_maps(argv=None, args=None, **overrides) -> MapAnalysis:
    """One streaming pass, accumulating per-cell counts on the native grid.

    Takes the same options as ``plot_lwp_histogram_by_surface_class`` -- the
    parser is shared, so "the same inputs" is literal rather than a claim about
    two parallel implementations.
    """
    if args is None:
        args = lwph.parse_args([] if argv is None else argv)
    for k, v in overrides.items():
        if not hasattr(args, k):
            raise TypeError(f"unknown option {k!r}")
        setattr(args, k, v)

    phase_kw = resolve_phase_thresholds(args)
    region_dir = resolve_region_dir(args)
    ds = load_seb_data(args.region, None, None, region_dir.parent)

    need = {"tcc", "tciw", args.liquid_var}
    missing = sorted(need - set(ds.data_vars))
    if missing:
        raise KeyError(f"dataset is missing {missing}")

    layout = season_layout(ds, args)
    keep_idx, used, mode_label = select_seasons(layout, args)
    season_hours = season_window_hours(layout, keep_idx)          # (season,)

    s_idx, in_window = layout["s_idx"], layout["in_window"]
    wanted = np.zeros(len(layout["seasons"]), dtype=bool)
    wanted[keep_idx] = True
    use_step = in_window & (s_idx >= 0) & wanted[np.clip(s_idx, 0, None)]
    use_step = use_step & utc_hour_mask(ds, args)
    if not use_step.any():
        raise ValueError("no time steps left after the season and hour filters")

    # Remap the archive's season index onto the SELECTED seasons, the same trap
    # that bit the threshold fit: layout["seasons"] lists every season on disk.
    remap = np.full(len(layout["seasons"]), -1, dtype=np.intp)
    remap[keep_idx] = np.arange(len(keep_idx), dtype=np.intp)

    n_y, n_x = ds.sizes["latitude"], ds.sizes["longitude"]
    n_s = len(keep_idx)
    counts = {k: np.zeros((n_s, n_y, n_x)) for k in
              ("valid", "cloudy", "liquid", "mixed", "ice", "none")}
    # LWP summed over liquid-containing hours, so a per-cell mean LWP of that
    # population is sum / count. Kept separate from the season-total counts
    # because the mean must be over liquid-containing hours ONLY.
    sum_lwp = np.zeros((n_s, n_y, n_x))

    # Month-resolved copies of the same three quantities, for one season drawn
    # month by month, plus the monthly-mean sea ice concentration that puts
    # the ice edge on those panels. (season, month, y, x): eleven seasons, six
    # months, 2,501 cells -- about 1.3 MB each, so nothing to economise on.
    months, mi_of_slot = season_month_axis(layout["slots"])
    n_m = len(months)
    dos = layout["dos"]
    m_valid = np.zeros((n_s, n_m, n_y, n_x))
    m_liq = np.zeros((n_s, n_m, n_y, n_x))
    m_lwp = np.zeros((n_s, n_m, n_y, n_x))
    m_sic = np.zeros((n_s, n_m, n_y, n_x))
    m_sic_n = np.zeros((n_s, n_m, n_y, n_x))

    read_vars = ["tcc", "tciw", args.liquid_var, "siconc"]
    if args.no_precip:
        read_vars += [v for v in lwph.PRECIP_SOURCE_VARS[args.precip_var]
                      if v not in read_vars]

    print(f"\n  Reading {n_s} season(s) on the native "
          f"{n_y} x {n_x} grid: {used}")
    for i0, block in iter_time_blocks(ds, read_vars, args.block_hours,
                                      keep_mask=use_step):
        n_t = block.sizes["valid_time"]
        keep = use_step[slice(i0, i0 + n_t)]
        if not keep.any():
            continue
        si = remap[s_idx[slice(i0, i0 + n_t)][keep]]
        mi = mi_of_slot[dos[slice(i0, i0 + n_t)][keep]]

        tcc = block["tcc"].values[keep]
        lwp_g = block[args.liquid_var].values[keep] * 1000.0   # kg m-2 -> g m-2
        iwp_g = block["tciw"].values[keep] * 1000.0

        valid = np.isfinite(tcc) & np.isfinite(lwp_g) & np.isfinite(iwp_g)
        raining = precip_mask(block, keep, args)
        cloudy = valid & (tcc >= args.min_cloud_fraction) & ~raining
        phases = phase_masks(lwp_g, iwp_g, phase_kw)

        # np.add.at on the season axis: a block can straddle two seasons, and
        # bincount would need a flat index over the whole grid for no gain.
        np.add.at(counts["valid"], si, valid)
        np.add.at(counts["cloudy"], si, cloudy)
        for name in ("liquid", "mixed", "ice", "none"):
            np.add.at(counts[name], si, cloudy & phases[name])
        liq = cloudy & (phases["liquid"] | phases["mixed"])
        np.add.at(sum_lwp, si, np.where(liq, lwp_g, 0.0))

        sic = block["siconc"].values[keep]
        sic_ok = np.isfinite(sic)
        np.add.at(m_valid, (si, mi), valid)
        np.add.at(m_liq, (si, mi), liq)
        np.add.at(m_lwp, (si, mi), np.where(liq, lwp_g, 0.0))
        np.add.at(m_sic, (si, mi), np.where(sic_ok, sic, 0.0))
        np.add.at(m_sic_n, (si, mi), sic_ok)

    n_valid = counts["valid"]
    den = np.where(n_valid > 0, n_valid, np.nan)
    n_liq = sum(counts[p] for p in LIQUID_CONTAINING)
    # Ice-only absorbs the "no phase" residual, exactly as the single-cell
    # figures do, so the two categories still sum to the cloudy total.
    n_ice = counts["ice"] + counts["none"]

    with np.errstate(invalid="ignore", divide="ignore"):
        frac = n_liq / den                                  # (s, y, x)
        lwp_mean = np.where(n_liq > 0, sum_lwp / np.where(n_liq > 0, n_liq, 1),
                            np.nan)                         # g m-2
        m_den = np.where(m_valid > 0, m_valid, np.nan)
        # Fraction of the MONTH with liquid-containing cloud, so a partly
        # sampled month is a rate rather than a shortfall. Hours per day is the
        # same number times 24; both are kept.
        m_fraction_pct = 100.0 * m_liq / m_den
        m_hours_per_day = 24.0 * m_liq / m_den
        m_lwp_mean = np.where(m_liq > 0, m_lwp / np.where(m_liq > 0, m_liq, 1),
                              np.nan)
        m_sic_mean = np.where(m_sic_n > 0, m_sic / np.where(m_sic_n > 0,
                                                            m_sic_n, 1), np.nan)
        out = MapAnalysis(
            args=args, ds=ds, layout=layout, keep_idx=keep_idx, used=list(used),
            mode_label=mode_label, phase_kw=phase_kw,
            lat=np.asarray(ds["latitude"].values, dtype=float),
            lon=np.asarray(ds["longitude"].values, dtype=float),
            season_hours=season_hours,
            counts=counts,
            hours=frac * season_hours[:, None, None],       # (s, y, x) hours
            fraction_pct=100.0 * frac,                      # (s, y, x) %
            cloudy_pct=100.0 * counts["cloudy"] / den,
            ice_hours=n_ice / den * season_hours[:, None, None],
            n_valid=n_valid,
            lwp_mean=lwp_mean,                              # (s, y, x) g m-2
            months=months,
            month_fraction_pct=m_fraction_pct,              # (s, m, y, x) %
            month_hours_per_day=m_hours_per_day,            # (s, m, y, x)
            month_lwp_mean=m_lwp_mean,                      # (s, m, y, x)
            month_siconc_mean=m_sic_mean,                   # (s, m, y, x)
            month_n_valid=m_valid,
            tag=(f"season{used[0]}" if len(used) == 1
                 else f"mean{used[0]}-{used[-1]}"),
        )
    out.hours_mean = np.nanmean(out.hours, axis=0)           # (y, x)
    out.fraction_pct_mean = np.nanmean(out.fraction_pct, axis=0)
    out.cloudy_pct_mean = np.nanmean(out.cloudy_pct, axis=0)
    # Mean LWP over seasons, weighted by each season's liquid-containing hours
    # so it is the mean over ALL such hours rather than a mean of season means.
    with np.errstate(invalid="ignore", divide="ignore"):
        tot_liq = n_liq.sum(axis=0)
        out.lwp_mean_all = np.where(tot_liq > 0,
                                    sum_lwp.sum(axis=0)
                                    / np.where(tot_liq > 0, tot_liq, 1), np.nan)
    out.site_mask, out.site_lat, out.site_lon = site_cell_mask(ds)
    check_invariants(out)
    return out


def check_invariants(M: MapAnalysis, tol: float = 1e-9) -> None:
    """Assert the two properties the maps are only meaningful if they hold.

    1. The liquid-containing fraction never exceeds the cloudy fraction. Both
       are subsets of the same denominator, so a violation would mean the phase
       masks are not nested inside ``cloudy`` -- a real bug, not a rounding
       matter.
    2. Every fraction lies in [0, 100].
    """
    ok = np.isfinite(M.fraction_pct) & np.isfinite(M.cloudy_pct)
    over = M.fraction_pct[ok] - M.cloudy_pct[ok]
    if over.size and over.max() > tol:
        n = int(np.count_nonzero(over > tol))
        raise AssertionError(
            f"liquid-containing fraction exceeds the cloudy fraction in {n} "
            f"cell-seasons, by up to {over.max():.6g} points; the phase masks "
            f"are not nested inside 'cloudy'")
    f = M.fraction_pct[np.isfinite(M.fraction_pct)]
    if f.size and (f.min() < -tol or f.max() > 100.0 + tol):
        raise AssertionError(f"fraction outside [0, 100]: "
                             f"{f.min():.6g} to {f.max():.6g}")


# ----------------------------------------------------------------------------
# Maps
# ----------------------------------------------------------------------------
# Colour maps chosen to read as the physical quantity rather than as a scale:
#
#   gray   cloud occurrence -- black where liquid cloud is rare, WHITE where it
#          is common, because clouds are white. Used for hours, fraction and
#          the overcast fraction alike, since all three are "how often".
#   Blues  liquid water path -- white for thin, DEEP BLUE for thick, more
#          liquid reading as more blue.
#
# Both are sequential with a meaningful zero, which is what the quantities
# are. The cost is that line art in a single colour vanishes at one end of a
# greyscale map, so every coastline and ice contour is drawn black with a thin
# white halo (see _halo) and reads on both black and white.
HOURS_CMAP = "gray"
FRACTION_CMAP = "gray"
LWP_CMAP = "Blues"


# Line art that must read on black, every grey, white, and deep blue. Each is
# a saturated hue with a thin white halo: the hue carries it on light and mid
# tones, the halo on dark ones. Defined once so the two-panel and monthly
# figures cannot drift apart.
GRID_COLOR = "#1f5fa8"        # blue -- distinct from the greys, and the halo
                              # carries it over the blue map's dark end
ICE_EDGE_COLOR = "#e6550d"    # orange -- complementary to the blue map, and
                              # unlike anything on the grey one
COAST_COLOR = "black"

# Defaults for --map-legend-fontsize / --map-tick-fontsize, used when a figure
# is called with legend_fontsize=None / tick_fontsize=None and the run's args
# carry no value (an Analysis built before the flags existed).
DEFAULT_MAP_LEGEND_FONTSIZE = 12.0
DEFAULT_MAP_TICK_FONTSIZE = 10.0


def _fonts(M, legend_fontsize, tick_fontsize):
    """(legend, tick) sizes: the argument, else the run's flag, else default."""
    a = M.args
    if legend_fontsize is None:
        legend_fontsize = getattr(a, "map_legend_fontsize",
                                  DEFAULT_MAP_LEGEND_FONTSIZE)
    if tick_fontsize is None:
        tick_fontsize = getattr(a, "map_tick_fontsize",
                                DEFAULT_MAP_TICK_FONTSIZE)
    return float(legend_fontsize), float(tick_fontsize)


def _halo(lw: float = 1.6):
    """A white stroke behind a line, so it reads on any background."""
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=lw, foreground="white")]

QUANTITIES = {
    "hours": ("hours", "Liquid-containing cloud hours per season",
              "hours per season [h]", HOURS_CMAP),
    "fraction": ("fraction_pct",
                 "Fraction of the season with liquid-containing cloud",
                 "fraction of the season [%]", FRACTION_CMAP),
    "cloudy": ("cloudy_pct", "Fraction of the season overcast",
               "fraction of the season [%]", FRACTION_CMAP),
}


def _continuous_lon(lon_deg) -> np.ndarray:
    """Longitudes with the dateline jump removed: 170 .. 179.75, -180 .. becomes
    170 .. 179.75, 180 ..; an ordinary box comes back unchanged."""
    return np.unwrap(np.asarray(lon_deg, dtype=float), period=360.0)


def _central_lon(lon_deg) -> float:
    """Centre of the box in -180..180, correct across the dateline too."""
    return (float(np.mean(_continuous_lon(lon_deg))) + 180.0) % 360.0 - 180.0


def _lon_frame(lon_deg):
    """``(crs, x_deg)``: a PlateCarree frame in which longitude increases smoothly.

    An ordinary box uses plain PlateCarree and its own longitudes. A box across
    the dateline has non-monotonic longitudes, which break pcolormesh cell edges
    and min/max extents, so it is drawn relative to its central longitude.
    """
    import cartopy.crs as ccrs

    lon = np.asarray(lon_deg, dtype=float)
    continuous = _continuous_lon(lon)
    if np.array_equal(continuous, lon):
        return ccrs.PlateCarree(), lon
    centre = _central_lon(lon)
    return ccrs.PlateCarree(central_longitude=centre), continuous - float(np.mean(continuous))


def _grid_ticks(lo_deg: float, hi_deg: float, max_steps: int, pad: bool = False) -> list:
    """Round gridline positions: the smallest round step giving at most max_steps.

    ``pad`` adds one step at each end. On a polar projection the meridians fan
    out, so the bottom corners can reach longitudes beyond the box's own.
    """
    span_deg = hi_deg - lo_deg
    step = next((s for s in (1, 2, 5, 10, 15, 30, 45, 60, 90) if span_deg / s <= max_steps), 90)
    first = np.floor(lo_deg / step) * step - (step if pad else 0)
    last = np.ceil(hi_deg / step) * step + (step if pad else 0)
    return [float(v) for v in np.arange(first, last + 0.5 * step, step)]


def _site_on_map(M) -> bool:
    """Is the ARM site inside this map? Otherwise M.site_lat is only the nearest edge cell."""
    return site_in_lat_lon(M.lat, M.lon)


def _projection(M):
    """North polar stereographic centred on the domain.

    PlateCarree would stretch a 70-80 N box badly -- 15 degrees of longitude is
    about 570 km at 70 N and 290 km at 80 N, so a rectangular plot misstates the
    shape of everything in it.
    """
    import cartopy.crs as ccrs
    stereo = ccrs.SouthPolarStereo if float(np.mean(M.lat)) < 0 else ccrs.NorthPolarStereo
    return stereo(central_longitude=_central_lon(M.lon))


def projected_aspect(M) -> float:
    """Domain width / height in PROJECTED coordinates.

    Needed because the domain is a trapezoid, not a rectangle: 15 degrees of
    longitude is about 570 km at 70 N and 290 km at 80 N, against 1,110 km of
    latitude span. Sizing a panel as a square therefore leaves two thirds of it
    empty. Sampling the boundary rather than assuming a formula keeps this
    correct if the region or the projection changes.
    """
    import cartopy.crs as ccrs

    proj = _projection(M)
    frame, x_deg = _lon_frame(M.lon)
    lo = np.linspace(x_deg.min(), x_deg.max(), 25)
    la = np.linspace(M.lat.min(), M.lat.max(), 25)
    LO, LA = np.meshgrid(lo, la)
    xy = proj.transform_points(frame, LO.ravel(), LA.ravel())
    x, y = xy[:, 0], xy[:, 1]
    return float((x.max() - x.min()) / (y.max() - y.min()))


def _cell_edges(centres):
    """Cell edges from centres, for pcolormesh's non-interpolating form."""
    c = np.asarray(centres, dtype=float)
    step = np.diff(c)
    first = c[0] - step[0] / 2.0
    last = c[-1] + step[-1] / 2.0
    return np.concatenate([[first], c[:-1] + step / 2.0, [last]])


def _draw_one(ax, M, field, vmin, vmax, cmap, mark_site=True, labels=True,
              tick_fontsize=DEFAULT_MAP_TICK_FONTSIZE, line_scale=1.0,
              star_size_pt=13.0, label_color="0.3", label_font=None):
    """One map panel: the field, the coast, and the ARM cell.

    ``line_scale`` multiplies the coast and gridline widths (and their halos), for
    small print panels where the screen widths would crowd the map.
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    pc = ccrs.PlateCarree()
    frame, x_deg = _lon_frame(M.lon)
    lon_e, lat_e = _cell_edges(x_deg), _cell_edges(M.lat)
    mesh = ax.pcolormesh(lon_e, lat_e, field, transform=frame, cmap=cmap,
                         vmin=vmin, vmax=vmax, shading="flat")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9 * line_scale,
                   edgecolor=COAST_COLOR, path_effects=_halo(2.4 * line_scale), zorder=4)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="none",
                   edgecolor="none")
    ax.set_extent([x_deg.min(), x_deg.max(), M.lat.min(), M.lat.max()], crs=frame)
    # Labelled gridlines along the left and bottom only; on a polar
    # stereographic axes the top and right edges are curved and their labels
    # land inside neighbouring panels.
    sides = (labels if isinstance(labels, (list, tuple))
             else (["left", "bottom"] if labels else False))
    continuous = _continuous_lon(M.lon)
    x_range = (continuous.min(), continuous.max())
    gl = ax.gridlines(draw_labels=sides,
                      linewidth=0.45 * line_scale, color=GRID_COLOR, alpha=0.9,
                      path_effects=_halo(1.4 * line_scale),
                      # Gridlines from the domain itself. Longitudes wrap to
                      # -180..180 so a dateline box labels them correctly.
                      xlocs=[(v + 180.0) % 360.0 - 180.0 for v in _grid_ticks(
                          float(x_range[0]), float(x_range[1]), 4, pad=True)],
                      ylocs=_grid_ticks(M.lat.min(), M.lat.max(), 5),
                      rotate_labels=False,
                      x_inline=False, y_inline=False)
    gl.xlabel_style = gl.ylabel_style = {"size": tick_fontsize, "color": label_color}
    if label_font is not None:
        # cartopy makes these labels at draw time, so an rc_context around this
        # call would not reach them: the font has to be in the label style.
        gl.xlabel_style["family"] = gl.ylabel_style["family"] = label_font
    if mark_site and _site_on_map(M):
        ax.plot(M.site_lon, M.site_lat, marker="*", ms=star_size_pt, mfc="red",
                mec="white", mew=1.0, transform=pc, zorder=6)
    return mesh


def _site_legend(fig, loc=(0.985, 0.012), fontsize=DEFAULT_MAP_LEGEND_FONTSIZE,
                 anchor_corner="lower right", M=None):
    """The red star, named, in the figure margin rather than over the map.

    ``anchor_corner`` is the corner/edge of the legend box pinned to ``loc``
    (a figure-fraction point) -- e.g. "upper center" to hang the box below a
    point rather than the default bottom-right placement in the margin.
    With ``M`` given, no legend is drawn when the site is outside that map.
    """
    if M is not None and not _site_on_map(M):
        return
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0], [0], marker="*", ms=12, mfc="red", mec="white",
                       mew=1.0, ls="none")],
               ["Utqia\u0121vik"], loc=anchor_corner,
               bbox_to_anchor=loc, fontsize=fontsize, framealpha=0.95,
               handletextpad=0.4)


def _wrap(text: str, width: int) -> str:
    """Wrap a title so a narrow, tall figure is not stretched by its text."""
    import textwrap
    return "\n".join(textwrap.wrap(text, width)) or text


def _subtitle(M) -> str:
    a, pk = M.args, M.phase_kw
    bits = [f"tcc $\\geq$ {a.min_cloud_fraction:g}"]
    if pk["mode"] == "fraction":
        bits.append(f"liquid containing: LWP/(LWP+IWP) > "
                    f"{100 * (1 - pk['ice_fraction_min']):g}%")
        bits.append(f"min LWP/IWP {pk['min_lwp_g']:g}/{pk['min_iwp_g']:g} "
                    f"g m$^{{-2}}$")
    bits.append(LIQUID_VAR_LABEL[a.liquid_var])
    uh = parse_utc_hours(getattr(a, "utc_hours", None))
    if uh:
        bits.append(f"{len(uh)} of 24 UTC hours")
    return "   |   ".join(bits)


def precip_banner(args, mathtext: bool = True) -> str:
    """Unmissable statement of the precipitation setting, for a figure title.

    The two versions of every figure are otherwise near-identical, so the label
    has to be the first thing read rather than one clause among several in a
    subtitle -- a reader comparing two printouts must never have to hunt for it.
    """
    if not getattr(args, "no_precip", False):
        return "ALL SKY \u2014 no precipitation filter"
    if args.precip_var == "rate":
        unit = "mm hr$^{-1}$" if mathtext else "mm/hr"
        lt = "$<$" if mathtext else "<"
        return (f"PRECIPITATION FILTERED \u2014 "
                f"tp {lt} {args.precip_rate_max:g} {unit}")
    unit = "g m$^{-2}$" if mathtext else "g m-2"
    lt = "$<$" if mathtext else "<"
    return (f"PRECIPITATION FILTERED \u2014 rain+snow path {lt} "
            f"{args.precip_path_max:g} {unit}")


def precip_suffix(args) -> str:
    """File-name tag for the precipitation setting.

    Without it an all-sky run and a filtered run write to the same path and the
    second silently overwrites the first -- the two differ only in an argument,
    not in region, tag or quantity.
    """
    if not getattr(args, "no_precip", False):
        return "allsky"
    if args.precip_var == "rate":
        return f"noprecip{args.precip_rate_max:g}mmhr".replace(".", "p")
    return f"noprecip{args.precip_path_max:g}gm2".replace(".", "p")


def _save(fig, M, out_dir, stem, dpi):
    from pathlib import Path as _P
    if out_dir is None:
        return fig
    path = _P(out_dir) / (f"{M.args.region}_{stem}_"
                          f"{precip_suffix(M.args)}_{M.tag}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi or M.args.dpi, bbox_inches="tight")
    print(f"  -> {path}")
    return fig


# ----------------------------------------------------------------------------
# A thumbnail of where the domain is
# ----------------------------------------------------------------------------
def fig_domain_thumbnail(A, out_dir=None, dpi: int | None = 350,
                         title: str | None = "averaging domain",
                         lat_min: float = 66.0,
                         central_longitude: float | None = None,
                         box_color: str = "red", box_linewidth: float = 2.0,
                         mark_site: bool = False, size_in: float = 3.0):
    """The Arctic from above, with the run's domain outlined: a thumbnail to
    put in the corner of a domain-wide figure so nobody has to ask which
    region "the whole domain" is.

    A North Polar Stereographic disc down to ``lat_min`` (66 N, about the
    Arctic Circle, by default), rotated so that
    the domain sits at the bottom (``central_longitude`` defaults to the
    domain's central meridian), land in grey, ocean in pale blue, a light
    graticule, and the domain's grid bounds -- read from ``A.ds``, so the
    outline is the archive's, not a number typed in -- as a ``box_color``
    outline whose parallels curve as they should. ``mark_site`` adds the ARM
    site as a dot. ``title=None`` drops the caption. Any object with ``.ds``
    and ``.args.region`` will do for ``A``.

    Saved as ``<region>_domain_thumbnail.png``: it does not depend on the
    seasons, so it carries no season tag.
    """
    import matplotlib.pyplot as plt
    import matplotlib.path as mpath
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from plot_surface_class_timeseries import SITE_LAT, SITE_LON

    lat = np.asarray(A.ds["latitude"].values, dtype=float)
    lon = np.asarray(A.ds["longitude"].values, dtype=float)
    lat0, lat1 = float(lat.min()), float(lat.max())
    # In a smooth frame, so a dateline box outlines the short way round.
    frame, x_deg = _lon_frame(lon)
    lon0, lon1 = float(x_deg.min()), float(x_deg.max())
    if central_longitude is None:
        central_longitude = _central_lon(lon)
    south = 0.5 * (lat0 + lat1) < 0
    # Extend the disc if the domain reaches beyond the default edge.
    if south:
        lat_edge = max(-lat_min, lat1 + 4.0)
        proj = ccrs.SouthPolarStereo(central_longitude=central_longitude)
    else:
        lat_edge = min(lat_min, lat0 - 4.0)
        proj = ccrs.NorthPolarStereo(central_longitude=central_longitude)
    fig = plt.figure(figsize=(size_in, size_in + (0.3 if title else 0.0)))
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    ax.set_extent([-180, 180, -90, lat_edge] if south else [-180, 180, lat_edge, 90],
                  ccrs.PlateCarree())
    # Clip the square stereographic extent to its inscribed circle, the
    # usual polar-map recipe: a boundary path in axes coordinates.
    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    circle = mpath.Path(np.column_stack([0.5 + 0.5 * np.cos(theta),
                                         0.5 + 0.5 * np.sin(theta)]))
    ax.set_boundary(circle, transform=ax.transAxes)

    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#dbe7f2",
                   edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="0.86",
                   edgecolor="0.3", linewidth=0.5, zorder=1)
    ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False, linewidth=0.4,
                 color="0.55", alpha=0.7, linestyle="-",
                 xlocs=range(-180, 180, 45), ylocs=range(-85, 90, 5), zorder=2)

    # The domain as a ring of many points, so the two parallels draw as the
    # arcs they are on this projection rather than as chords.
    n = 60
    ring_lon = np.concatenate([np.linspace(lon0, lon1, n), np.full(n, lon1),
                               np.linspace(lon1, lon0, n), np.full(n, lon0)])
    ring_lat = np.concatenate([np.full(n, lat0), np.linspace(lat0, lat1, n),
                               np.full(n, lat1), np.linspace(lat1, lat0, n)])
    ax.plot(ring_lon, ring_lat, transform=frame, color=box_color,
            linewidth=box_linewidth, solid_capstyle="round", zorder=5)
    if mark_site and site_in_lat_lon(lat, lon):
        ax.plot(SITE_LON, SITE_LAT, transform=ccrs.PlateCarree(), marker="o",
                markersize=3.5, color=box_color, markeredgecolor="white",
                markeredgewidth=0.6, linestyle="none", zorder=6)
    ax.spines["geo"].set_linewidth(0.8)
    ax.spines["geo"].set_edgecolor("0.3")
    if title:
        ax.set_title(title, fontsize=11, color="0.25", pad=4)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02,
                        top=0.90 if title else 0.98)

    if out_dir is not None:
        from pathlib import Path as _P
        path = _P(out_dir) / f"{A.args.region}_domain_thumbnail.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi or A.args.dpi, bbox_inches="tight",
                    pad_inches=0.05)
        print(f"  -> {path}")
    return fig


def fig_season_panels(M: MapAnalysis, quantity: str = "hours", n_cols: int = 6,
                      out_dir=None, dpi=350, vmin=None, vmax=None,
                      panel_h: float = 4.4, panel_w: float | None = None,
                      legend_fontsize: float | None = None,
                      tick_fontsize: float | None = None):
    """One map panel per season, on a SHARED colour scale.

    The shared scale is the point: per-panel scales would make every season look
    the same and hide the interannual range, which is the only thing a
    multi-season figure is for. Pass vmin/vmax to override.
    """
    import matplotlib.pyplot as plt

    if quantity not in QUANTITIES:
        raise ValueError(f"unknown quantity {quantity!r}; "
                         f"choose from {list(QUANTITIES)}")
    attr, title, cbar_label, cmap = QUANTITIES[quantity]
    legend_fontsize, tick_fontsize = _fonts(M, legend_fontsize, tick_fontsize)
    data = getattr(M, attr)                                  # (s, y, x)
    n_s = data.shape[0]
    n_cols = min(n_cols, n_s)
    n_rows = int(np.ceil(n_s / n_cols))
    if vmin is None:
        vmin = float(np.nanmin(data))
    if vmax is None:
        vmax = float(np.nanmax(data))

    proj = _projection(M)
    if panel_w is None:
        # Width from the projected aspect, plus a little room for the title.
        panel_w = max(panel_h * projected_aspect(M) * 1.30, 1.5)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(panel_w * n_cols, panel_h * n_rows),
                             subplot_kw={"projection": proj})
    axes = np.atleast_1d(axes).ravel()
    mesh = None
    for k in range(n_s):
        ax = axes[k]
        # Tick labels on the first column and last row only; every panel
        # labelled would be unreadable at this density.
        r, c = divmod(k, n_cols)
        sides = ([sd for sd, on in (("left", c == 0), ("bottom", r == n_rows - 1))
                  if on] or False)
        mesh = _draw_one(ax, M, data[k], vmin, vmax, cmap, labels=sides,
                         tick_fontsize=tick_fontsize)
        y = M.used[k]
        med = float(np.nanmedian(data[k]))
        unit = "h" if quantity == "hours" else "%"
        ax.set_title(f"{y}/{(y + 1) % 100:02d}\nmedian {med:,.0f} {unit}",
                     fontsize=10.5)
    for ax in axes[n_s:]:
        ax.set_visible(False)

    cb = fig.colorbar(mesh, ax=axes[:n_s].tolist(), orientation="horizontal",
                      fraction=0.035, pad=0.04, aspect=45)
    cb.set_label(cbar_label, fontsize=11.5)
    cb.ax.tick_params(labelsize=tick_fontsize)
    _site_legend(fig, fontsize=legend_fontsize, M=M)
    fig.suptitle(f"{precip_banner(M.args)}\n{title} — {M.args.region} region, "
                 f"{M.args.season_start[0]:02d}-{M.args.season_start[1]:02d} to "
                 f"{M.args.season_end[0]:02d}-{M.args.season_end[1]:02d}"
                 f"\n{_subtitle(M)}\n"
                 f"{'red star: the Utqiagvik ARM cell   |   ' if _site_on_map(M) else ''}"
                 f"shared colour scale across panels",
                 fontsize=12.5, y=0.995)
    return _save(fig, M, out_dir, f"map_{quantity}_by_season", dpi)


def fig_season_mean(M: MapAnalysis, quantity: str = "hours", out_dir=None,
                    dpi=350, vmin=None, vmax=None, height: float = 8.2,
                    figsize=None, legend_fontsize: float | None = None,
                    tick_fontsize: float | None = None):
    """The across-season mean at each cell, as one map.

    An unweighted mean over seasons, so every season counts once regardless of
    how many hours of it the archive holds -- consistent with the rest of the
    project, and the reason --min-season-coverage exists to keep a badly
    incomplete season out of it.
    """
    import matplotlib.pyplot as plt

    if quantity not in QUANTITIES:
        raise ValueError(f"unknown quantity {quantity!r}; "
                         f"choose from {list(QUANTITIES)}")
    attr, title, cbar_label, cmap = QUANTITIES[quantity]
    legend_fontsize, tick_fontsize = _fonts(M, legend_fontsize, tick_fontsize)
    data = getattr(M, f"{attr}_mean")
    unit = "h" if quantity == "hours" else "%"
    if vmin is None:
        vmin = float(np.nanmin(data))
    if vmax is None:
        vmax = float(np.nanmax(data))

    if figsize is None:
        # A wide canvas around a tall trapezoid is mostly whitespace; size the
        # canvas to the data instead, leaving margin for the title block.
        figsize = (max(height * projected_aspect(M) * 1.55, 4.2), height)
    fig, ax = plt.subplots(figsize=figsize,
                           subplot_kw={"projection": _projection(M)})
    mesh = _draw_one(ax, M, data, vmin, vmax, cmap, tick_fontsize=tick_fontsize)
    cb = fig.colorbar(mesh, ax=ax, orientation="horizontal", fraction=0.05,
                      pad=0.05, aspect=32)
    cb.set_label(f"mean {cbar_label}", fontsize=11.5)
    cb.ax.tick_params(labelsize=tick_fontsize)
    _site_legend(fig, fontsize=legend_fontsize, M=M)

    site = float(data[np.argwhere(M.site_mask)[0][0],
                      np.argwhere(M.site_mask)[0][1]])
    ax.set_title(
        f"{precip_banner(M.args)}\n{_wrap(title, 46)}\nmean over "
        f"{len(M.used)} seasons "
        f"({M.used[0]}/{(M.used[0]+1) % 100:02d}–"
        f"{M.used[-1]}/{(M.used[-1]+1) % 100:02d})   |   "
        f"{M.args.region} region"
        f"\n{_subtitle(M)}"
        f"\ndomain min {np.nanmin(data):,.0f} {unit}   median "
        f"{np.nanmedian(data):,.0f} {unit}   max {np.nanmax(data):,.0f} {unit}"
        + (f"   |   ARM cell {site:,.0f} {unit}" if _site_on_map(M) else ""),
        fontsize=11.0)
    return _save(fig, M, out_dir, f"map_{quantity}_season_mean", dpi)


def print_map_report(M: MapAnalysis) -> None:
    """Per-season domain statistics, and the ARM cell for cross-checking.

    The ARM-cell column is the tie to ``comparison_with_Genie_Obs.ipynb``: it
    must reproduce that notebook's liquid-containing hours for the same
    settings, which is what makes this map trustworthy rather than merely
    plausible.
    """
    iy, ix = np.argwhere(M.site_mask)[0]
    print(f"*** {precip_banner(M.args, mathtext=False)} ***")
    print(f"{M.args.region} region   |   {M.lat.min():.2f}-{M.lat.max():.2f} N, "
          f"{M.lon.min():.2f}-{M.lon.max():.2f} E   |   "
          f"{M.lat.size} x {M.lon.size} cells")
    print(f"season window {window_label(M.season_hours)}   |   "
          f"ARM cell ({M.site_lat:.2f} N, {M.site_lon:.2f} E)\n")
    print(f"{'season':<10}{'window':>8}" +
          "".join(f"{c:>10}" for c in
                  ("min h", "med h", "max h", "ARM h", "med %", "ARM %",
                   "ARM cld%")))
    for k, y in enumerate(M.used):
        h, f, c = M.hours[k], M.fraction_pct[k], M.cloudy_pct[k]
        print(f"{y}/{(y+1) % 100:02d}{'':<3}{M.season_hours[k]:>8,.0f}"
              f"{np.nanmin(h):>10,.0f}{np.nanmedian(h):>10,.0f}"
              f"{np.nanmax(h):>10,.0f}{h[iy, ix]:>10,.0f}"
              f"{np.nanmedian(f):>9.1f}%{f[iy, ix]:>9.1f}%{c[iy, ix]:>9.1f}%")
    print(f"\n{'mean':<10}{'':>8}{np.nanmin(M.hours_mean):>10,.0f}"
          f"{np.nanmedian(M.hours_mean):>10,.0f}{np.nanmax(M.hours_mean):>10,.0f}"
          f"{M.hours_mean[iy, ix]:>10,.0f}"
          f"{np.nanmedian(M.fraction_pct_mean):>9.1f}%"
          f"{M.fraction_pct_mean[iy, ix]:>9.1f}%"
          f"{M.cloudy_pct_mean[iy, ix]:>9.1f}%")


# ----------------------------------------------------------------------------
# Two-panel: mean fraction beside mean LWP of liquid-containing cloud
# ----------------------------------------------------------------------------
def fig_fraction_and_lwp(M: MapAnalysis, out_dir=None, dpi=None,
                         height: float = 7.6,
                         legend_fontsize: float | None = None,
                         tick_fontsize: float | None = None):
    """Season-mean liquid-containing fraction beside its mean LWP, per cell.

    Left: fraction of the season with liquid-containing cloud, as in
    :func:`fig_season_mean`. Right: mean LWP over those liquid-containing hours
    -- weighted by hours across seasons, so it is the mean over every such hour
    rather than a mean of season means. The pair separates HOW OFTEN a cell has
    liquid cloud from HOW MUCH liquid it holds when it does, which need not
    vary together across the domain.
    """
    import matplotlib.pyplot as plt

    legend_fontsize, tick_fontsize = _fonts(M, legend_fontsize, tick_fontsize)
    proj = _projection(M)
    asp = projected_aspect(M)
    panel_w = max(height * asp * 1.45, 4.0)
    fig, axes = plt.subplots(1, 2, figsize=(2 * panel_w + 0.6, height),
                             subplot_kw={"projection": proj})
    specs = (
        (M.fraction_pct_mean, "fraction of the season with liquid-containing "
                              "cloud [%]", FRACTION_CMAP),
        (M.lwp_mean_all, "mean LWP of liquid-containing cloud [g m$^{-2}$]",
         LWP_CMAP),
    )
    iy, ix = np.argwhere(M.site_mask)[0]
    for ax, (field, cbl, cmap) in zip(axes, specs):
        mesh = _draw_one(ax, M, field, float(np.nanmin(field)),
                         float(np.nanmax(field)), cmap, tick_fontsize=tick_fontsize)
        cb = fig.colorbar(mesh, ax=ax, orientation="horizontal", fraction=0.05,
                          pad=0.06, aspect=30)
        cb.set_label(cbl, fontsize=10.5)
        cb.ax.tick_params(labelsize=tick_fontsize)
        unit = "%" if cmap is FRACTION_CMAP else "g m$^{-2}$"
        arm_txt = (f"   |   ARM cell {field[iy, ix]:,.1f} {unit}" if _site_on_map(M) else "")
        ax.set_title(f"domain median {np.nanmedian(field):,.1f} {unit}{arm_txt}", fontsize=10)
    # Site legend in the gap between the two panels, hung just below the 72N
    # gridline (found from the axes transform, not guessed) so it clears the
    # data above while staying clear of the colourbars below.
    fig.canvas.draw()
    import cartopy.crs as ccrs
    central_lon = _central_lon(M.lon)
    x_proj, y_proj = axes[0].projection.transform_point(
        central_lon, 72.0, ccrs.PlateCarree())
    _, y_disp = axes[0].transData.transform((x_proj, y_proj))
    _, y_fig = fig.transFigure.inverted().transform((0.0, y_disp))
    pos0, pos1 = axes[0].get_position(), axes[1].get_position()
    x_fig = 0.5 * (pos0.x1 + pos1.x0)
    _site_legend(fig, loc=(x_fig, y_fig - 0.01), fontsize=legend_fontsize,
                 anchor_corner="upper center", M=M)
    fig.suptitle(f"{precip_banner(M.args)}\n"
                 f"Liquid-containing cloud: how often, and how much liquid — "
                 f"{M.args.region}, mean over {len(M.used)} seasons "
                 f"({M.used[0]}/{(M.used[0]+1) % 100:02d}–"
                 f"{M.used[-1]}/{(M.used[-1]+1) % 100:02d})\n{_subtitle(M)}",
                 fontsize=11.5, y=0.99)
    fig.subplots_adjust(top=0.86, bottom=0.04, left=0.04, right=0.98,
                        wspace=0.12)
    return _save(fig, M, out_dir, "map_fraction_and_lwp", dpi)


# ----------------------------------------------------------------------------
# One season, month by month: hours per day and mean LWP, with the ice edge
# ----------------------------------------------------------------------------
# Sea ice concentration contoured on every panel: the open-water edge and the
# start of full pack ice. The same construction plot_monthly_flux_maps.py uses
# for the turbulent-flux maps, with the levels this analysis classifies on.
ICE_EDGE_LEVELS = (0.05, 0.95)
ICE_EDGE_STYLES = ("--", "-")


# ``season=ALL_SEASONS`` draws figure 6 as the average over every season of the run.
ALL_SEASONS = "mean"


def monthly_means_over_seasons(M: MapAnalysis) -> tuple:
    """Figure 6's four fields averaged over every season in ``M.used``.

    Returns ``(fraction_pct, lwp_g_m2, siconc, n_valid)``, each ``(month, y, x)``,
    with the same conventions as figure 5 (fraction_pct_mean, lwp_mean_all):

        fraction_pct  mean over seasons of that month's fraction, so every
                      season counts equally
        lwp_g_m2      pooled: summed LWP over all liquid-containing hours of that
                      month in every season / number of those hours, so a season
                      with more liquid cloud counts for more
        siconc        MEDIAN over seasons of the monthly-mean concentration (0-1),
                      so that its 0.05 / 0.95 contours mark the typical (median)
                      position of those lines. A cell is above the contour level in
                      the median exactly when it is above it in more than half of
                      the seasons (for an odd number of seasons). Contours of the
                      MEAN concentration do not do this: concentration is bounded at
                      1, so a few low-ice years pull the mean below 0.95 far inside
                      the usual pack. Measured on Barrow, 2014/15-2024/25, November,
                      0.95 line: the mean field puts it 1.3-2.2 deg N of its median
                      position; the median field agrees to 0.02 deg.
        n_valid       valid hours summed over the seasons

    The per-season hour counts are recovered from the stored fraction
    (n_liquid = fraction/100 * n_valid), so no second data pass is needed.
    """
    # All inputs are (season, month, y, x).
    n_valid = np.asarray(M.month_n_valid, dtype=float)
    frac = np.asarray(M.month_fraction_pct, dtype=float)
    n_liq = np.nan_to_num(frac / 100.0 * n_valid)            # hours
    # lwp is NaN where a season-month had no liquid hour; its weight is 0 there.
    lwp_sum = (np.nan_to_num(M.month_lwp_mean) * n_liq).sum(axis=0)
    tot_liq = n_liq.sum(axis=0)
    lwp = np.where(tot_liq > 0, lwp_sum / np.where(tot_liq > 0, tot_liq, 1.0), np.nan)

    def season_mean(x):
        # Mean over the seasons that have data; NaN (land, for siconc) if none do.
        ok = np.isfinite(x)
        n = ok.sum(axis=0)
        return np.where(n > 0, np.where(ok, x, 0.0).sum(axis=0) / np.maximum(n, 1), np.nan)

    def season_median(x):
        # Median over the seasons that have data; NaN where none do (land).
        out = np.full(x.shape[1:], np.nan)
        some = np.isfinite(x).any(axis=0)
        out[some] = np.nanmedian(x[:, some], axis=0)
        return out

    return (season_mean(frac), lwp,
            season_median(np.asarray(M.month_siconc_mean, dtype=float)), n_valid.sum(axis=0))


def fig_season_monthly_maps(M: MapAnalysis, season, out_dir=None,
                            dpi=None, panel_h: float = 3.9,
                            ice_levels=ICE_EDGE_LEVELS,
                            legend_fontsize: float | None = None,
                            tick_fontsize: float | None = None):
    """Two rows by month for ONE season: liquid hours per day, and mean LWP.

    ``season`` is a season start year, or ``ALL_SEASONS`` ("mean") for the
    average over every season of the run (see monthly_means_over_seasons). The
    ice contours then mark the median position of each line over the seasons
    (contours of the season-median concentration), and the legend says so.

    Top row: fraction of the month with liquid-containing cloud overhead, per
    cell, on the same black-to-white scale as the season maps -- a partly
    sampled month reads as a rate rather than a shortfall. Bottom row: mean
    LWP over those hours, on the white-to-blue scale. Each row has one colour
    scale across its months.

    On every panel, the monthly-mean sea ice concentration contoured at
    ``ice_levels`` -- dashed where open water gives way to ice, solid where
    full pack ice begins -- in ``ICE_EDGE_COLOR`` with a white halo, chosen to
    read on both the grey and the blue map. The classes in this project are cut
    at the same concentrations, so the lines are the boundaries between open
    ocean, marginal ice zone and sea ice as the season freezes up.
    """
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs

    legend_fontsize, tick_fontsize = _fonts(M, legend_fontsize, tick_fontsize)
    months = list(M.months)
    n_m = len(months)
    if season == ALL_SEASONS:
        frac, lwp, sic, nv = monthly_means_over_seasons(M)      # each (m, y, x)
        y0, y1 = M.used[0], M.used[-1]
        when = (f"the {len(M.used)}-season average, {y0}/{(y0 + 1) % 100:02d} to "
                f"{y1}/{(y1 + 1) % 100:02d}")
        stem = "map_monthly_allSeasons"
        ice_word = "median sea ice concentration"
    else:
        if season not in M.used:
            raise ValueError(f"season {season} not in this run: {M.used}")
        si = M.used.index(season)
        frac = M.month_fraction_pct[si]           # (m, y, x)
        lwp = M.month_lwp_mean[si]
        sic = M.month_siconc_mean[si]
        nv = M.month_n_valid[si]
        when = f"through the {season}/{(season + 1) % 100:02d} season"
        stem = f"map_monthly_{season}"
        ice_word = "sea ice concentration"

    proj = _projection(M)
    panel_w = max(panel_h * projected_aspect(M) * 1.25, 1.6)
    fig, axes = plt.subplots(2, n_m, figsize=(panel_w * n_m + 0.8,
                                              2 * panel_h + 1.6),
                             subplot_kw={"projection": proj}, squeeze=False)
    rows = (
        (frac, "fraction of the month with liquid-containing cloud [%]",
         FRACTION_CMAP),
        (lwp, "mean LWP of liquid-containing cloud [g m$^{-2}$]", LWP_CMAP),
    )
    pc = ccrs.PlateCarree()
    fig.subplots_adjust(top=0.87, bottom=0.08, left=0.03, right=0.93,
                        hspace=0.16, wspace=0.05)
    for r, (data, cbl, cmap) in enumerate(rows):
        vmin, vmax = float(np.nanmin(data)), float(np.nanmax(data))
        mesh = None
        for j, m in enumerate(months):
            ax = axes[r, j]
            sides = ([sd for sd, on in (("left", j == 0), ("bottom", r == 1))
                      if on] or False)
            mesh = _draw_one(ax, M, data[j], vmin, vmax, cmap, labels=sides,
                             tick_fontsize=tick_fontsize)
            ice = sic[j]
            if np.isfinite(ice).any():
                frame, x_deg = _lon_frame(M.lon)
                cs = ax.contour(x_deg, M.lat, ice, levels=list(ice_levels),
                                colors=ICE_EDGE_COLOR, linewidths=1.2,
                                linestyles=list(ICE_EDGE_STYLES),
                                transform=frame, zorder=5)
                cs.set_path_effects(_halo(2.8))
            if r == 0:
                # Days of the month with data, so a short month is visible
                # (summed over the seasons for the multi-season average).
                days = float(np.nanmax(nv[j])) / 24.0
                ax.set_title(f"{calendar.month_abbr[m]}\n({days:.0f} days)",
                             fontsize=10)
        # A dedicated colourbar axes beside the row: letting colorbar() steal
        # space from six cartopy axes put it on top of the last panel.
        fig.canvas.draw()
        bb = axes[r, -1].get_position()
        cax = fig.add_axes([bb.x1 + 0.012, bb.y0, 0.012, bb.height])
        cb = fig.colorbar(mesh, cax=cax)
        cb.set_label(cbl, fontsize=9.5)
        cb.ax.tick_params(labelsize=tick_fontsize)

    _site_legend(fig, loc=(0.985, 0.005), fontsize=legend_fontsize, M=M)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0], [0], color=ICE_EDGE_COLOR, lw=1.2,
                       ls=ICE_EDGE_STYLES[0], path_effects=_halo(2.8)),
                Line2D([0], [0], color=ICE_EDGE_COLOR, lw=1.2,
                       ls=ICE_EDGE_STYLES[1], path_effects=_halo(2.8))],
               [f"{ice_word} {ice_levels[0]:g} (ice edge)",
                f"{ice_word} {ice_levels[1]:g} (full pack ice)"],
               loc="lower left", bbox_to_anchor=(0.01, 0.005),
               fontsize=legend_fontsize, framealpha=0.95, ncol=2)
    fig.suptitle(f"{precip_banner(M.args)}\n"
                 f"Liquid-containing cloud{', ' if season == ALL_SEASONS else ' '}{when}"
                 f" — {M.args.region}"
                 f"\n{_subtitle(M)}", fontsize=11.5, y=0.995)
    return _save(fig, M, out_dir, stem, dpi)


# ----------------------------------------------------------------------------
# The same maps sized for a printed page (supplementary-information figure)
# ----------------------------------------------------------------------------
# Serif faces tried in order. STIXGeneral ships with matplotlib, so the last one
# always exists: Casper has no Times New Roman, and a redraw there uses it or one
# of the other Times look-alikes. Redraw on the laptop to get Times New Roman.
PRINT_FONTS = ("Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral")


def _print_font() -> str:
    """The first of PRINT_FONTS that is installed."""
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next(name for name in PRINT_FONTS if name in installed)


def _full_extent_m(M) -> tuple:
    """``(x0, x1, y0, y1)`` of the whole box in projected metres.

    Sampled along the whole boundary. ``set_extent`` (used by _draw_one) ended up
    with the limits of the box's CORNERS here, and the southern edge is an arc that
    bulges below its corners: for 65-80N, 180-140W the panels stopped at 65.4N in
    the middle.
    """
    frame, x_deg = _lon_frame(M.lon)
    x_edge, y_edge = _cell_edges(x_deg), _cell_edges(M.lat)
    lo = np.linspace(x_edge.min(), x_edge.max(), 201)           # degrees
    la = np.linspace(y_edge.min(), y_edge.max(), 201)           # degrees
    LO = np.concatenate([lo, lo, np.full(201, lo[0]), np.full(201, lo[-1])])
    LA = np.concatenate([np.full(201, la[0]), np.full(201, la[-1]), la, la])
    xy = _projection(M).transform_points(frame, LO, LA)
    return (float(xy[:, 0].min()), float(xy[:, 0].max()),
            float(xy[:, 1].min()), float(xy[:, 1].max()))


def fig_monthly_maps_print(M: MapAnalysis, season=ALL_SEASONS, n_cols: int = 3,
                           width_in: float = 6.5, fontsize_pt: float = 10.0,
                           max_height_in: float = 8.0, ice_levels=ICE_EDGE_LEVELS):
    """Figure 6 at its final printed size, with every label at ``fontsize_pt``.

    (a) the cloud-fraction maps, then (b) the mean-LWP maps, each a block of
    ``n_cols`` panels per row. The data are those of fig_season_monthly_maps.

    ``width_in`` is the text width of the page: 6.5 in is 8.5 x 11 in paper with
    1 in margins. A 10 pt label is 10 pt on paper ONLY if the image is placed at
    this width, so the figure must be saved without bbox_inches="tight" (which
    changes its size) and not be resized in Word. ``n_cols=6`` gives the 2 x 6
    layout; at 6.5 in its panels are under 0.9 in wide.

    ``max_height_in`` leaves about 1 in of a 9 in text block for the caption. A tall,
    narrow box (barrow) reaches it first; its panels shrink and are centred.

    There is no title: the filters, the period and the domain belong in the
    caption. The month is written in each panel's empty top-left corner (the
    box narrows northward on this projection), which saves a row of titles.
    """
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    months = list(M.months)
    n_m = len(months)
    if season == ALL_SEASONS:
        frac, lwp, sic, _ = monthly_means_over_seasons(M)        # each (m, y, x)
        ice_word = "median concentration"
    else:
        if season not in M.used:
            raise ValueError(f"season {season} not in this run: {M.used}")
        si = M.used.index(season)
        frac, lwp, sic = (M.month_fraction_pct[si], M.month_lwp_mean[si],
                          M.month_siconc_mean[si])
        ice_word = "concentration"

    # --- layout, in inches, so that text and panels cannot collide -----------
    em = fontsize_pt / 72.0                           # one font height, in
    n_rows = int(np.ceil(n_m / n_cols))               # rows per block
    gap = 0.06                                        # between panels
    left, right = 3.2 * em, 4.6 * em                  # latitude labels; colour bar
    x0, x1, y0, y1 = _full_extent_m(M)
    panel_w = (width_in - left - right - (n_cols - 1) * gap) / n_cols
    panel_h = panel_w * (y1 - y0) / (x1 - x0)
    head, lon_h, legend_h = 1.5 * em, 1.7 * em, 2.0 * em
    # Height left for one block's panels on a page of max_height_in.
    room_h = ((max_height_in - legend_h) / 2 - head - lon_h - (n_rows - 1) * gap) / n_rows
    if panel_h > room_h:
        shrunk_w = panel_w * room_h / panel_h
        left += 0.5 * n_cols * (panel_w - shrunk_w)      # keep the block centred
        panel_w, panel_h = shrunk_w, room_h
    block_h = n_rows * panel_h + (n_rows - 1) * gap
    # The full colour-bar label is about 2.4 in long at 10 pt.
    frac_label = ("Liquid-containing cloud fraction (%)" if block_h > 17 * em
                  else "Cloud fraction (%)")
    blocks = (
        ("(a)", frac, frac_label, FRACTION_CMAP),
        ("(b)", lwp, "Mean LWP (g m$^{-2}$)", LWP_CMAP),
    )
    height_in = 2 * (head + block_h + lon_h) + legend_h

    frame, x_deg = _lon_frame(M.lon)
    halo_text = _halo(2.0)
    font = _print_font()
    style = {"font.family": [font], "mathtext.fontset": "stix",
             "font.size": fontsize_pt}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(width_in, height_in))

        def box(x_in, top_in, w_in, h_in):
            """Inches from the left and from the TOP -> matplotlib's axes box."""
            return [x_in / width_in, 1 - (top_in + h_in) / height_in,
                    w_in / width_in, h_in / height_in]

        for b, (letter, data, label, cmap) in enumerate(blocks):
            top = b * (head + block_h + lon_h) + head            # of the block's maps
            vmin, vmax = float(np.nanmin(data)), float(np.nanmax(data))
            fig.text(left / width_in, 1 - (top - 0.35 * em) / height_in, letter,
                     ha="left", va="bottom", fontweight="bold")
            for j, m in enumerate(months):
                r, c = divmod(j, n_cols)
                ax = fig.add_axes(box(left + c * (panel_w + gap),
                                      top + r * (panel_h + gap), panel_w, panel_h),
                                  projection=_projection(M))
                lowest = j + n_cols >= n_m                       # nothing below it
                sides = [sd for sd, on in (("left", c == 0), ("bottom", lowest)) if on]
                mesh = _draw_one(ax, M, data[j], vmin, vmax, cmap,
                                 labels=sides or False, tick_fontsize=fontsize_pt,
                                 line_scale=0.65, star_size_pt=8.0, label_color="black",
                                 label_font=font)
                ax.set_xlim(x0, x1)
                ax.set_ylim(y0, y1)
                if np.isfinite(sic[j]).any():
                    cs = ax.contour(x_deg, M.lat, sic[j], levels=list(ice_levels),
                                    colors=ICE_EDGE_COLOR, linewidths=1.1,
                                    linestyles=list(ICE_EDGE_STYLES),
                                    transform=frame, zorder=5)
                    cs.set_path_effects(_halo(2.0))
                ax.text(0.03, 0.97, calendar.month_abbr[m], transform=ax.transAxes,
                        ha="left", va="top", path_effects=halo_text, zorder=7)
            cax = fig.add_axes(box(left + n_cols * panel_w + (n_cols - 1) * gap + 0.08,
                                   top, 0.11, block_h))
            cb = fig.colorbar(mesh, cax=cax)
            cb.set_label(label, fontsize=fontsize_pt, labelpad=2)
            cb.ax.tick_params(labelsize=fontsize_pt, length=2.5, pad=2)

        handles = [Line2D([0], [0], color=ICE_EDGE_COLOR, lw=1.1, ls=ls)
                   for ls in ICE_EDGE_STYLES]
        names = [f"ice edge ({ice_word} {ice_levels[0]:g})",
                 f"full pack ice ({ice_word} {ice_levels[1]:g})"]
        if _site_on_map(M):
            handles.append(Line2D([0], [0], marker="*", ms=8, mfc="red", mec="white",
                                  mew=0.6, ls="none"))
            names.append("Utqia\u0121vik")
        fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 0.0),
                   ncol=3, fontsize=fontsize_pt, frameon=False, borderpad=0.2,
                   handlelength=1.8, handletextpad=0.4, columnspacing=1.2)
    return fig
