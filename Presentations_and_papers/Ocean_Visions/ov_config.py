#!/usr/bin/env python3
"""One place that says WHICH domain, WHICH years and WHERE the ERA5 data is.

Every make_era5_*.py script and ocean_visions_figures.ipynb takes these from
here, so the same code runs unchanged on the laptop and on NCAR Casper. This is
the Ocean Visions counterpart of PRISM's ``prism_paths.py``.

WHERE THE ERA5 DATA COMES FROM
==============================
    Casper    storage="glade": the NCAR copy of ERA5 on disk at
              /gdex/data/d633000 (GDEX dataset d633000, formerly RDA ds633.0).
              It is read in place. Nothing is downloaded, and only decoded
              chunks are cached, in scratch.
    Laptop    storage="local": the files already in
              ERA5/surface_energy_budget/data/<region>/. A domain that is not on
              disk stops with an error; it never triggers a download.
              storage="s3" streams the public AWS mirror of the same archive,
              but its chunk cache grows on this disk (ERA5_CACHE moves it).

CHANGING THE DOMAIN OR THE YEARS
================================
Highest priority first:

    1. Command line   python make_era5_hour_count_csvs.py --box 82 -175 65 -110 --years 2014-2024
    2. Environment    OV_REGION, OV_YEARS, OV_STORAGE
    3. The settings block just below this docstring

A domain is any of:

    a name in era5_seb_variables.REGIONS   "barrow", "arctic_circle", ...
    an inline box "box:N,W,S,E"            "box:82,-175,65,-110"
    --box N W S E on the command line      (--region-name to name it)

Longitudes run from -180 to 180. West > east means the box crosses the dateline:
"box:75,170,65,-170" runs from 170 E across 180 to 170 W. To keep a domain under
a name, add one line to era5_seb_variables.REGIONS; the downloader,
run_analysis.py and submit.sh then all see it as well.

Years are season START years: 2014 means 1 Oct 2014 - 31 Mar 2015. The grammar
is that of --years everywhere: "2023", "2014-2024" or "2014,2016-2018".

WHERE THE OUTPUT GOES
=====================
Each run writes to its own folder, so a new domain can never overwrite the files
already delivered to collaborators:

    Barrow, 2014-2024, local files, on the laptop     beside this file, as always
    anything else on the laptop                       domain_runs/<domain>_<span>/
    anything on Casper                                /glade/work/$USER/era5_results/<domain>_<span>/

OV_RESULTS_ROOT moves the last two (RESULTS_ROOT, set by setup_casper.sh, is
honoured too). --results-dir does the same for one command.

The run folder's name is <domain>_<span> plus a tag for each non-default
setting: "_supercooled" (cloud-temperature filter on) and, for changed
clear-sky / ice-only definitions, e.g. "_ice-tcc0p95-frac0p99-tp0p01-adj"
(scene_definitions.py). Products sit below it: era5_hour_count_csv/,
era5_hourly_values_csv_areaWeighted/, era5_monthly_maps/, ...

REDRAWING FROM A RUN THAT IS ALREADY MADE (e.g. one copied from Casper)
=======================================================================
Every script with --plot-only redraws its figures from the CSV/netCDF files of
a finished run, without reading ERA5. Point it at the run with --results-dir:

    python make_era5_precip_filter_sensitivity.py --plot-only
        --results-dir ~/Downloads/Rui-region_2024_20261130T231802Z
        --region Rui-region --years 2024 --supercooled-only on
    (one command, written over three lines)

--results-dir takes either the job folder submit.sh made (the one holding
Rui-region_2024_2025_supercooled/) or that run folder itself. --region, --years,
--supercooled-only and any --clear-*/--ice-* options must be the ones the run was
made with: together they name the run folder. If they do not match, the error
lists the run folders that ARE there and the settings their names imply. With
--plot-only the local-data check is skipped, since no ERA5 is read.
--out-dir instead names one product folder directly.

THE OPTIONS EVERY SCRIPT TAKES (add_run_args)
=============================================
    --region NAME | box:N,W,S,E   domain (default: the settings block below)
    --box N W S E                 custom box; --region-name NAME names it
    --years SPEC                  season start years: 2024, 2014-2024, 2014,2016
    --storage local|external|glade|ncar|s3|aws   where ERA5 is read from
    --supercooled-only auto|on|off   keep only liquid with cloud temperature < 0 C
                                  (auto: on for GDEX/S3, off for local files)
    --results-dir DIR             where run folders are written and read (above)
    --clear-tcc-max, --clear-tcc-le, --clear-lwp-max, --clear-iwp-max,
    --ice-tcc-min, --ice-fraction-min, --ice-tp-max, --ice-adjacent-hour
                                  clear-sky and ice-only definitions
                                  (scene_definitions.py; default = Figure 7)
Each script's own options are listed in its docstring and in --help.

Run ``python ov_config.py`` to print what the current settings resolve to.
"""

from __future__ import annotations

import argparse
import atexit
import getpass
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# ----------------------------------------------------------------------------
# Settings: change the domain and the years here
# ----------------------------------------------------------------------------
# Used when neither the command line nor the environment names them.
DOMAIN = "barrow"       # a REGIONS name, or "box:N,W,S,E"
YEARS = "2014-2024"     # season START years: 2014/15 .. 2024/25
# How class averages weight grid cells, with the same choices as --cell-weighting
# in plot_lwp_histogram_by_surface_class.py:
#   "area"    : cos(latitude), so an average is per unit AREA of the class
#   "uniform" : every grid cell equal, so an average is per GRID CELL
# Plain cell-hour COUNTS (make_era5_hour_count_csvs.py) are never weighted.
CELL_WEIGHTING = os.environ.get("OV_CELL_WEIGHTING") or "area"
# Keep only SUPERCOOLED liquid-containing clouds: drop liquid-containing (and
# liquid-only) cell-hours whose liquid-weighted cloud temperature is not below
# 0 deg C. Cloud temperature comes from the 23-level pressure archive (t, clwc);
# see cloud_temp_filter.py. Choices:
#   "auto" : on when ERA5 comes from GDEX or S3 (every season has pressure
#            levels), off for the local archive (complete pressure levels only for
#            2024/25 and 2025/26)
#   "on"   : always (stops if any wanted hour has no pressure-level data)
#   "off"  : never
SUPERCOOLED_ONLY = os.environ.get("OV_SUPERCOOLED_ONLY") or "auto"
_SUPERCOOLED_CHOICES = ("auto", "on", "off")
# Storage choices that hold only part of the pressure-level record.
_PARTIAL_PRESSURE_STORAGE = ("local", "external")

# ----------------------------------------------------------------------------
# The record the existing Ocean Visions files describe. Only this combination
# writes beside this script; see RunConfig.is_baseline.
# ----------------------------------------------------------------------------
BASELINE_DOMAIN = "barrow"
BASELINE_YEARS = tuple(range(2014, 2025))

GRID_DEG = 0.25                 # deg, ERA5 single-level and pressure-level grid
REFERENCE_CELLS = 41 * 61       # Barrow, which block_hours=720 was sized for
MAX_BLOCK_HOURS = 720           # h, the analysis modules' default block


# ----------------------------------------------------------------------------
# Which machine are we on? Same rule as PRISM's prism_paths.py
# ----------------------------------------------------------------------------
_VALID_SYSTEMS = ("casper", "laptop")


def _detect_system() -> str:
    """Return "casper" or "laptop": OV_SYSTEM if set, else whether /glade exists."""
    override = os.environ.get("OV_SYSTEM", "").strip().lower()
    if override:
        if override not in _VALID_SYSTEMS:
            raise ValueError(f"OV_SYSTEM={override!r} is not one of {_VALID_SYSTEMS}")
        return override
    # /glade is mounted on every NCAR HPC node (login, compute, OnDemand Jupyter)
    return "casper" if Path("/glade").is_dir() else "laptop"


SYSTEM = _detect_system()
ON_CASPER = SYSTEM == "casper"
USER = getpass.getuser()

# ----------------------------------------------------------------------------
# Paths. REPO_ROOT comes from this file's location rather than a search for
# .git, because a tree copied by sync_to_casper.sh has no .git.
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("OV_REPO_ROOT") or HERE.parents[1])
SEB_DIR = REPO_ROOT / "ERA5" / "surface_energy_budget"
if str(SEB_DIR) not in sys.path:
    sys.path.insert(0, str(SEB_DIR))

DEFAULT_STORAGE = "glade" if ON_CASPER else "local"
_default_results = (Path(f"/glade/work/{USER}/era5_results") if ON_CASPER
                    else HERE / "domain_runs")
RESULTS_ROOT = Path(os.environ.get("OV_RESULTS_ROOT")
                    or os.environ.get("RESULTS_ROOT")
                    or _default_results)

# ----------------------------------------------------------------------------
# Casper job environment. setup_casper.sh writes the same values to
# ~/.era5_casper_env for PBS jobs; setting them here as well means a script
# started from an OnDemand Jupyter session behaves the same way. setdefault, so
# anything already exported wins. This must run before numpy is imported, so
# the scripts import this module first.
# ----------------------------------------------------------------------------
if ON_CASPER:
    _scratch = Path(os.environ.get("SCRATCH") or f"/glade/derecho/scratch/{USER}")
    os.environ.setdefault("ERA5_SOURCE", "glade")           # never fall back to the network
    # The default ~/.cache would fill the 50 GB home quota.
    os.environ.setdefault("ERA5_CACHE", str(_scratch / "era5_cache"))
    os.environ.setdefault("MPLCONFIGDIR", str(_scratch / "mplconfig"))
    os.environ.setdefault("CARTOPY_DATA_DIR", f"/glade/work/{USER}/cartopy_data")
    # PBS exports NCPUS, the cores this job is charged for. Without a cap, numpy
    # starts one thread per physical core of a node shared with other jobs.
    _ncpus = os.environ.get("NCPUS")
    # Peak memory in the job log, so that --mem can be set from a measurement.
    # ru_maxrss is in kB on Linux. resource is imported here because this block
    # only runs on Casper.
    if os.environ.get("PBS_JOBID"):
        import resource

        atexit.register(lambda: print(
            "  peak memory of this process: "
            f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:.2f} GB",
            flush=True))
    if _ncpus:
        for _var in ("ERA5_WORKERS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "MKL_NUM_THREADS"):
            os.environ.setdefault(_var, _ncpus)


# ----------------------------------------------------------------------------
# The spatial domain
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Domain:
    """A named latitude-longitude box, in the CDS [N, W, S, E] order."""

    name: str
    north_deg: float
    west_deg: float
    south_deg: float
    east_deg: float

    @property
    def crosses_dateline(self) -> bool:
        return self.west_deg > self.east_deg

    @property
    def n_lat(self) -> int:
        """Grid latitudes inside the box, assuming the box edges are on the grid."""
        return math.floor((self.north_deg - self.south_deg) / GRID_DEG + 1e-9) + 1

    @property
    def n_lon(self) -> int:
        """Grid longitudes inside the box; 1440 for a full circle."""
        span_deg = self.east_deg - self.west_deg
        if self.crosses_dateline:
            span_deg += 360.0
        return min(math.floor(span_deg / GRID_DEG + 1e-9) + 1, 1440)

    @property
    def n_cells(self) -> int:
        return self.n_lat * self.n_lon

    def describe(self) -> str:
        """'70-80 N, 165-150 W', or the mixed form when a box spans hemispheres."""

        def span(a: float, b: float, pos: str, neg: str) -> str:
            if a * b >= 0 and (a != 0 or b != 0):
                return f"{abs(a):g}-{abs(b):g} {pos if max(a, b) > 0 else neg}"
            return (f"{abs(a):g} {pos if a >= 0 else neg}"
                    f" to {abs(b):g} {pos if b >= 0 else neg}")

        return (f"{span(self.south_deg, self.north_deg, 'N', 'S')}, "
                f"{span(self.west_deg, self.east_deg, 'E', 'W')}")


def _slug(north_deg: float, west_deg: float, south_deg: float, east_deg: float) -> str:
    """box_82N_175W_65N_110W: safe in a filename and in a PBS -v list."""

    def one(value: float, pos: str, neg: str) -> str:
        return f"{abs(value):g}".replace(".", "p") + (pos if value >= 0 else neg)

    return (f"box_{one(north_deg, 'N', 'S')}_{one(west_deg, 'E', 'W')}"
            f"_{one(south_deg, 'N', 'S')}_{one(east_deg, 'E', 'W')}")


def _validate_box(north_deg: float, west_deg: float, south_deg: float, east_deg: float) -> None:
    """Fail here with a clear message rather than deep inside the reader."""
    if not -90.0 <= south_deg < north_deg <= 90.0:
        raise SystemExit(f"bad domain: need -90 <= S < N <= 90, got N={north_deg} S={south_deg}")
    if not (-180.0 <= west_deg <= 180.0 and -180.0 <= east_deg <= 180.0):
        raise SystemExit(f"bad domain: longitudes must be in -180..180, got W={west_deg} E={east_deg}")
    if west_deg == east_deg:
        raise SystemExit(f"bad domain: W and E are both {west_deg}")


def resolve_domain(spec: str | None = None, box=None, name: str | None = None) -> Domain:
    """Turn a domain request into a Domain the analysis modules can look up.

    An inline box is registered in ``era5_seb_variables.REGIONS`` under a plain
    name, so everything downstream (file names, ``region_box``, the
    ``<region>_pressure`` archives) handles it the same way as a named region.
    """
    import era5_seb_variables as v  # needs SEB_DIR on sys.path, done above

    if box is None and spec is not None and str(spec).startswith("box:"):
        try:
            box = [float(x) for x in str(spec)[4:].split(",")]
        except ValueError:
            raise SystemExit(f"bad domain {spec!r}: use box:N,W,S,E") from None
        if len(box) != 4:
            raise SystemExit(f"bad domain {spec!r}: use box:N,W,S,E")
    if box is not None:
        north_deg, west_deg, south_deg, east_deg = (float(x) for x in box)
        _validate_box(north_deg, west_deg, south_deg, east_deg)
        region_name = name or _slug(north_deg, west_deg, south_deg, east_deg)
        v.REGIONS[region_name] = v.Region(north_deg, west_deg, south_deg, east_deg,
                                          f"custom box {region_name}")
        return Domain(region_name, north_deg, west_deg, south_deg, east_deg)
    try:
        r = v.get_region(str(spec))
    except (KeyError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    return Domain(str(spec), r.north_deg, r.west_deg, r.south_deg, r.east_deg)


# ----------------------------------------------------------------------------
# Output naming
# ----------------------------------------------------------------------------
def span_tag(seasons) -> str:
    """The years part of a file name: 2014_2025 for 2014/15 .. 2024/25.

    A non-contiguous selection also states its season count, so that
    "2016,2020" cannot be mistaken for every season from 2016 to 2021.
    """
    seasons = sorted(int(y) for y in seasons)
    tag = f"{seasons[0]}_{seasons[-1] + 1}"
    if seasons[-1] - seasons[0] + 1 != len(seasons):
        tag += f"_{len(seasons)}seasons"
    return tag


# ----------------------------------------------------------------------------
# One complete run: what, when, where from
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class RunConfig:
    domain: Domain
    years: tuple[int, ...]
    storage: str
    # True: liquid-containing statistics keep only cloud temperature < 0 deg C.
    supercooled_only: bool = False
    # Clear-sky and ice-only thresholds (scene_definitions.SceneDefinitions);
    # None = the defaults (Figure 7).
    scenes: object = None
    # --results-dir: the folder that holds this run's folder (or the run folder
    # itself). None = RESULTS_ROOT, or beside this file for the Barrow baseline.
    results_dir: Path | None = None

    @property
    def is_baseline(self) -> bool:
        """The local Barrow record behind the delivered collaborator files.

        Remote storage does not count. tp there is rebuilt from mtpr and differs
        from the CDS field at GRIB packing precision, so a re-run could change
        those files slightly while appearing to reproduce them. A supercooled-only
        run is a different population, so it never writes over those files either.
        """
        return (not ON_CASPER and self.storage == "local" and not self.supercooled_only
                and self.scenes_are_default and self.results_dir is None
                and self.domain.name == BASELINE_DOMAIN and self.years == BASELINE_YEARS)

    @property
    def tag(self) -> str:
        # "_supercooled" keeps filtered output in its own folder, so it can never
        # be mistaken for (or replace) the unfiltered tables.
        suffix = "_supercooled" if self.supercooled_only else ""
        # Non-default clear-sky / ice-only definitions get their own folder too,
        # e.g. "_ice-tcc0p95-frac0p99-tp0p01-adj" (scene_definitions.tag).
        if self.scenes is not None:
            suffix += self.scenes.tag()
        return f"{self.domain.name}_{span_tag(self.years)}{suffix}"

    @property
    def scenes_are_default(self) -> bool:
        return self.scenes is None or self.scenes.is_default()

    @property
    def block_hours(self) -> int:
        """Hours streamed per block, scaled so memory stays at the Barrow footprint.

        One block holds block_hours x n_cells x ~15 float64 temporaries. This is
        the same rule as aws_pipeline/run_analysis.py, capped at the modules'
        default. OV_BLOCK_HOURS overrides.
        """
        raw = os.environ.get("OV_BLOCK_HOURS")
        if raw:
            return int(raw)
        scaled = int(MAX_BLOCK_HOURS * REFERENCE_CELLS / self.domain.n_cells) // 24 * 24
        return min(MAX_BLOCK_HOURS, max(24, scaled))

    def settings(self) -> dict:
        """The run-specific options to merge into a script's science settings."""
        return dict(region=self.domain.name, years=self.years, storage=self.storage,
                    block_hours=self.block_hours, supercooled_only=self.supercooled_only,
                    scenes=self.scenes)

    def out_dir(self, product: str) -> Path:
        """Folder for one product, e.g. out_dir("era5_hour_count_csv")."""
        if self.is_baseline:
            return HERE / product
        return self.run_folder() / product

    def run_folder(self) -> Path:
        """<results root>/<tag>, or --results-dir itself when it IS the run folder."""
        if self.results_dir is not None:
            d = Path(self.results_dir).expanduser()
            return d if d.name == self.tag else d / self.tag
        return RESULTS_ROOT / self.tag

    def require_run_folder(self) -> None:
        """Stop with a useful message when the run folder to READ is not there.

        Lists the run folders that do exist and the settings their names imply,
        so a mismatch (most often --supercooled-only, whose default differs
        between the laptop and Casper) is easy to fix.
        """
        folder = self.run_folder()
        if folder.is_dir():
            return
        parent = folder.parent
        found = sorted(p.name for p in parent.iterdir()
                       if p.is_dir() and any(c.name.startswith("era5_") for c in p.iterdir())
                       ) if parent.is_dir() else []
        hints = []
        for name in found:
            bits = []
            if "_supercooled" in name:
                bits.append("--supercooled-only on")
            if "_clear-" in name or "_ice-" in name:
                bits.append("the --clear-*/--ice-* options in its name (see scene_definitions.py)")
            hints.append(f"    {name}" + (f"   (needs {'; '.join(bits)})" if bits else ""))
        raise SystemExit(
            f"No run folder {folder.name!r} in {parent}.\n"
            "Its name comes from --region, --years, --supercooled-only and the scene options.\n"
            + ("Run folders found there:\n" + "\n".join(hints) if hints
               else "No run folders found there (they hold era5_* product folders)."))

    def source_text(self) -> str:
        """Where the data came from, in words, for readME files."""
        if self.storage in ("local", "external"):
            return "the Copernicus Climate Data Store"
        return "the NSF NCAR copy of ERA5 (GDEX dataset d633000, formerly RDA ds633.0)"

    def report(self) -> str:
        d = self.domain
        return (f"  domain  {d.name}: {d.describe()}, {d.n_lat} x {d.n_lon} = {d.n_cells:,} cells\n"
                f"  seasons {self.years[0]}/{(self.years[0] + 1) % 100:02d} .. "
                f"{self.years[-1]}/{(self.years[-1] + 1) % 100:02d} ({len(self.years)})\n"
                f"  data    storage={self.storage} on {SYSTEM}; block_hours {self.block_hours}\n"
                f"  filter  supercooled only (cloud temperature < 0 C): "
                f"{'ON' if self.supercooled_only else 'off'}"
                + ("" if self.scenes is None else
                   "\n  scenes  " + ("defaults (Figure 7)" if self.scenes.is_default() else
                                    "CHANGED: clear sky " + self.scenes.clear_text()
                                    + " | ice only " + self.scenes.ice_text())))


def warn_if_login_node() -> None:
    """Warn when analysis is started outside a PBS job on Casper.

    NCAR terminates login-node processes that use excessive CPU, more than a few
    GB of memory or excessive I/O, and emails the user. The policy advises batch
    or interactive jobs instead:
    https://ncar-hpc-docs.readthedocs.io/en/latest/compute-systems/casper/casper-use-policies/
    PBS sets PBS_JOBID inside a job, which includes OnDemand Jupyter sessions.
    """
    if ON_CASPER and not os.environ.get("PBS_JOBID"):
        print("  !! No PBS job found: this looks like a Casper login node, where heavy\n"
              "  !! processes are terminated automatically. GDEX is readable from a login\n"
              "  !! node, but run these passes with submit.sh or in an OnDemand session.",
              file=sys.stderr, flush=True)


def _check_local_data(domain: Domain, storage: str) -> None:
    """A domain that is not on disk is pointed at GDEX, never downloaded."""
    if storage == "local" and not (SEB_DIR / "data" / domain.name).is_dir():
        raise SystemExit(
            f"Domain {domain.name!r} ({domain.describe()}) is not on this disk under "
            f"{SEB_DIR / 'data'}.\nNothing is downloaded automatically. Either run on "
            "Casper, where storage=glade reads GDEX d633000 in place, or pass\n"
            "--storage s3 to stream the AWS mirror (its chunk cache grows on this disk).")


def supercooled_only_for(storage: str, setting: str | None = None) -> bool:
    """Whether the supercooled-only filter applies, from auto | on | off.

    ``setting`` falls back to OV_SUPERCOOLED_ONLY, then SUPERCOOLED_ONLY. "auto"
    turns the filter on wherever the whole pressure-level record is reachable
    (GDEX on Casper, or the S3 mirror) and off for the local archive.
    """
    choice = (setting or os.environ.get("OV_SUPERCOOLED_ONLY") or SUPERCOOLED_ONLY).lower()
    if choice not in _SUPERCOOLED_CHOICES:
        # Checked here, not only by argparse: a value from the environment
        # bypasses argparse's choices and would otherwise be read silently.
        raise SystemExit(f"supercooled-only must be one of {_SUPERCOOLED_CHOICES}, "
                         f"got {choice!r}")
    if choice == "auto":
        return storage not in _PARTIAL_PRESSURE_STORAGE
    return choice == "on"


def resolve_run(region: str | None = None, box=None, region_name: str | None = None,
                years=None, storage: str | None = None,
                supercooled_only: str | None = None, scene_opts=None,
                results_dir=None, check_local_data: bool = True) -> RunConfig:
    """Apply the precedence: arguments, then OV_* environment, then settings block."""
    from plot_surface_class_timeseries import parse_years  # the --years grammar

    domain = resolve_domain(region or os.environ.get("OV_REGION") or DOMAIN,
                            box=box, name=region_name)
    raw_years = years or os.environ.get("OV_YEARS") or YEARS
    year_tuple = tuple(raw_years) if isinstance(raw_years, (list, tuple, range)) \
        else tuple(parse_years(raw_years))
    chosen_storage = storage or os.environ.get("OV_STORAGE") or DEFAULT_STORAGE
    if check_local_data:
        _check_local_data(domain, chosen_storage)
    warn_if_login_node()
    # Clear-sky / ice-only thresholds: command line (scene_opts), then OV_*
    # environment, then the defaults. Imported here: it needs the analysis
    # modules on sys.path, which this module sets up.
    from scene_definitions import resolve_scene_definitions
    return RunConfig(domain, year_tuple, chosen_storage,
                     supercooled_only_for(chosen_storage, supercooled_only),
                     resolve_scene_definitions(scene_opts),
                     Path(results_dir).expanduser() if results_dir else None)


def add_weighting_arg(parser: argparse.ArgumentParser) -> None:
    """The cell-weighting toggle, on the scripts that average over a class."""
    parser.add_argument(
        "--cell-weighting", choices=("area", "uniform"), default=CELL_WEIGHTING,
        help="area = cos(latitude), an average per unit area of the class; uniform = "
             f"an average per grid cell (default {CELL_WEIGHTING}). Area-weighted output "
             "goes to its own folder and file names, so it never replaces uniform files.")


def weight_suffix(weighting: str) -> str:
    """Folder suffix: "_areaWeighted", or nothing for uniform."""
    return "_areaWeighted" if weighting == "area" else ""


# The file stems whose values depend on the weighting. Counts of cells or hours
# (nCells, hoursClassPresent, totalHours) do not, so they keep their names.
_WEIGHTED_STEMS = re.compile(
    r"\bERA5_(avgHoursPerCell|fractionOfTime|percentHoursPerCellLost|percentCellHoursLost"
    r"|cumulativeHoursPerCell|LWP|CloudTemp|DLR)_(?=per|\d|\{)")


def weighted_names(text: str, weighting: str) -> str:
    """Tag weighted file stems in a name or readME: ERA5_LWP_areaWeighted_perHour_..."""
    if weighting != "area":
        return text
    return _WEIGHTED_STEMS.sub(r"ERA5_\1_areaWeighted_", text)


def add_run_args(parser: argparse.ArgumentParser) -> None:
    """The same domain, year and storage options on every script."""
    g = parser.add_argument_group("domain, years, data source (see ov_config.py)")
    g.add_argument("--region", default=None,
                   help=f"a name in era5_seb_variables.REGIONS or box:N,W,S,E (default {DOMAIN})")
    g.add_argument("--box", nargs=4, type=float, default=None, metavar=("N", "W", "S", "E"),
                   help="custom box in degrees; W > E crosses the dateline")
    g.add_argument("--region-name", default=None, help="name for --box in folders and titles")
    g.add_argument("--years", default=None,
                   help=f"season START years, e.g. 2014-2024 or 2014,2016 (default {YEARS})")
    g.add_argument("--storage", default=None,
                   choices=["local", "external", "glade", "ncar", "s3", "aws"],
                   help=f"where ERA5 is read from (default here: {DEFAULT_STORAGE})")
    g.add_argument("--supercooled-only", default=None, choices=_SUPERCOOLED_CHOICES,
                   help="keep only liquid-containing cell-hours with cloud temperature "
                        "< 0 C; auto = on for GDEX/S3, off for local files "
                        f"(default {SUPERCOOLED_ONLY})")
    g.add_argument("--results-dir", type=Path, default=None, metavar="DIR",
                   help="folder holding the run folder <domain>_<span>[_tags] (as submit.sh "
                        "makes it), or the run folder itself; where output is written and "
                        "--plot-only reads (default: OV_RESULTS_ROOT, see ov_config.py)")
    from scene_definitions import add_scene_args
    add_scene_args(parser)


def run_from_args(opts: argparse.Namespace, plot_only: bool = False) -> RunConfig:
    """The RunConfig for options parsed with add_run_args.

    ``plot_only``: the script only reads a finished run's files, so the check
    that the ERA5 domain is on this disk is skipped, and the run folder must
    exist (with a message naming the run folders that do, if not).
    """
    run = resolve_run(opts.region, opts.box, opts.region_name, opts.years, opts.storage,
                      getattr(opts, "supercooled_only", None), scene_opts=opts,
                      results_dir=getattr(opts, "results_dir", None),
                      check_local_data=not plot_only)
    # An explicit --out-dir names the product folder itself, so the run folder
    # is not needed then.
    if plot_only and not run.is_baseline and getattr(opts, "out_dir", None) is None:
        run.require_run_folder()
    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Print what the current settings resolve to.")
    add_run_args(p)
    run = run_from_args(p.parse_args())
    print(f"machine   {SYSTEM}   repo {REPO_ROOT}")
    print(run.report())
    print(f"  output  {run.out_dir('<product>')}")
    print(f"  baseline record: {run.is_baseline}")
