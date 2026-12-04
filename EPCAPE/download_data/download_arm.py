#!/usr/bin/env python
"""Download EPCAPE data from the ARM Live web service.

Examples
  python download_data/download_arm.py cbh_ceil_M1          # a product from config.yaml: only its variables
  python download_data/download_arm.py cbh_ceil_M1 --full   # the same datastream as complete files
  python download_data/download_arm.py --datastream epcceilM1.b1 --start 2023-07-01 --end 2023-07-03
  python download_data/download_arm.py cbh_ceil_M1 --dry-run
  python download_data/download_arm.py --list               # products, active machine, data folder

Re-running the same command resumes: files already on disk are skipped.

Log file: everything printed (progress, retries with their HTTP status, failures,
the summary) is also written, with UTC timestamps, to
<data folder>/download_logs/download_arm_<product or datastream>_<UTC time>.log.
Give --log-file PATH to choose the file. The access token never appears in it.

Compression: ARM Live sends uncompressed netCDF-3. --compress (or `compress: true`
for the product in config.yaml) rewrites each file as compressed netCDF-4 right after
it arrives, checks every value against the original, then replaces it (lossless;
see download_data/compress.py). A MICROBASE day: 412 MB -> ~1-9 MB.

Testing parallel downloads (--workers 2) without touching your real data: point
EPCAPE_DATA_ROOT at a scratch folder, so the subset files, manifest.json and the log
all go there (relative paths are relative to the EPCAPE folder):
  EPCAPE_DATA_ROOT=data/workers_test python download_data/download_arm.py cbh_ceil_M1 \
      --start 2023-03-01 --end 2023-03-31 --workers 2

Credentials: ARM_USERNAME/ARM_TOKEN, or ~/.arm_credentials (prompted on first run).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import threading
import traceback
from pathlib import Path
from urllib.parse import quote

# The EPCAPE folder is itself the Python package, so the folder that contains it
# (two levels above this file, EPCAPE/download_data/<script>.py) must be on
# sys.path for `import EPCAPE` to work however the script is launched.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from EPCAPE.download_data.armlive import ArmLiveError
from EPCAPE.download_data.credentials import get_credentials
from EPCAPE.download_data.config import (
    active_machine,
    as_date,
    campaign_dates,
    config_path,
    get_product,
    load_config,
)
from EPCAPE.download_data.sync import sync_datastream, sync_product


class TeeLog:
    """Print to the terminal and append the same line, UTC-timestamped, to a log file.

    Used as the `log` callback of sync_product/sync_datastream (which pass it on to
    ArmLiveClient), so per-file progress and every retry are captured. Download
    threads call it concurrently, hence the lock. The file is opened lazily on the
    first line, so --list and argument errors leave no empty log behind.
    """

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._fh = None

    def __call__(self, message: str = "", *, error: bool = False) -> None:
        with self._lock:
            print(message, file=sys.stderr if error else sys.stdout, flush=True)
            if self._fh is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # Line-buffered: the log is complete up to the last line even if the
                # run is killed (Ctrl-C, closed laptop lid, lost network).
                self._fh = open(self.path, "a", buffering=1)
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            tag = "ERROR " if error else ""
            for line in str(message).splitlines() or [""]:
                self._fh.write(f"{stamp} {tag}{line}\n")

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None


def default_log_path(data_root: Path, label: str) -> Path:
    """<data folder>/download_logs/download_arm_<label>_<UTC time>.log (one file per run)."""
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return data_root / "download_logs" / f"download_arm_{label}_{stamp}.log"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog=__doc__.split("\n", 1)[1],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("product", nargs="?", help="product name from config.yaml")
    parser.add_argument("--datastream", help="download complete files of this datastream")
    parser.add_argument("--start", help="first day, YYYY-MM-DD (default: campaign start)")
    parser.add_argument("--end", help="last day, inclusive (default: campaign end)")
    parser.add_argument("--full", action="store_true", help="complete files for the product's datastream")
    parser.add_argument("--workers", type=int, default=4, help="parallel downloads (default: 4)")
    parser.add_argument("--overwrite", action="store_true", help="download again even if files exist")
    parser.add_argument("--dry-run", action="store_true", help="list what would be downloaded, then stop")
    parser.add_argument("--list", action="store_true", help="show configured products and the data folder")
    comp = parser.add_mutually_exclusive_group()
    comp.add_argument(
        "--compress", nargs="?", type=int, const=4, metavar="LEVEL",
        help="compress each file losslessly after download (netCDF-4, deflate LEVEL 1-9, default 4); "
        "also compresses files already on disk. Default: the product's `compress:` in config.yaml",
    )
    comp.add_argument(
        "--no-compress", dest="compress", action="store_const", const=0,
        help="keep ARM's uncompressed files even if config.yaml sets `compress:`",
    )
    parser.add_argument(
        "--log-file",
        help="write the run's output here (default: <data folder>/download_logs/download_arm_<name>_<UTC time>.log)",
    )
    args = parser.parse_args(argv)

    try:
        cfg = load_config()
        machine = active_machine(cfg)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 2
    if args.list:
        print(f"Machine: {machine.name}   data folder: {machine.data_root}")
        print(f"Products in {config_path()}:")
        for name, p in (cfg.get("products") or {}).items():
            print(f"  {name:<16} {p.get('datastream', '?'):<16} {p.get('description', '')}")
        return 0
    if not args.product and not args.datastream:
        parser.error("give a product name or --datastream")

    # From here on every message goes to the terminal AND the run's log file.
    label = args.datastream or args.product
    log = TeeLog(Path(args.log_file).expanduser() if args.log_file else default_log_path(machine.data_root, label))
    try:
        # Header: enough to reproduce the run and to interpret failures later
        # (in particular how many requests were in flight: --workers).
        log(f"Command: {' '.join(sys.argv)}")
        log(f"Machine: {machine.name}   data folder: {machine.data_root}")
        log(f"Workers (parallel downloads): {args.workers}   log file: {log.path}")
        return _run(args, parser, cfg, machine, log)
    except KeyboardInterrupt:
        log("\nStopped. Run the same command again to resume.")
        return 130
    except Exception:
        # An unexpected crash (a bug, a netCDF read error, a full disk): put the
        # traceback in the log too, so a failed unattended run can be diagnosed,
        # then re-raise so the exit status still shows the failure.
        log("\nUnexpected error:\n" + _redact_token(traceback.format_exc()), error=True)
        raise
    finally:
        log.close()


def _redact_token(text: str) -> str:
    """Remove the ARM access token from text (a traceback can contain a request URL).

    Reads the credentials without prompting; if they cannot be read, the token
    cannot have been used in a request, so there is nothing to remove."""
    try:
        _, token = get_credentials(interactive=False)
    except (RuntimeError, OSError):
        return text
    for secret in {token, quote(token, safe="")}:
        text = text.replace(secret, "***")
    return text


def _run(args, parser, cfg, machine, log: TeeLog) -> int:
    """Download, then print the summary. Every line goes through `log` (terminal + file)."""
    try:
        c_start, c_end = campaign_dates(cfg)
        start = as_date(args.start) if args.start else c_start
        end = as_date(args.end) if args.end else c_end
        if end < start:
            parser.error("--end is before --start")
        if args.compress is not None and not 0 <= args.compress <= 9:
            parser.error("--compress LEVEL must be 1-9")
        common = dict(
            machine=machine, workers=args.workers, overwrite=args.overwrite, dry_run=args.dry_run, log=log,
            compress=args.compress,  # None = use config.yaml; 0 = off; 1-9 = deflate level
        )

        if args.datastream:
            result = sync_datastream(args.datastream, start, end, **common)
        else:
            product = get_product(args.product, cfg)
            if args.full:
                result = sync_datastream(product.datastream, start, end, **common)
            else:
                result = sync_product(product, start, end, **common)
    except (ArmLiveError, RuntimeError, ValueError, KeyError, FileNotFoundError) as exc:
        log(f"\nError: {exc}", error=True)
        return 2

    if args.dry_run or result.source == "archive":
        return 0
    log(
        f"\nDone: {len(result.downloaded)} downloaded ({result.bytes_downloaded / 1e6:.1f} MB), "
        f"{len(result.skipped)} already present, {len(result.unavailable)} not available, "
        f"{len(result.failed)} failed."
    )
    if result.bytes_stored != result.bytes_downloaded:
        log(f"Stored on disk after lossless compression: {result.bytes_stored / 1e6:.1f} MB.")
    if result.compressed_existing:
        log(f"Compressed {result.compressed_existing} files that were already on disk.")
    if result.downloaded and result.full_file_bytes:
        mean = result.bytes_downloaded / len(result.downloaded)
        log(
            f"Subset files average {mean / 1e6:.2f} MB; one complete file is "
            f"{result.full_file_bytes / 1e6:.2f} MB."
        )
    if result.fallbacks:
        log(
            f"{len(result.fallbacks)} files could not be subset by ARM's server and were fetched "
            "whole and subset here (details in manifest.json)."
        )
    if result.unavailable:
        log("Not available through ARM Live (order these through ARM Data Discovery):")
        for name in result.unavailable:
            log(f"  {name}")
    if result.failed:
        log("Failed (run the same command again to retry just these):")
        for name, why in sorted(result.failed.items()):
            log(f"  {name}: {why}")
    log(f"Files are in {result.directory}")
    if args.product and not args.full and not args.datastream and not result.bytes_stored < result.bytes_downloaded:
        # Not suggested for compressed products: those are the large time-height ones
        # (MICROBASE: ~150 GB uncompressed per campaign) that combine_product cannot hold in memory.
        log(f"Next: python download_data/combine_product.py {args.product}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
