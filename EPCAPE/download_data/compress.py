"""Lossless compression of downloaded netCDF files, in place.

ARM Live serves files as uncompressed netCDF-3. For mostly-empty time-height
products this wastes almost all of the space: a MICROBASE subset day
(4 fields + 4 qc_ fields on 21600 times x 596 heights) is 412 MB, but on the
three test days (2023-02-15..17) only 0-0.6 % of its LWC values were > 0, and
`nccopy -k nc4 -d 4 -s` stored the same data in 1.1-9.1 MB with every value
and attribute identical (checked 3 Dec 2026).

What this module does (the same thing as `nccopy -k nc4 -d <level> -s`, but in
Python so it also works where the netCDF command-line tools are not installed):
  * rewrite the file as netCDF-4 *classic model* (HDF5 storage, but only the
    netCDF-3 data model, so every reader of the original reads it the same way);
  * zlib (deflate) compression at `level` with the byte-shuffle filter, which
    groups the bytes of neighbouring float values and usually improves deflate;
  * explicit chunks of whole rows along the first dimension (~1 MB each), because
    netCDF's default chunking for an unlimited `time` dimension can be one record
    per chunk, which compresses poorly and reads slowly;
  * every value is read back and compared with the original (bit for bit; NaN
    equals NaN) together with dimensions and attributes, and only then does the
    compressed copy replace the original. Any mismatch raises CompressionError
    and leaves the original untouched.

Deflate and shuffle are lossless: they change how bytes are stored, never the
values. No precision is dropped (no `least_significant_digit` / quantize).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .arm_files import NETCDF_LOCK

DEFAULT_LEVEL = 4  # deflate level 1-9; 4 is nccopy's usual choice: most of the gain of 9, much faster
TARGET_CHUNK_BYTES = 1_000_000  # ~1 MB chunks: big enough to compress well, small enough to read a few hours fast


class CompressionError(RuntimeError):
    """The compressed copy could not be written or did not match the original."""


def is_compressed(path: Path) -> bool:
    """True if the file is already netCDF-4/HDF5 (written by this module or by ARM).

    Only the storage format is checked: an HDF5 netCDF-4 file without deflate is
    treated as done too, since rewriting it is not what this module is for."""
    with open(path, "rb") as f:
        return f.read(8) == b"\x89HDF\r\n\x1a\n"


def _chunks(shape: Tuple[int, ...], itemsize: int) -> Optional[Tuple[int, ...]]:
    """Chunk shape: full extent in every dimension but the first, and as many
    rows of the first (usually time) as fit in ~TARGET_CHUNK_BYTES."""
    if not shape or 0 in shape:
        return None  # scalar or empty: nothing to chunk (netCDF picks a default)
    row_bytes = itemsize * int(np.prod(shape[1:], dtype=np.int64))
    rows = max(1, min(shape[0], TARGET_CHUNK_BYTES // max(1, row_bytes)))
    return (rows,) + tuple(shape[1:])


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    """Exact equality; for floats NaN matches NaN (isnan fails on ints/chars, hence the split)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind in "fc":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def _attrs(obj) -> dict:
    return {k: obj.getncattr(k) for k in obj.ncattrs()}


def _same_attrs(a: dict, b: dict) -> bool:
    if a.keys() != b.keys():
        return False
    return all(_same(np.asarray(a[k]), np.asarray(b[k])) for k in a)


def compress_in_place(path: Path, level: int = DEFAULT_LEVEL) -> Tuple[int, int]:
    """Compress `path` losslessly (see module docstring). Returns (bytes before, bytes after).

    A file that is already netCDF-4 is left alone and (size, size) is returned.
    The compressed copy is written to "<name>.compress.part" (download runs delete
    stale *.part files at start-up), verified, and then atomically renamed over
    the original, so an interrupted run never leaves a half-written .nc file.
    """
    import netCDF4

    path = Path(path)
    before = path.stat().st_size
    if is_compressed(path):
        return before, before
    if not 1 <= int(level) <= 9:
        raise ValueError(f"compression level must be 1-9, not {level}")
    tmp = path.with_name(path.name + ".compress.part")

    # netCDF-C/HDF5 are not thread-safe: hold the shared lock for the whole copy.
    with NETCDF_LOCK:
        try:
            # ---- 1. write the compressed copy --------------------------------
            with netCDF4.Dataset(str(path)) as src, netCDF4.Dataset(str(tmp), "w", format="NETCDF4_CLASSIC") as dst:
                # Raw values: no masking or scale/offset, so the copy is byte-for-byte the stored data.
                src.set_auto_maskandscale(False)
                dst.set_auto_maskandscale(False)
                dst.setncatts(_attrs(src))
                for name, dim in src.dimensions.items():
                    dst.createDimension(name, None if dim.isunlimited() else len(dim))
                for name, sv in src.variables.items():
                    # _FillValue can only be set when the variable is created.
                    fill = sv.getncattr("_FillValue") if "_FillValue" in sv.ncattrs() else False
                    compressible = sv.ndim > 0 and sv.size > 0
                    dv = dst.createVariable(
                        name,
                        sv.datatype,
                        sv.dimensions,
                        zlib=compressible,
                        complevel=int(level),
                        shuffle=compressible,
                        chunksizes=_chunks(sv.shape, sv.dtype.itemsize) if compressible else None,
                        fill_value=fill,
                    )
                    dv.setncatts({k: v for k, v in _attrs(sv).items() if k != "_FillValue"})
                    if sv.size:  # one variable at a time: ~100 MB peak for a MICROBASE field
                        dv[...] = sv[...]

            # ---- 2. verify it against the original ---------------------------
            with netCDF4.Dataset(str(path)) as a, netCDF4.Dataset(str(tmp)) as b:
                a.set_auto_maskandscale(False)
                b.set_auto_maskandscale(False)
                problems = []
                if {k: len(v) for k, v in a.dimensions.items()} != {k: len(v) for k, v in b.dimensions.items()}:
                    problems.append("dimensions differ")
                if not _same_attrs(_attrs(a), _attrs(b)):
                    problems.append("global attributes differ")
                if set(a.variables) != set(b.variables):
                    problems.append("variable lists differ")
                for name in a.variables:
                    if name not in b.variables:
                        continue
                    va, vb = a.variables[name], b.variables[name]
                    if not _same_attrs(_attrs(va), _attrs(vb)):
                        problems.append(f"{name}: attributes differ")
                    elif va.size and not _same(np.asarray(va[...]), np.asarray(vb[...])):
                        problems.append(f"{name}: values differ")
                if problems:
                    raise CompressionError(f"{path.name}: compressed copy rejected ({'; '.join(problems)})")
        except CompressionError:
            tmp.unlink(missing_ok=True)
            raise
        except (OSError, RuntimeError, ValueError, TypeError) as exc:  # netCDF4 raises RuntimeError/OSError
            tmp.unlink(missing_ok=True)
            raise CompressionError(f"{path.name}: compression failed ({exc}); the original is unchanged") from None

    # ---- 3. replace the original (atomic on the same filesystem) -----------
    os.replace(tmp, path)
    return before, path.stat().st_size
