"""Quarantine reviewer (F-08/N-07 remainder).

Read-only audit: for every corpus under the storage root, list
``quarantine/<stamp>/`` directories created by compaction and report the
preserved payloads (``skipped_records.bin`` holding undecodable record
bytes, or whole moved-aside segments from an all-undecodable merge set).

Exit status: always 0 unless usage/config is wrong (2). A non-empty
quarantine is *expected output*, not a failure — it means the compactor
refused to silently drop data. Inspect a blob with::

    xxd Storage/<corpus>/NebulonCosmos/quarantine/<stamp>/skipped_records.bin | head

Record format inside the blob: one ``<seg>:<offset>:<len>\\n`` header line
followed by ``<len>`` raw bytes and a trailing newline, per skipped record.

Usage:
    NEBULONDB_HOME=/path/to/NebulonDB .venv/bin/python -m ndb_host.tools.check_quarantine
    NEBULONDB_HOME=/path/to/NebulonDB .venv/bin/python ndb_host/tools/check_quarantine.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _storage_root() -> Path:
    home = os.environ.get("NEBULONDB_HOME")
    if not home:
        print("NEBULONDB_HOME is not set.", file=sys.stderr)
        raise SystemExit(2)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from db.ndb_settings import NDBConfig  # noqa: E402

    return NDBConfig().NEBULONDB_STORAGE_PATH


def _read_preview_lines(blob: Path, limit: int = 5) -> list[str]:
    """Parse ``skipped_records.bin`` headers ``seg:offset:len[:preview]``."""
    out: list[str] = []
    try:
        data = blob.read_bytes()
    except OSError:
        return out
    pos = 0
    n = len(data)
    while pos < n and len(out) < limit:
        nl = data.find(b"\n", pos)
        if nl == -1:
            break
        try:
            header = data[pos:nl].decode("utf-8", errors="replace")
        except ValueError:
            break
        parts = header.split(":", 3)
        if len(parts) < 3:
            break
        try:
            size = int(parts[2])
        except ValueError:
            break
        preview = parts[3] if len(parts) > 3 else "(no preview — pre-P8-1 blob)"
        out.append(f"{parts[0]}@{parts[1]} ({size}B): {preview[:160]}")
        pos = nl + 1 + size + 1
    return out


def main() -> int:
    storage = _storage_root()
    if not storage.exists():
        print(f"Storage root does not exist: {storage}", file=sys.stderr)
        return 2
    total_stamps = 0
    total_bytes = 0
    for corpus_dir in sorted(storage.iterdir()):
        if not corpus_dir.is_dir():
            continue
        for qdir in sorted(corpus_dir.glob("**/quarantine")):
            stamps = sorted(p for p in qdir.iterdir() if p.is_dir())
            if not stamps:
                continue
            for stamp in stamps:
                blobs = sorted(stamp.glob("skipped_records.bin"))
                moved = sorted(
                    p for p in stamp.iterdir()
                    if p.name.startswith("seg_") and p.name.endswith(".ndb")
                )
                size = sum(p.stat().st_size for p in blobs)
                total_stamps += 1
                total_bytes += size
                print(f"[QUARANTINE] corpus={corpus_dir.name} stamp={stamp.name} "
                      f"skipped_bytes={size} moved_segments={len(moved)}")
                for p in moved:
                    print(f"  MOVED SEGMENT: {p.name} ({p.stat().st_size} B)")
                for p in blobs:
                    print(f"  BLOB: {p.name} ({p.stat().st_size} B)")
                    for line in _read_preview_lines(p):
                        print(f"    - {line}")
    print(f"{total_stamps} quarantine stamp(s), {total_bytes} preserved byte(s) total.")
    print("Non-empty quarantine is expected output (data refused to be dropped), not a failure.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
