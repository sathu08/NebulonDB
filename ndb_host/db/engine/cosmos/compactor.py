"""
cosmos/compactor.py
===================
Compaction logic for NebulonCosmos.

Responsibilities
----------------
- `compact`                   – merge N segments into one, removing deleted records.
- `cleanup_segments`          – evict segments from caches (and optionally delete files).
- `remove_segments_and_rebuild` – delete segments and rebuild the index.
- `background_compaction_loop` – daemon thread body: triggers compact when needed.
"""

import threading
import contextlib
import shutil
import time
import zlib
import struct

from pathlib import Path
from typing import Any

from db.engine.utils import BloomFilter
from utils.logger import NebulonDBLogger

from db.engine.utils import decode_object


# ==========================================================
#        Initialize Logger
# ==========================================================

logger = NebulonDBLogger().get_logger()


def _quarantine_preview(raw: bytes, limit: int = 200) -> str:
    """Best-effort one-line preview of quarantined bytes (P8-1 review)."""
    try:
        s = bytes(raw).decode("utf-8")
    except (UnicodeDecodeError, ValueError):
        return "<binary>"
    s = s.replace("\r", " ").replace("\n", " ")
    return (s[:limit] if s.strip() else "<binary>")


def corpus_name_for(path: Any) -> str:
    """Best-effort corpus label for log lines (never raises).

    Understands db_dir, seg_dir and NebulonCosmos layouts so compaction and
    index messages say WHICH corpus they belong to.
    """
    try:
        parts = Path(path).parts
        if "NebulonCosmos" in parts:
            idx = parts.index("NebulonCosmos")
            if idx > 0:
                return parts[idx - 1]
        if parts[-1] == "segments" and len(parts) > 3:
            return parts[-3]
        return Path(path).name or "unknown"
    except Exception:
        return "unknown"

# ==========================================================
#  Segment cleanup helper
# ==========================================================


def cleanup_segments(
    fnames: list[str],
    seg_dir: Path,
    segment_cache: dict,
    segment_size_cache: dict[int, int],
    bloom_filter_cache: dict[int, BloomFilter],
    segment_info: dict[int, dict],
    delete_files: bool = True,
) -> None:
    """Remove segments from all caches, manifest, and optionally delete files."""
    for fname in fnames:
        seg_id = int(fname.split('_')[1].split('.')[0])
        if delete_files:
            with contextlib.suppress(FileNotFoundError):
                (seg_dir / fname).unlink()
        segment_size_cache.pop(seg_id, None)
        bloom_filter_cache.pop(seg_id, None)
        segment_info.pop(seg_id, None)
        if fname in segment_cache:
            f, mm = segment_cache.pop(fname)
            mm.close()
            f.close()


# ==========================================================
#  Remove segments and rebuild index
# ==========================================================

def remove_segments_and_rebuild(
    fnames,
    seg_dir, manifest, segment_cache,
    segment_size_cache, bloom_filter_cache, segment_info,
    save_manifest_and_meta_fn, rebuild_index_fn,
) -> None:
    for fname in fnames:
        seg_id = int(fname.split('_')[1].split('.')[0])
        with contextlib.suppress(FileNotFoundError):
            (seg_dir / fname).unlink()
        if fname in manifest:
            manifest.remove(fname)
        segment_size_cache.pop(seg_id, None)
        bloom_filter_cache.pop(seg_id, None)
        segment_info.pop(seg_id, None)
        if fname in segment_cache:
            f, mm = segment_cache.pop(fname)
            mm.close()
            f.close()

    manifest.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
    save_manifest_and_meta_fn()
    rebuild_index_fn()


def _quarantine_segments(
    fnames: list[str],
    seg_dir: Path,
    manifest: list,
    segment_cache: dict,
    segment_size_cache: dict[int, int],
    bloom_filter_cache: dict,
    segment_info: dict[int, dict],
    save_manifest_and_meta_fn,
    rewrite_index_fn,
    reason: str,
) -> None:
    """F-08: move suspect segments aside instead of deleting them.

    Removes entries from the manifest/index caches and moves the files to
    ``<seg_dir>/../quarantine/<timestamp>/`` so no data is lost on a
    systematic decode failure.
    """
    stamp = time.strftime("%Y%m%d_%H%M%S")
    qdir = seg_dir.parent / "quarantine" / stamp
    qdir.mkdir(parents=True, exist_ok=True)
    for fname in fnames:
        src = seg_dir / fname
        try:
            if src.exists():
                shutil.move(str(src), str(qdir / fname))
        except OSError:
            logger.exception("[%s] quarantine move failed for %s", corpus_name_for(seg_dir), fname)
    remove_segments_and_rebuild(
        fnames, seg_dir, manifest, segment_cache,
        segment_size_cache, bloom_filter_cache, segment_info,
        save_manifest_and_meta_fn, rewrite_index_fn,
    )
    # remove_segments_and_rebuild already unlinked (missing → suppressed);
    # the files now live under qdir. Remove them from manifest only.
    logger.warning(
        "[%s] quarantined %d segments to %s (%s)",
        corpus_name_for(seg_dir), len(fnames), qdir, reason,
    )


# ==========================================================
#  Main compaction routine
# ==========================================================

def compact(
    segments_to_merge: list[str] | None,
    manifest: list[str],
    seg_dir: Path,
    max_segments_before_compact: int,
    # readers
    validate_segment_fn,
    get_segment_data_offset_fn,
    get_next_segment_id_fn,
    write_segment_streaming_fn,
    rewrite_index_fn,
    segment_cache: dict,
    segment_size_cache: dict[int, int],
    bloom_filter_cache: dict[int, BloomFilter],
    segment_info: dict[int, dict],
    record_header_size: int,
    record_header_format: str,
    save_manifest_and_meta_fn,
) -> None:
    """
    Merge *segments_to_merge* into a single new segment, dropping deleted records.

    If *segments_to_merge* is None, the function decides automatically which
    segments to merge based on *max_segments_before_compact*.
    """
    if segments_to_merge is None:
        if len(manifest) <= max_segments_before_compact:
            return
        segments_to_merge = manifest[:len(manifest) - 3]
        if len(segments_to_merge) < 2:
            return

    if len(segments_to_merge) < 2:
        logger.info("Insufficient segments for compaction merge")
        return

    # ── Pass 1: find latest record locations ─────
    # Key by (segment, rec_id) so records in different segments that happen to
    # share a record id are never silently dropped during the merge.
    # Tombstones are collected alongside live records: a merge set with no
    # live records still carries its tombstones forward, so dropping the old
    # files can never resurrect masked versions living in other segments.
    latest_source: dict[tuple[str, int], tuple[str, int, int]] = {}
    tombstoned: dict[tuple[str, int], tuple[str, int, int]] = {}
    missing: list[str] = []
    unreadable: list[str] = []
    skipped_records = 0
    skipped_payloads: list[tuple[str, int, bytes]] = []
    for fname in sorted(
        segments_to_merge,
        key=lambda x: int(x.split('_')[1].split('.')[0]),
        reverse=True,
    ):
        seg_path = seg_dir / fname
        try:
            valid, count, bf_data, compressed = validate_segment_fn(seg_path)
        except FileNotFoundError:
            # F-10 style missing file: converge by dropping the manifest
            # entry (file already gone), never crash the merge.
            logger.warning("[%s] compaction: segment file missing: %s",
                           corpus_name_for(seg_dir), fname)
            missing.append(fname)
            continue
        except OSError:
            logger.warning("[%s] compaction: I/O error validating %s",
                           corpus_name_for(seg_dir), fname)
            unreadable.append(fname)
            continue
        if not valid:
            # validate_segment swallows FileNotFoundError internally, so
            # distinguish a vanished file (converge) from corruption/I/O
            # (abort without deleting anything).
            if not seg_path.exists():
                missing.append(fname)
            else:
                unreadable.append(fname)
            continue
        try:
            data_offset = get_segment_data_offset_fn(
                seg_path, len(bf_data) if bf_data else 0
            )
        except (FileNotFoundError, OSError):
            logger.warning("[%s] compaction skipped: cannot read %s",
                           corpus_name_for(seg_dir), fname)
            unreadable.append(fname)
            continue
        with seg_path.open("rb") as f:
            f.seek(data_offset)
            for _ in range(count):
                offset = f.tell()
                header_data = f.read(record_header_size)
                if len(header_data) != record_header_size:
                    skipped_records += 1
                    skipped_payloads.append((fname, offset, bytes(header_data)))
                    break
                stored_crc, comp_len, _ = struct.unpack(record_header_format, header_data)
                comp_data = f.read(comp_len)
                if len(comp_data) != comp_len:
                    skipped_records += 1
                    skipped_payloads.append((fname, offset, bytes(comp_data)))
                    break
                if compressed:
                    try:
                        payload = zlib.decompress(comp_data)
                    except zlib.error:
                        skipped_records += 1
                        skipped_payloads.append((fname, offset, bytes(comp_data)))
                        continue
                else:
                    payload = comp_data
                if (zlib.crc32(payload) & 0xFFFFFFFF) != stored_crc:
                    skipped_records += 1
                    skipped_payloads.append((fname, offset, bytes(comp_data)))
                    continue
                try:
                    rec_dict = decode_object(payload)
                except Exception:
                    skipped_records += 1
                    skipped_payloads.append((fname, offset, bytes(payload)))
                    continue
                rec_id = rec_dict.get("_id")
                if rec_id is None:
                    skipped_records += 1
                    skipped_payloads.append((fname, offset, bytes(payload)))
                    continue
                segment = rec_dict.get("_segment") or "_main"
                skey = (segment, rec_id)
                if skey in latest_source or skey in tombstoned:
                    continue
                version = rec_dict.get("_version", 0)
                if rec_dict.get("_deleted", False):
                    tombstoned[skey] = (fname, offset, version)
                else:
                    latest_source[skey] = (fname, offset, version)

    # F-08: never delete on a read/validation error (transient I/O or
    # corruption). Abort this cycle; the daemon retries on the next tick.
    # Vanished files are the exception: the data is already gone, so drop
    # the manifest entries (converge) instead of spinning forever.
    if unreadable:
        logger.warning(
            "[%s] compaction aborted: %d segments unreadable (%s); "
            "deleted 0 files, skipped %d bad records",
            corpus_name_for(seg_dir), len(unreadable),
            ", ".join(unreadable[:5]), skipped_records,
        )
        return

    # F-08/N-07: preserve the raw bytes of every skipped record so a merge
    # never silently drops data. The merge still proceeds (live records are
    # unaffected); the undecodable payloads are kept aside for inspection.
    if skipped_records:
        try:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            qdir = seg_dir.parent / "quarantine" / stamp
            qdir.mkdir(parents=True, exist_ok=True)
            qpath = qdir / "skipped_records.bin"
            with qpath.open("ab") as qf:
                for fname, offset, comp_data in skipped_payloads:
                    preview = _quarantine_preview(comp_data).replace(":", ";")
                    header = f"{fname}:{offset}:{len(comp_data)}:{preview}\n".encode("utf-8")
                    qf.write(header + bytes(comp_data) + b"\n")
            logger.warning(
                "[%s] compaction: %d bad records preserved at %s (merge proceeds)",
                corpus_name_for(seg_dir), skipped_records, qpath,
            )
        except OSError:
            logger.exception(
                "[%s] compaction: could not preserve %d skipped records; merge proceeds",
                corpus_name_for(seg_dir), skipped_records,
            )

    if missing:
        logger.warning(
            "[%s] compaction: %d segment files missing, dropping manifest entries: %s",
            corpus_name_for(seg_dir), len(missing), ", ".join(missing[:5]),
        )
        remove_segments_and_rebuild(
            missing, seg_dir, manifest, segment_cache,
            segment_size_cache, bloom_filter_cache, segment_info,
            save_manifest_and_meta_fn, rewrite_index_fn,
        )
        segments_to_merge = [f for f in segments_to_merge if f not in missing]
        if len(segments_to_merge) < 2:
            return

    if not latest_source and not tombstoned:
        # Nothing decodable at all (all records failed CRC/decode): quarantine
        # instead of deleting so a systematic format failure cannot wipe data.
        # The manifest entry is removed but files are preserved under quarantine/.
        logger.warning("[%s] No live or tombstoned records found, quarantining %d segments "
                       "(skipped %d bad records) instead of deleting",
                       corpus_name_for(seg_dir), len(segments_to_merge), skipped_records)
        _quarantine_segments(
            segments_to_merge, seg_dir, manifest,
            segment_cache, segment_size_cache, bloom_filter_cache, segment_info,
            save_manifest_and_meta_fn, rewrite_index_fn,
            reason=f"no decodable records, skipped={skipped_records}",
        )
        return
    if not latest_source:
        logger.info("[%s] No live records found, carrying %d tombstones forward",
                    corpus_name_for(seg_dir), len(tombstoned))

    # ── Pass 2: write new segment ─────────────────────────────
    new_seg_id = get_next_segment_id_fn()
    new_seg_name = f"seg_{new_seg_id}.ndb"
    new_seg_path = seg_dir / new_seg_name
    sources = latest_source or tombstoned

    # Append index entries for the new segment *before* the manifest/cleanup so
    # a crash can never leave the new segment registered but unindexed.
    write_segment_streaming_fn(new_seg_path, sources, new_seg_id, append_index=True)

    # ── Atomic manifest update ────────────────────────────────
    untouched = [f for f in manifest if f not in segments_to_merge]
    new_manifest_list = untouched + [new_seg_name]
    new_manifest_list.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))

    manifest.clear()
    manifest.extend(new_manifest_list)
    save_manifest_and_meta_fn()

    # ── Rewrite index while old files still exist ─────────────
    # The manifest no longer references the merged segments, so the rebuild
    # yields exactly the live post-merge entries. Doing this before deleting
    # the old files keeps a crash window where the index is already valid.
    rewrite_index_fn()

    # ── Delete old segment files ──────────────────────────────
    cleanup_segments(
        segments_to_merge, seg_dir,
        segment_cache, segment_size_cache, bloom_filter_cache, segment_info,
        delete_files=True,
    )

    logger.info(
        f"[{corpus_name_for(seg_dir)}] Compaction merged {len(segments_to_merge)} segments, "
        f"retained {len(sources)} records ({len(latest_source)} live, "
        f"skipped {skipped_records} bad)"
    )


# ==========================================================
#  Background compaction daemon
# ==========================================================

def background_compaction_loop(
    stop_event: threading.Event,
    compaction_interval: float,
    manifest: list[str],
    max_segments_before_compact: int,
    compact_fn,     # () -> None (calls compact with no segments_to_merge arg)
    db_dir: Path | None = None,
) -> None:
    """
    Daemon thread body.

    Sleeps for *compaction_interval* seconds between checks.
    Calls *compact_fn* when the manifest is too long.

    If *db_dir* is provided and the directory is deleted (e.g. corpus
    teardown), the loop stops itself so the store can be garbage collected.
    """
    while not stop_event.wait(timeout=compaction_interval):
        if db_dir is not None and not db_dir.exists():
            stop_event.set()
            return
        if len(manifest) > max_segments_before_compact:
            logger.info("[%s] Background compaction triggered",
                        corpus_name_for(db_dir) if db_dir is not None else "?")
            try:
                compact_fn()
            except Exception:
                # Never let one bad merge kill the daemon silently: log with
                # traceback and keep the cadence. Fatal states (WAL failure)
                # self-terminate via their stop events.
                logger.exception("[%s] Background compaction failed; will retry",
                                 corpus_name_for(db_dir) if db_dir is not None else "?")
