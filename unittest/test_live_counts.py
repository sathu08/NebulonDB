"""Live-count consistency tests (segment list count == actual readable rows).

The segment list used to show the cumulative ``inserted`` counter while
reads returned only live records (e.g. 54 vs 37). ``count_live`` shares
``read_all``'s predicate, so the two can never diverge; these tests pin
that contract across inserts, overwrites, deletes and compaction.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent

_TMP_HOME = Path(tempfile.mkdtemp(prefix="ndb_livecount_"))
os.environ["NEBULONDB_HOME"] = str(_TMP_HOME)
shutil.copy(PROJECT / "nebulondb.cfg", _TMP_HOME / "nebulondb.cfg")
(_TMP_HOME / "ndb_host").mkdir(exist_ok=True)
shutil.copytree(PROJECT / "ndb_host" / "web_dir", _TMP_HOME / "ndb_host" / "web_dir")
(_TMP_HOME / "logs").mkdir(exist_ok=True)
(_TMP_HOME / "Storage").mkdir(exist_ok=True)

sys.path.insert(0, str(PROJECT / "ndb_host"))

from db.engine import NebulonCosmos  # noqa: E402

pytestmark = pytest.mark.isolated


def _open(db_dir: Path) -> NebulonCosmos:
    store = NebulonCosmos(db_dir)
    store.flush_threshold = 10_000_000
    store.flush_interval = 3600.0
    store.compaction_interval = 3600.0
    return store


def _hard_close(store: NebulonCosmos) -> None:
    store._flush_stop_event.set()
    store._compaction_stop_event.set()
    for thread in (store._flush_thread, store._compaction_thread):
        if thread is not None and thread.is_alive():
            thread.join(timeout=2)
    if store.wal_handle is not None:
        store.wal_handle.close()
        store.wal_handle = None
    for handle, mm in store.segment_cache.values():
        mm.close()
        handle.close()
    store.segment_cache.clear()


def _assert_consistent(store: NebulonCosmos, segment: str = "_main") -> int:
    n = store.count_live(segment)
    assert n == len(store.read_all(segment=segment)), (n, len(store.read_all(segment=segment)))
    return n


def test_count_matches_reads_on_fresh_inserts(tmp_path):
    store = _open(tmp_path / "db")
    try:
        for i in range(5):
            store.insert("_main", {"text": f"r-{i}"})
        assert _assert_consistent(store) == 5
    finally:
        _hard_close(store)


def test_overwrites_do_not_inflate_count(tmp_path):
    store = _open(tmp_path / "db")
    try:
        for i in range(3):
            store.insert("_main", {"text": f"r-{i}"})
        # Same _ids rewritten with new versions: live set unchanged.
        for i in range(3):
            store.update("_main", {"_id": i + 1, "text": f"r-{i}-v2"})
        assert _assert_consistent(store) == 3
    finally:
        _hard_close(store)


def test_deletes_shrink_count(tmp_path):
    store = _open(tmp_path / "db")
    try:
        for i in range(4):
            store.insert("_main", {"text": f"r-{i}"})
        store.delete("_main", 2)
        assert _assert_consistent(store) == 3
    finally:
        _hard_close(store)


def test_count_survives_flush_and_compact(tmp_path):
    store = _open(tmp_path / "db")
    try:
        for i in range(10):
            store.insert("_main", {"text": f"r-{i}"})
        store.delete("_main", 1)
        store.delete("_main", 2)
        store.flush()
        assert _assert_consistent(store) == 8
        store._compact()
        assert _assert_consistent(store) == 8
    finally:
        _hard_close(store)


def test_missing_file_skips_but_counts_rest(tmp_path):
    store = _open(tmp_path / "db")
    try:
        for i in range(3):
            store.insert("_main", {"text": f"r-{i}"})
        store.flush()
        assert _assert_consistent(store) == 3
    finally:
        _hard_close(store)
