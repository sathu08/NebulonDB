"""
NDB Index Manager
==========================================================

This module handles index management for the NDB API.
It provides endpoints for index creation, listing, and deletion.

"""

import shutil
import time
import re
import importlib.util
import numpy as np
import polars as pl

from pathlib import Path
from typing import Any
from collections.abc import Sequence

from db.ndb_settings import NDBConfig
from core.model_hub import SemanticEmbeddingModel
from utils.constants import ColumnPick, NDBMeta, normalize_doc_type, normalize_lang, CORPUS_NAME_PATTERN
from utils.logger import NebulonDBLogger

from db.engine import NebulonCosmos, NebulonOrbit, RankConfig, WalDurabilityError

from utils.time_utils import utc_now_iso

logger = NebulonDBLogger().get_logger()

# ==========================================================
#        Load Configuration
# ==========================================================

config_settings = NDBConfig()

ML_INSTALL_HINT = (
    "This operation requires the 'ml' extras (sentence-transformers) for "
    "on-the-fly vectorisation, but they are not installed. Install them with "
    "`uv sync --extra ml` in the NebulonDB directory and retry, or pass "
    "pre-computed embeddings instead of relying on the embedding model."
)


def _ml_available() -> bool:
    """True when the ML/embedding stack (sentence-transformers) is installed."""
    return importlib.util.find_spec("sentence_transformers") is not None


# Core keys owned by the engine — caller extras may never override these.
_RESERVED_EXTRA_KEYS = frozenset(
    {"text", "lang", "type", "created_at", "label", "id", "_id"}
)


def _sanitize_extras(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only safe caller-supplied metadata entries.

    Drops reserved core keys and non-JSON-scalar values so a bad extra
    can never corrupt the record shape or break storage serialization.
    """
    if not isinstance(raw, dict):
        return {}
    clean: dict[str, Any] = {}
    for key, value in raw.items():
        name = str(key).strip()
        if not name or name in _RESERVED_EXTRA_KEYS:
            continue
        if value is None or isinstance(value, (str, int, float, bool)):
            clean[name] = value
        elif isinstance(value, (list, dict)):
            try:
                import json as _json

                _json.dumps(value)
            except (TypeError, ValueError):
                continue
            clean[name] = value
    return clean

class ComosDBManager:
    _instances: dict[str, "ComosDBManager"] = {}

    def __new__(cls, db_path: Path, reset: bool = False):
        key = str(Path(db_path).resolve())
        if reset:
            cls._instances.pop(key, None)
        if key not in cls._instances:
            cls._instances[key] = super().__new__(cls)
        return cls._instances[key]

    def __init__(self, db_path: Path, reset: bool = False):
        _ = str(Path(db_path).resolve())
        if getattr(self, "_initialized", False) and not reset:
            return
        self._reset_db = reset
        self._db = NebulonCosmos(
            db_dir=db_path,
            reset=self._reset_db
        )
        self._initialized = True

    def read_data(self, segment: str, include_internal:bool = False,
                  limit: int | None = None) -> list[dict[str, Any]]:
        records = self._db.read_all(segment=segment, include_internal=include_internal)
        if limit is not None and limit >= 0:
            return records[:limit]
        return records

    def count_live(self, segment: str) -> int:
        """Exact live-record count (same predicate as reads)."""
        return self._db.count_live(segment=segment)

    def insert_data(self, segment:str, document: dict[str, Any]) -> int:
        return self._db.insert(segment, document)

    def insert_many_data(self, segment: str, docs: list[dict[str, Any]]) -> list[int]:
        return self._db.insert_many(segment, docs)

    def delete_data(self, segment:str, record_id: Any) -> int:
        return self._db.delete(segment, record_id)

    def update_data(self, segment:str, document: dict[str, Any]):
        self._db.update(segment, document)

    def flush(self):
        self._db.flush()

    def close(self):
        self._db.close()

class OrbitDBManager:
    _instances: dict[tuple[str, str], "OrbitDBManager"] = {}

    def __new__(cls, db_path: Path, segment_name: str = "default", reset: bool = False,
                rank_config: RankConfig | None = None,
                flush_interval: float | None = None,
                wal_fsync_interval: int | None = None):
        key = (str(Path(db_path).resolve()), segment_name)
        if reset:
            cls._instances.pop(key, None)
        if key not in cls._instances:
            cls._instances[key] = super().__new__(cls)
        return cls._instances[key]

    def __init__(self, db_path: Path, segment_name: str = "default", reset: bool = False,
                rank_config: RankConfig | None = None,
                flush_interval: float | None = None,
                wal_fsync_interval: int | None = None):
        key = (str(Path(db_path).resolve()), segment_name)
        if getattr(self, "_initialized", False) and not reset:
            self.set_durability(
                flush_interval=flush_interval,
                wal_fsync_interval=wal_fsync_interval,
            )
            return
        self._db = NebulonOrbit(
            db_dir=db_path,
            segment_name=segment_name,
            reset=reset,
            rank_config=rank_config,
            flush_interval=flush_interval,
            wal_fsync_interval=wal_fsync_interval,
        )
        self._initialized = True

    def set_durability(self,
                       flush_interval: float | None = None,
                       wal_fsync_interval: int | None = None) -> None:
        self._db.set_durability(
            flush_interval=flush_interval,
            wal_fsync_interval=wal_fsync_interval,
        )

    @classmethod
    def evict(cls, db_path: Path) -> None:
        """Drop all cached Orbit managers for a corpus (e.g. on delete)."""
        resolved = str(Path(db_path).resolve())
        for key in [k for k in cls._instances if k[0] == resolved]:
            cls._instances.pop(key, None)

    def initialize_or_flush(self):
        self._db.flush()

    def insert_vec(
        self,
        vector: np.ndarray | None = None,
        text: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[int, str | None]:
        metadata = dict(metadata or {})
        if text is not None and "text" not in metadata:
            metadata["text"] = text
        record_id, err = self._db.insert(vector=vector, metadata=metadata)
        return record_id, err

    def add_items_auto(
        self,
        vectors: Sequence[Sequence[float]],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        """Batch insert with auto-generated, contiguous record IDs."""
        return self._db.add_items_auto(vectors, metadatas)

    def search_vec(self, vector: np.ndarray | None, filter: dict, top_k: int, mode="auto",
                   query: str | None = None, rank: bool = False,
                   graph_start_node: int | None = None,
                   expand_depth: int = 1, graph_boost: float = 0.1) -> list[dict]:
        vector = vector.tolist() if isinstance(vector, np.ndarray) else vector
        mode = mode or "auto"
        expand_depth = expand_depth or 1
        graph_boost = graph_boost if graph_boost is not None else 0.1
        results = self._db.search(
            vector=vector,
            top_k=top_k,
            mode=mode,
            query=query,
            rank=rank,
            graph_start_node=graph_start_node,
            expand_depth=expand_depth,
            graph_boost=graph_boost,
        )

        if filter:
            filtered = []
            for r in results:
                meta = r.get("metadata", {}) or {}
                if all(meta.get(k) == v for k, v in filter.items()):
                    filtered.append(r)
            results = filtered

        return results

    def close(self):
        self._db.close()

    def add_relation(self, source, target, relation: str, weight: float | None = None) -> None:
        """Add a directed relationship between two nodes in the graph."""
        self._db.add_relation(source, target, relation, weight=weight)

    def load_graph(self, nodes: list[dict] | None = None,
                   edges: list[dict] | None = None) -> dict[str, Any]:
        """Bulk graph load (nodes + edges)."""
        return self._db.load_graph(nodes=nodes, edges=edges)

    def remove_relation(self, source: int, target: int, relation: str | None = None) -> None:
        """Remove a relationship between two nodes in the graph."""
        self._db.remove_relation(source, target, relation)

    def get_visualization_html(self) ->  tuple[str | None, Path | None]:
        """Return an HTML string for visualizing the graph."""
        return self._db.get_visualization_html()

    def rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int | None = None) -> list[dict[str, Any]]:
        """Re-rank existing candidate results using the Orbit ranking engine."""
        return self._db.rerank(
            query=query,
            candidates=candidates,
            top_k=top_k,
        )

    # ------------------------------------------------------------------ #
    # Record / vector inspection                                         #
    # ------------------------------------------------------------------ #
    def count(self) -> int:
        """Number of vectors currently stored."""
        return self._db.count()

    def exists(self, record_id: int) -> bool:
        """Return True if a record with this ID exists."""
        return self._db.exists(record_id)

    def get_record(self, record_id: int) -> dict[str, Any] | None:
        """Return the full record (id, vector, metadata) or None."""
        return self._db.get(record_id)

    def get_metadata(self, record_id: int) -> dict[str, Any] | None:
        """Return only the metadata of a record, or None."""
        return self._db.get_metadata(record_id)

    def get_vector(self, record_id: int) -> list[float] | None:
        """Return only the vector of a record, or None."""
        return self._db.get_vector(record_id)

    def update_vec(self, record_id: int, vector: np.ndarray | None = None,
                   metadata: dict[str, Any] | None = None) -> tuple[int, str | None]:
        """Update an existing record's vector and/or metadata."""
        if vector is not None and isinstance(vector, np.ndarray):
            vector = vector.tolist()
        return self._db.update(record_id, vector=vector, metadata=metadata)

    def delete_record(self, record_id: int) -> bool:
        """Delete a record. Returns True if it existed and was removed."""
        existed = self._db.exists(record_id)
        if existed:
            self._db.delete(record_id)
        return existed

    def delete_records(self, record_ids: list[int]) -> int:
        """Bulk-delete multiple records in one WAL group + memtable pass."""
        return self._db.delete_records(list(record_ids))

    def list_ids(self) -> list[int]:
        """Return all record IDs currently stored."""
        return self._db.list_ids()

    def get_all_records(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Return all stored vector records."""
        records = self._db.get_all()
        if limit is not None and limit >= 0:
            return records[:limit]
        return records

    def stats(self) -> dict[str, Any]:
        """Return a summary snapshot of Nova + Mesh state."""
        return self._db.stats()

    # ------------------------------------------------------------------ #
    # Graph node / edge inspection                                       #
    # ------------------------------------------------------------------ #
    def add_node(self, node_id: int, label: str | None = None) -> None:
        """Create a graph node explicitly (no vector required)."""
        self._db.add_node(node_id, label)

    def remove_node(self, node_id: int) -> None:
        """Remove a graph node and all edges connected to it."""
        self._db.remove_node(node_id)

    def get_node(self, node_id: int) -> dict[str, Any] | None:
        """Return the graph node's metadata, or None if it does not exist."""
        return self._db.get_node(node_id)

    def has_node(self, node_id: int) -> bool:
        """Return True if the node exists in the graph."""
        return self._db.has_node(node_id)

    def count_nodes(self) -> int:
        """Number of nodes currently in the graph."""
        return self._db.count_nodes()

    def count_edges(self) -> int:
        """Number of directed edges currently in the graph."""
        return self._db.count_edges()

    def has_edges(self) -> bool:
        """Return True if the graph contains at least one edge."""
        return self._db.has_edges()

    def get_edges(self) -> list[tuple[int, int, str]]:
        """Return all edges as (source, target, relation) tuples."""
        return self._db.get_edges()

    def get_all_nodes(self) -> list[dict[str, Any]]:
        """Return every graph node as {"id": ..., "metadata": ...}."""
        return self._db.get_all_nodes()

    def edges_by_relation(self, relation: str) -> list[tuple[int, int, str]]:
        """Return all edges that carry the given relation label."""
        return self._db.edges_by_relation(relation)

    def get_neighbors(self, node_id: int, direction: str = "both") -> list[tuple[int, str]]:
        """Return neighbours as (neighbor_id, relation) tuples."""
        return self._db.get_neighbors(node_id, direction)

    def get_in_neighbors(self, node_id: int) -> list[tuple[int, str]]:
        """Neighbours pointing at node_id (incoming edges)."""
        return self._db.get_in_neighbors(node_id)

    def get_out_neighbors(self, node_id: int) -> list[tuple[int, str]]:
        """Neighbours node_id points at (outgoing edges)."""
        return self._db.get_out_neighbors(node_id)

    def bfs(self, start: int, max_depth: int = 3) -> list[int]:
        """Breadth-first traversal from a start node."""
        return self._db.bfs(start, max_depth)

    def dfs(self, start: int, max_depth: int = 3) -> list[int]:
        """Depth-first traversal from a start node."""
        return self._db.dfs(start, max_depth)

    def shortest_path(self, source: int, target: int) -> list[int] | None:
        """Shortest unweighted path between two nodes, or None."""
        return self._db.shortest_path(source, target)

    def connected_components(self) -> list[Any]:
        """List of connected components (sets of node IDs)."""
        return self._db.connected_components()

# ==========================================================
#        CorpusManager
# ==========================================================

class CorpusManager:
    """CorpusManager handles validation and retrieval of corpus data and metadata."""

    _shared_metadata_db = None

    # Corpus metadata is read on nearly every request (to resolve a corpus'
    # backend type and to validate it). A short TTL cache removes the repeated
    # full segment scans; every writer below invalidates it immediately.
    _info_cache: dict | None = None
    _info_cache_at: float = 0.0
    _INFO_CACHE_TTL: float = 5.0

    @classmethod
    def invalidate_info_cache(cls) -> None:
        cls._info_cache = None
        cls._info_cache_at = 0.0

    def __init__(self):
        """Initialize CorpusManager."""
        self.storage_path = config_settings.NEBULONDB_STORAGE_PATH
        self.corpus_metadata_path = config_settings.NEBULONDB_ACCOUNTHUB_CORPUS_PATH
        self.metadata_segment = NDBMeta.Corpus.METADATA_SEGMENT_NAME
        self._validate_paths()

    @property
    def metadata_db(self):
        if CorpusManager._shared_metadata_db is None:
            CorpusManager._shared_metadata_db = ComosDBManager(db_path=self.corpus_metadata_path)
        return CorpusManager._shared_metadata_db

    def _validate_paths(self) -> None:
        """Check that essential paths exist."""
        errors = []

        if not self.storage_path.exists() or not self.storage_path.is_dir():
            errors.append(f"Nova storage path missing: {self.storage_path}")

        if errors:
            raise FileNotFoundError(" | ".join(errors))

    def _safe_corpus_path(self, corpus_name: str) -> Path:
        """Resolve a corpus name to a path guaranteed inside storage root.

        Defense-in-depth for F-04: pydantic models already allow-list names,
        but service-level callers must never trust the name. Raises
        ValueError on traversal / invalid names.
        """
        if not isinstance(corpus_name, str) or not re.match(CORPUS_NAME_PATTERN, corpus_name):
            raise ValueError(f"Invalid corpus name: {corpus_name!r}")
        base = self.storage_path.resolve()
        candidate = (base / corpus_name).resolve()
        if candidate.parent != base:
            raise ValueError(f"Corpus name escapes storage root: {corpus_name!r}")
        return candidate

    @staticmethod
    def generate_corpus_metadata(
        corpus_name: str,
        created_by: str,
        status: str,
        ndb_type: NDBMeta.Type.COSMOS,
    ) -> dict[str, str]:
        """
        Generate metadata dictionary for a new corpus.

        Args:
            corpus_name (str): Name of the corpus.
            created_by (str): User who created the corpus.
            status (str): Status of the corpus (e.g., 'active', 'deactivate', 'system').
        Returns:
            Dict[str, str]: Metadata entry.
        """
        return {
            "corpus_name": corpus_name,
            "created_at": utc_now_iso(),
            "created_by": created_by,
            "ndb_type":ndb_type,
            "status": status,
            "segments": []
        }

    def get_available_corpus_list(self) -> list[str]:
        """
        Get list of corpus directories that have matching metadata.

        Returns:
            List[str]: Matching corpus names.
        """
        try:
            vector_dirs = [d.name for d in self.storage_path.iterdir() if d.is_dir()]
            if not vector_dirs:
                return []
            metadata_names = {
                record["corpus_name"]
                for record in self.metadata_db.read_data(segment=self.metadata_segment)
                if record.get("corpus_name")
            }
            if not metadata_names:
                return []
            return sorted(set(vector_dirs) & set(metadata_names))
        except Exception as e:
            logger.debug("get_available_corpus_list failed: %s", e)
            return []

    def get_corpus_info(self) -> dict[str, dict[str, Any]]:
        """
        Retrieve metadata info (name, ndb_type, status, created_by, created_at)
        for every corpus present in metadata, keyed by corpus name.

        Returns:
            Dict[str, Dict[str, Any]]: Corpus metadata keyed by corpus name.
        """
        info: dict[str, dict[str, Any]] = {}
        now = time.monotonic()
        cached = CorpusManager._info_cache
        if cached is not None and (now - CorpusManager._info_cache_at) < CorpusManager._INFO_CACHE_TTL:
            return cached
        try:
            for record in self.metadata_db.read_data(segment=self.metadata_segment):
                name = record.get("corpus_name")
                if name:
                    info[name] = {
                        "name": name,
                        "ndb_type": record.get("ndb_type"),
                        "status": record.get("status"),
                        "created_by": record.get("created_by"),
                        "created_at": record.get("created_at"),
                    }
        except Exception as e:
            logger.debug("get_corpus_info failed: %s", e)
            # Do not cache a transient failure: callers would then see a
            # missing corpus until the TTL expires.
            return info
        CorpusManager._info_cache = info
        CorpusManager._info_cache_at = now
        return info

    def get_corpus_status(self, corpus_name: str) -> str:
        """
        Retrieve the status of a specified corpus.

        Args:
            corpus_name (str): Name of the corpus.

        Returns:
            str: Status of the specified corpus (e.g., 'active', 'deactivate', 'system').
        """
        try:
            for record in self.metadata_db.read_data(segment=self.metadata_segment):
                if record.get("corpus_name") == corpus_name:
                    return record.get("status")
            return None
        except Exception as e:
            logger.debug("get_corpus_status failed: %s", e)
            return None

    def set_corpus_status(self, corpus_name: str, status: str) -> None:
        """
        Update the status of a specified corpus.

        Args:
            corpus_name (str): Name of the corpus to update.
            status (str): New status value (e.g., 'active', 'deactivate', 'system').
        """
        try:
            for record in self.metadata_db.read_data(segment=self.metadata_segment, include_internal=True,):
                if record.get("corpus_name") == corpus_name:
                    record["status"] = status
                    self.metadata_db.update_data(segment=self.metadata_segment, document=record)
            CorpusManager.invalidate_info_cache()
        except Exception as e:
            logger.debug("set_corpus_status failed: %s", e)
            return False

    def create_corpus(
        self,
        corpus_name: str,
        username: str,
        ndb_type: NDBMeta.Type = NDBMeta.Type.COSMOS,
        status: str = "active",
    ) -> None:
        """
        Create a new corpus.

        Args:
            corpus_name (str): Name of the corpus to create.
            username (str): Name of the user creating the corpus.
            ndb_type (NDBMeta.Type): Type of NDB backend to use (default: COSMOS).
            status (str): Status of the corpus (default: 'active').
        """

        corpus_path = self._safe_corpus_path(corpus_name)

        if ndb_type == NDBMeta.Type.ORBIT:
            # Corpus creation only registers the corpus + creates the directory.
            # The ORBIT storage tree is built lazily on the first segment load,
            # so no default (=spurious) segment directory is created here.
            corpus_path.mkdir(parents=True, exist_ok=True)
        else:
            ComosDBManager(corpus_path)

        metadata = self.generate_corpus_metadata(
            corpus_name=corpus_name,
            created_by=username,
            status=status,
            ndb_type=ndb_type,
        )
        self.metadata_db.insert_data(segment=self.metadata_segment, document=metadata)
        CorpusManager.invalidate_info_cache()
        CorpusManager.invalidate_info_cache()

    def delete_corpus(self, corpus_name: str):
        """
        Delete an existing corpus.

        Args:
            corpus_name (str): Name of the corpus to Delete
        """
        corpus_path = self._safe_corpus_path(corpus_name)
        if corpus_path.exists():
            shutil.rmtree(corpus_path)

        # Evict the cached singletons so a recreated corpus re-initialises
        # from disk instead of reusing the deleted instance's state.
        ComosDBManager._instances.pop(str(corpus_path.resolve()), None)
        OrbitDBManager.evict(corpus_path)

        for record in self.metadata_db.read_data(segment=self.metadata_segment, include_internal=True):
            if record.get("corpus_name") == corpus_name:
                self.metadata_db.delete_data(segment=self.metadata_segment, record_id=record["_id"])
        CorpusManager.invalidate_info_cache()

# ==========================================================
#        SegmentManager
# ==========================================================

class SegmentManager:
    """
    SegmentManager handles dynamic creation/loading of segments,
    along with vectors, payloads, and ID mapping."""

    def __init__(self, corpus_name: str, segment_name: str, ndb_type: NDBMeta.Type = NDBMeta.Type.ORBIT,
                 flush_interval: float | None = None,
                 wal_fsync_interval: int | None = None):
        """
        Initialize SegmentManager for a specific corpus.

        Args:
            corpus_name (str): Name of the corpus to manage.
            segment_name (str): Name of the segment to corpus.
            flush_interval (float, optional): Seconds between full index saves.
            wal_fsync_interval (int, optional): Accumulated WAL bytes before fsync.
        """
        self.corpus_name = corpus_name
        self.segment_name = segment_name
        self.corpus_metadata_path = config_settings.NEBULONDB_ACCOUNTHUB_CORPUS_PATH
        self.corpus_path = config_settings.NEBULONDB_STORAGE_PATH / self.corpus_name
        self.metadata_db = CorpusManager().metadata_db
        self.metadata_segment = CorpusManager().metadata_segment
        self._validate_checks()
        self.ndb_type = ndb_type
        if ndb_type == NDBMeta.Type.ORBIT:
            self.db_manager = OrbitDBManager(
                self.corpus_path,
                segment_name=self.segment_name,
                flush_interval=flush_interval,
                wal_fsync_interval=wal_fsync_interval,
            )
        else:
            self.db_manager = ComosDBManager(self.corpus_path)
        self.embedding_model = SemanticEmbeddingModel()
        self._validate_paths()

    def set_durability(self,
                       flush_interval: float | None = None,
                       wal_fsync_interval: int | None = None) -> None:
        """Tune the durability/latency trade-off for this segment at runtime."""
        if self.ndb_type == NDBMeta.Type.ORBIT:
            self.db_manager.set_durability(
                flush_interval=flush_interval,
                wal_fsync_interval=wal_fsync_interval,
            )

    RELATION_SOURCE_COLS = ("source", "source_id", "src", "from_id", "from")
    RELATION_TARGET_COLS = ("target", "target_id", "dst", "to_id", "to")
    # NOTE: "label" is deliberately NOT auto-detected here – in this codebase
    # it is the node-label convention (metadata["label"], mesh FIELD_LABEL),
    # so datasets with an entity-name "label" column would otherwise produce
    # relations named after the entities. Pass relation_column explicitly to
    # opt in.
    RELATION_LABEL_COLS = ("relation", "rel", "edge_type", "relationship")

    def _validate_checks(self) -> None:
        """Perform validation checks on corpus metadata."""
        if not self._corpus_exists():
            raise FileNotFoundError(f"Corpus '{self.corpus_name}' not found in metadata.")

    def _corpus_exists(self) -> bool:
        """Return True if this corpus has a metadata record."""
        try:
            return bool(CorpusManager().get_corpus_info().get(self.corpus_name))
        except Exception as e:
            logger.debug("_corpus_exists check failed: %s", e)
            return False

    def _validate_paths(self) -> None:
        """Check that essential paths exist."""
        errors = []
        if not self.corpus_path.exists() or not self.corpus_path.is_dir():
            errors.append(f"Nova storage path missing: {self.corpus_path}")
        if errors:
            raise FileNotFoundError(" | ".join(errors))

    def _load_relations(
            self,
            segment_dataset: pl.DataFrame,
            relations: list[tuple[int, int, str]] | None = None,
            source_column: str | None = None,
            target_column: str | None = None,
            relation_column: str | None = None,
        ) -> list[str]:
            """
            Upload graph relations from explicit tuples and/or DataFrame columns.

            Returns:
                Tuple[int, List[str]]: (number of relations added, error messages).
            """
            errors: list[str] = []
            total_added = 0

            # 1) Explicit (source, target, relation) tuples
            if relations:
                for item in relations:
                    try:
                        source, target, relation = item[0], item[1], item[2]
                    except (IndexError, TypeError):
                        errors.append(f"Invalid relation tuple: {item}")
                        continue
                    try:
                        self.db_manager.add_relation(int(source), int(target), str(relation))
                        total_added += 1
                    except WalDurabilityError:
                        raise
                    except Exception as e:
                        errors.append(f"Relation {source}->{target}: {e}")

            # 2) Relations from DataFrame columns (auto-detect when not specified)
            src_col = source_column or next(
                (c for c in self.RELATION_SOURCE_COLS if c in segment_dataset.columns), None
            )
            tgt_col = target_column or next(
                (c for c in self.RELATION_TARGET_COLS if c in segment_dataset.columns), None
            )
            rel_col = relation_column or next(
                (c for c in self.RELATION_LABEL_COLS if c in segment_dataset.columns), None
            )

            if src_col and tgt_col:
                if src_col not in segment_dataset.columns or tgt_col not in segment_dataset.columns:
                    errors.append(f"Relation columns not found in dataset: '{src_col}', '{tgt_col}'")
                else:
                    default_label = "related"
                    for idx in range(segment_dataset.height):
                        try:
                            source = segment_dataset[src_col][idx]
                            target = segment_dataset[tgt_col][idx]
                            if source is None or target is None:
                                continue
                            label = (
                                segment_dataset[rel_col][idx]
                                if rel_col and rel_col in segment_dataset.columns
                                else default_label
                            )
                            weight = None
                            if "weight" in segment_dataset.columns:
                                weight = segment_dataset["weight"][idx]
                            self.db_manager.add_relation(source, target, str(label or default_label), weight=weight)
                            total_added += 1
                        except WalDurabilityError:
                            raise
                        except Exception as e:
                            errors.append(f"Relation row {idx}: {e}")

            return total_added, errors


    def get_segment_list(self) -> list[str]:
        """
        Get the list of segments registered for this corpus.

        Returns:
            List[str]: Segment names recorded in the corpus metadata.
        """
        try:
            for record in self.metadata_db.read_data(segment=self.metadata_segment, include_internal=True):
                if record.get("corpus_name") == self.corpus_name:
                    segments = record.get("segments") or []
                    return [s.get("name") for s in segments if isinstance(s, dict) and s.get("name")]
        except Exception as e:
            logger.debug("segment list read failed: %s", e)
            return []
        return []

    def get_segment_metadata(self) -> list[dict[str, Any]]:
        """
        Get full segment metadata for this corpus.

        Each entry carries ``inserted`` (cumulative writes) and ``live``
        (exact live-record count, same predicate as reads; falls back to
        ``inserted`` when the backend cannot count, e.g. orbit stores).
        """
        try:
            for record in self.metadata_db.read_data(segment=self.metadata_segment, include_internal=True):
                if record.get("corpus_name") == self.corpus_name:
                    entries = [dict(s) for s in (record.get("segments") or []) if isinstance(s, dict)]
                    counter = getattr(self.db_manager, "count_live", None) if hasattr(self, "db_manager") else None
                    if callable(counter):
                        for entry in entries:
                            name = entry.get("name")
                            if not name:
                                continue
                            try:
                                entry["live"] = int(counter(name))
                            except Exception as e:
                                logger.debug("live count failed for %s: %s", name, e)
                    return entries
        except Exception as e:
            logger.debug("segment entries read failed: %s", e)
            return []
        return []

    @staticmethod
    def _determine_column_mode(set_columns) -> tuple[str, list]:
        """
        Determine column selection mode and normalize set_columns.

        Args:
            set_columns (str | list | None): User's column selection

        Returns:
            (mode, columns): A tuple where mode is one of ColumnPick.FIRST_COLUMN,
                            ColumnPick.ALL, "LIST", or None; and columns is a list of column names (if applicable).
        """
        mode = None

        if isinstance(set_columns, str):
            val = set_columns.strip().lower()
            if val in ("first column", "first"):
                mode = ColumnPick.FIRST_COLUMN
            elif val in ("all", "all columns"):
                mode = ColumnPick.ALL
            else:
                mode = "LIST"
            return mode, [set_columns]

        elif isinstance(set_columns, list):
            if len(set_columns) == 1 and str(set_columns[0]).strip().lower() in ("first column", "first", "all"):
                val = str(set_columns[0]).strip().lower()
                if val in ("first column", "first"):
                    mode = ColumnPick.FIRST_COLUMN
                elif val in ("all", "all columns"):
                    mode = ColumnPick.ALL
            else:
                mode = "LIST"
            return mode, set_columns

        return mode, []

    def register_segment(
        self,
        corpus_name: str,
        segment_name: str,
        inserted: int = 0,
        created_at: str | None = None,
    ) -> bool:
            """
            Record a segment in the corpus metadata.

            Adds a segment entry (only once per name) to the corpus record's
            ``segments`` list and persists it.

            Args:
                corpus_name: Name of the corpus.
                segment_name: Name of the segment to register.
                inserted: Number of records inserted during the segment load.
                created_at: ISO timestamp for the load (defaults to now).

            Returns:
                bool: True if the corpus record was found and updated.
            """
            if inserted <= 0:
                return False
            created_at = created_at
            try:
                for record in self.metadata_db.read_data(segment=self.metadata_segment, include_internal=True):
                    if record.get("corpus_name") == corpus_name:
                        segments = record.setdefault("segments", [])
                        names = {s.get("name") for s in segments if isinstance(s, dict)}
                        if segment_name not in names:
                            segments.append({
                                "name": segment_name,
                                "inserted": inserted,
                                "created_at": created_at,
                            })
                        else:
                            for s in segments:
                                if isinstance(s, dict) and s.get("name") == segment_name:
                                    s["inserted"] = s.get("inserted", 0) + inserted
                                    break
                        record["segments"] = segments
                        self.metadata_db.update_data(segment=self.metadata_segment, document=record)
                        CorpusManager.invalidate_info_cache()
                        return True
            except Exception as e:
                logger.debug("segment metadata update failed: %s", e)
                return False
            return False

    @staticmethod
    def determine_columns_to_process(segment_dataset: pl.DataFrame, set_columns) -> dict:
        """
        Determine which columns to process based on set_column_vector parameter.

        Args:
            segment_dataset: Polars DataFrame
            set_column_vector: Column selection criteria

        Returns:
            dict: {
                "success": bool,
                "message": list of column names (if success=True),
                "message": str (if success=False)
            }
        """

        if isinstance(segment_dataset, dict):
            segment_dataset = pl.DataFrame(segment_dataset)
        elif not isinstance(segment_dataset, pl.DataFrame):
            return {"success": False, "message": "Input 'segment_dataset' must be convertible to a DataFrame"}

        # Check if dataset is empty
        if segment_dataset.height == 0:
            return {"success": False, "message": "Dataset is empty","columns": []}

        mode, set_columns = SegmentManager._determine_column_mode(set_columns)

        if mode == ColumnPick.FIRST_COLUMN:
            if not segment_dataset.columns:
                return {"success": False, "message": "Dataset has no columns", "columns": []}
            columns_to_process = [segment_dataset.columns[0]]
        elif mode == ColumnPick.ALL:
            columns_to_process = [col for col in segment_dataset.columns if segment_dataset[col].dtype == pl.Utf8]
            if not columns_to_process:
                return {"success": False, "message": "No text columns found in dataset","columns": []}
        elif mode == "LIST":
            missing_cols = [col for col in set_columns if col not in segment_dataset.columns]
            if missing_cols:
                return {"success": False, "message": f"Columns not found in dataset: {missing_cols}","columns": []}
            columns_to_process = [col for col in set_columns if col in segment_dataset.columns]
        else:
            return {"success": False, "message": "Invalid column selection mode","columns": []}

        if not columns_to_process:
            return {"success": False, "message": "No valid columns found to process","columns": []}

        return {"success": True, "message":"Selected Succfully", "columns": columns_to_process}

    def get_data(
        self,
        limit: int | None = None,
        include_internal: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Retrieve stored records from a backend with an optional row limit.

        Args:
            limit (int, optional): Maximum number of records to return.
            include_internal (bool): Include Cosmos internal fields.

        Returns:
            List[Dict[str, Any]]: Retrieved records (empty if backend unavailable).
        """
        # ndb_type = (ndb_type or "orbit").lower()
        if self.ndb_type == NDBMeta.Type.COSMOS:
            if not isinstance(self.db_manager, ComosDBManager):
                return []
            return self.db_manager.read_data(
                self.segment_name,
                include_internal=include_internal,
                limit=limit,
            )
        if not isinstance(self.db_manager, OrbitDBManager):
            return []
        return self.db_manager.get_all_records(limit=limit)

    def load_segment(
        self,
        segment_dataset: pl.DataFrame,
        columns: list[str],
        is_precomputed: bool = False,
        lang_type: str | None = None,
        doc_type: str | None = None,
        relations: list[tuple[int, int, str]] | None = None,
        source_column: str | None = None,
        target_column: str | None = None,
        relation_column: str | None = None,
        lang: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
        row_metadata: list[dict[str, Any] | None] | None = None,
    ) -> dict:
        """
        Load vectors from one or more columns into OrbitDB, and optionally
        upload graph relations.

        Args:
            segment_dataset: Polars DataFrame.
            columns: Columns to process (text / embedding columns).
            is_precomputed: True if columns already contain embeddings.
            lang_type: Optional language tag stored in metadata.
            doc_type: Optional document type stored in metadata.
            relations: Optional explicit list of (source_id, target_id, relation)
                       tuples to add to the graph.
            lang: Backward-compatible alias for ``lang_type``.
            source_column: Optional column name containing relation source IDs.
                           Auto-detected from common names when omitted.
            target_column: Optional column name containing relation target IDs.
                           Auto-detected from common names when omitted.
            relation_column: Optional column name containing the relation label.
                             Defaults to "related" when omitted.
            extra_metadata: Optional caller-supplied key/values merged into
                            every record (COSMOS: top-level document fields;
                            ORBIT: metadata dict). Reserved core keys
                            (``text``/``lang``/``type``/``created_at``/
                            ``label``/``id``) are ignored.
            row_metadata: Optional per-row dicts (aligned by row index);
                          a row's own keys win over ``extra_metadata``.

        Returns:
            dict containing success status and statistics.
        """

        total_inserted = 0
        total_skipped = 0
        total_relations = 0
        errors = []
        created_at = utc_now_iso()

        if lang is not None and lang_type is None:
            lang_type = lang

        base_extras = _sanitize_extras(extra_metadata)
        row_extras = (
            [(_sanitize_extras(r) if isinstance(r, dict) else {}) for r in row_metadata]
            if row_metadata is not None
            else []
        )

        def _extras_for(row_idx: int) -> dict[str, Any]:
            merged: dict[str, Any] = dict(base_extras)
            if 0 <= row_idx < len(row_extras):
                merged.update(row_extras[row_idx])
            return merged

        is_orbit = self.ndb_type == NDBMeta.Type.ORBIT

        for col in columns:

            if col not in segment_dataset.columns:
                errors.append(f"Column '{col}' not found in dataset")
                continue

            try:
                if not is_orbit:
                    # COSMOS: store documents directly, no vectorisation.
                    # Documents are batched and written via the engine's
                    # single-WAL-write `insert_many`, falling back to
                    # row-by-row inserts to isolate failing rows.
                    texts = segment_dataset[col].fill_null("").to_list()
                    batch = []
                    for row_idx, text in enumerate(texts):
                        if not text.strip():
                            total_skipped += 1
                            continue
                        document = {
                            "text": text,
                            "lang": normalize_lang(lang_type),
                            "type": normalize_doc_type(doc_type),
                            "created_at": created_at,
                            **_extras_for(row_idx),
                        }
                        batch.append(document)
                    if batch:
                        try:
                            self.db_manager.insert_many_data(
                                segment=self.segment_name,
                                docs=batch,
                            )
                            total_inserted += len(batch)
                        except WalDurabilityError:
                            raise
                        except Exception as e:
                            errors.append(f"Cosmos batch in {col}: {e}")
                            for idx, document in enumerate(batch):
                                try:
                                    self.db_manager.insert_data(
                                        segment=self.segment_name,
                                        document=document,
                                    )
                                    total_inserted += 1
                                except WalDurabilityError:
                                    raise
                                except Exception as err:
                                    errors.append(f"Cosmos Row {idx} in {col}: {err}")
                    continue

                if is_precomputed:
                    vectors_list = segment_dataset[col].to_list()

                    if not vectors_list:
                        total_skipped += 1
                        continue

                    embeddings = np.asarray(vectors_list, dtype=np.float32)
                    texts = [""] * len(embeddings)

                else:
                    texts = segment_dataset[col].fill_null("").to_list()

                    if not any(text.strip() for text in texts):
                        errors.append(f"Column '{col}' has no valid text")
                        total_skipped += 1
                        continue

                    # NOT pre-computed: we must embed the text ourselves, which
                    # requires the optional ml stack (sentence-transformers).
                    if not _ml_available():
                        errors.append(f"Column '{col}': {ML_INSTALL_HINT}")
                        continue

                    embeddings = self.embedding_model.encode(
                        texts,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                    ).astype(np.float32)

                # Build per-row metadata once so the whole column can be
                # inserted in a single WAL group + batch HNSW upsert.
                metadatas: list[dict[str, Any]] = []
                for idx, text in enumerate(texts):
                    if not text.strip() and is_precomputed:
                        text = ""

                    metadata = {
                        "lang": normalize_lang(lang_type),
                        "type": normalize_doc_type(doc_type),
                        "created_at": created_at,
                        **_extras_for(idx),
                    }

                    name = None
                    if "name" in segment_dataset.columns:
                        raw_name = segment_dataset["name"][idx]
                        if raw_name is not None:
                            name = str(raw_name)
                    if name:
                        metadata["label"] = name

                    metadata.setdefault("text", text)
                    metadatas.append(metadata)

                try:
                    new_ids = self.db_manager.add_items_auto(
                        vectors=embeddings.tolist(),
                        metadatas=metadatas,
                    )
                    total_inserted += len(new_ids)
                except Exception as batch_err:
                    errors.append(
                        f"{col}: batch insert failed ({batch_err}); falling back row-by-row"
                    )
                    for idx, (vec, text) in enumerate(zip(embeddings, texts, strict=True)):
                        if not text.strip() and is_precomputed:
                            text = ""

                        _, err = self.db_manager.insert_vec(
                            vector=vec.tolist(),
                            text=text,
                            metadata=metadatas[idx],
                        )
                        if err:
                            errors.append(f"Row {idx} in {col}: {err}")
                        else:
                            total_inserted += 1

            except WalDurabilityError:
                raise
            except Exception as e:
                errors.append(f"{col}: {str(e)}")

        # ---- Graph relation upload (ORBIT only) ----
        if is_orbit:
            relations_added, relation_errors = self._load_relations(
                segment_dataset=segment_dataset,
                relations=relations,
                source_column=source_column,
                target_column=target_column,
                relation_column=relation_column,
            )
            total_relations = relations_added
            errors.extend(relation_errors)

        if is_orbit:
            self.db_manager.initialize_or_flush()

        if total_inserted > 0:
            self.register_segment(
                corpus_name=self.corpus_name,
                segment_name=self.segment_name,
                inserted=total_inserted,
                created_at=created_at,
            )

        return {
            "success": len(errors) == 0,
            "inserted": total_inserted,
            "skipped": total_skipped,
            "relations_added": total_relations,
            "errors": errors,
        }

    def load_graph(
        self,
        nodes: list[dict] | None = None,
        edges: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Bulk graph load into an ORBIT corpus (auto-weight, label resolution)."""
        if self.ndb_type != NDBMeta.Type.ORBIT:
            return {"success": False, "message": "load_graph requires an ORBIT corpus"}
        added = self.db_manager.load_graph(nodes=nodes, edges=edges)
        self.db_manager.initialize_or_flush()
        return {"success": True, **added}

    def get_graph(self) -> dict[str, Any]:
        """Return the current node + edge snapshot for an ORBIT corpus."""
        if self.ndb_type != NDBMeta.Type.ORBIT:
            return {"nodes": [], "edges": []}
        return {
            "nodes": self.db_manager.get_all_nodes(),
            "edges": self.db_manager.get_edges(),
        }

    def search_vector(
        self,
        search_item: str,
        top_k: int | None = None,
        set_columns: list[str] | None = None,
        min_score: float | None = None,
        lang_type: str | None = None,
        doc_type: str | None = None,
        mode: str | None = None,
        rank: bool | None = False,
        graph_start_node: int | None = None,
        expand_depth: int | None = None,
        graph_boost: float | None = None,
        lang: str | None = None,
        query_vector: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Search for nearest neighbors of a vector across all segments in a namespace.

        Args:
            search_item (str): The text query.
            query_vector (list[float], optional): Pre-computed query embedding.
                           When supplied, the embedding model is skipped entirely,
                           so search works on a core-only install (no 'ml' extras).
            top_k (int): Number of top results to return.
            set_columns (list): Restrict returned metadata to these columns.
            min_score (float): Minimum normalised score threshold in [0.0, 1.0].
                               Scores are min-max normalised across the result set
                               so 0.5 means "top half by relative relevance".
            lang_type (str): Optional language filter applied at retrieval time.
            doc_type (str): Optional document-type filter applied at retrieval time.
            mode (str): Search mode ('auto', 'nova', 'hybrid', 'mesh'). Default 'auto'.
            rank (bool): When True, apply multi-signal ranking (vector + BM25 +
                         metadata + importance + freshness) instead of raw
                         retrieval order.
            graph_start_node (int, optional): Seed node for graph traversal.
                         Required for 'mesh' mode; expands neighbours around the
                         seed in 'hybrid' mode.
            expand_depth (int): Max BFS depth for graph expansion. Default 1.
            graph_boost (float): Score assigned to nodes discovered via graph
                         expansion in 'hybrid' mode. Default 0.1.

        Ranking behaviour (RRF fusion, re-ranking, weights, half-life) is
        controlled via the RankConfig passed to OrbitDBManager at construction.

        Returns:
            List[Dict]: Search results with id, normalised score, text, and metadata.
        """

        column_mode, set_columns = self._determine_column_mode(set_columns)

        if lang is not None and lang_type is None:
            lang_type = lang

        filter_ = {}
        if lang_type:
            filter_["lang"] = lang_type
        if doc_type:
            filter_["type"] = doc_type


        query_vec = (
            np.asarray(query_vector, dtype=np.float32)
            if query_vector is not None
            else None
        )
        if query_vec is not None and query_vec.size == 0:
            raise ValueError("query_vector must contain at least one element")

        # Pure graph traversal (mode='mesh') does not use a query vector, so do
        # not pay for an embedding pass (or require the ml stack) for it.
        is_mesh = (mode or "").strip().lower() == "mesh"
        if query_vec is None and not is_mesh:
            # No pre-computed vector supplied: embedding the query text on the
            # fly requires the optional ml stack (sentence-transformers).
            if not _ml_available():
                raise RuntimeError(ML_INSTALL_HINT)
            query_vec = self.embedding_model.encode(
                search_item,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype("float32")

        if query_vec is not None and hasattr(query_vec, "flatten"):
            query_vec = query_vec.flatten()

        # Perform search using Orbit
        results = self.db_manager.search_vec(
            vector=query_vec,
            filter=filter_,
            top_k=top_k or 10,
            mode=mode,
            query=search_item,
            rank=rank,
            graph_start_node=graph_start_node,
            expand_depth=expand_depth,
            graph_boost=graph_boost,
        )
        if results:
            raw_scores = [r.get("score", 0.0) for r in results]
            min_raw = min(raw_scores)
            max_raw = max(raw_scores)
            score_range = max_raw - min_raw

            for r in results:
                if score_range > 0:
                    r["score"] = float(round(float(r.get("score", 0.0) - min_raw) / float(score_range), 6))
                else:
                    # All scores identical → every result is equally relevant
                    r["score"] = 1.0

        # Apply min_score filter against the normalised [0, 1] scores
        if min_score is not None:
            results = [r for r in results if r.get("score", 0.0) >= min_score]

        # Limit metadata to set_columns if requested
        if set_columns and column_mode == "LIST":
            for r in results:
                meta = r.get("metadata", {})
                r["metadata"] = {k: meta.get(k) for k in set_columns if k in meta}

        return results
