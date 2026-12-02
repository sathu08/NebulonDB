"""
NDB Configuration
==========================================================

This module handles configuration settings for the NDB API.

"""

import os
import shutil
import contextlib
import sys
import tempfile

from pathlib import Path
from string import Template

from configparser import ConfigParser

from platformdirs import user_cache_dir

# F-15: unify dual import styles (``db.ndb_settings`` vs
# ``ndb_host.db.ndb_settings``) so the config singleton is truly shared.
_sys_mod = sys.modules.get(__name__)
if _sys_mod is not None:
    sys.modules.setdefault("db.ndb_settings", _sys_mod)
    sys.modules.setdefault("ndb_host.db.ndb_settings", _sys_mod)

from utils.constants import AuthenticationConfig, NDBMeta
from utils.logger import NebulonDBLogger


# ==========================================================
#        Initialize Logger
# ==========================================================

logger = NebulonDBLogger().get_logger()

# ==========================================================
#        NDBConfig
# ==========================================================

class NDBConfig:
    """
    NebulonDB Configuration Loader

    Loads configuration from a specified config file (default: `nebulondb.cfg`),
    supports environment overrides, safely resolves variables using
    string.Template and os.path.expandvars, and enforces secure permissions
    on sensitive directories.

    F-15: singleton per resolved config path so runtime reloads are visible
    to every module. Use ``NDBConfig.shared()`` or the existing constructor;
    call ``reload()`` after a dashboard PUT instead of rebinding names.
    """

    _instances: dict[str, "NDBConfig"] = {}

    def __new__(cls, config_path: str | Path = None):
        # Resolve the key without touching the filesystem beyond env/cwd.
        if config_path is None:
            neb_home = os.environ.get('NEBULONDB_HOME', os.getcwd())
            if 'NEBULONDB_HOME' not in os.environ:
                logger.warning(
                    "NEBULONDB_HOME is not set; using current directory %s. "
                    "Set NEBULONDB_HOME explicitly to avoid picking up another folder's config.",
                    os.getcwd(),
                )
            key = str((Path(neb_home) / "nebulondb.cfg").resolve())
        else:
            key = str(Path(config_path).resolve())
        existing = cls._instances.get(key)
        if existing is not None:
            return existing
        inst = super().__new__(cls)
        cls._instances[key] = inst
        inst._ndb_initialized = False
        return inst

    def __init__(self, config_path: str | Path = None):
        """
        Initialize the NebulonDB configuration loader.

        Args:
            config_path (str): Path to the configuration file.
        """

        if config_path is None:
            neb_home = os.environ.get('NEBULONDB_HOME', os.getcwd())
            config_path = Path(neb_home) / "nebulondb.cfg"
        else:
            config_path = Path(config_path)

        self.config_path = config_path.resolve()
        if not self.config_path.exists():
            # Drop the cached singleton entry so a later retry can succeed.
            type(self)._instances.pop(str(self.config_path), None)
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        if not os.access(self.config_path, os.R_OK):
            # ConfigParser.read() silently swallows this and the failure
            # surfaces later as a misleading "Missing required section".
            # Fail fast instead (P6-1 hard check): a group/non-owner OS user
            # hitting a 600 config gets a permission error, not a KeyError.
            type(self)._instances.pop(str(self.config_path), None)
            raise PermissionError(
                f"Config file exists but is not readable by this OS user: {self.config_path}. "
                f"Run the server as the file owner, or fix ownership/permissions "
                f"(e.g. chown $(whoami) '{self.config_path}' / chmod 600 '{self.config_path}')."
            )

        # F-15: same-path constructions share one object; re-init refreshes it.
        if getattr(self, "_ndb_initialized", False) and getattr(self, "_config", None) is not None:
            # Refresh in place so every holder sees the reload.
            self.reload()
            return

        try:
            self._config = ConfigParser()
            self._config.read(self.config_path, encoding=AuthenticationConfig.ENCODING)
        except Exception as e:
            raise RuntimeError(f"Failed to load config file '{self.config_path}': {e}") from e

        self._validate_sections()
        self._apply_env_override()
        self._load_paths()
        self._load_logging()
        self._load_search_config()
        self._load_rank_config()
        self._load_segments()
        self._load_server()
        self._load_powerloss()
        self._load_llm()
        self._check_secure_permissions()
        self._ndb_initialized = True

    @classmethod
    def shared(cls, config_path: str | Path = None) -> "NDBConfig":
        """Return the shared instance (same as calling the constructor)."""
        return cls(config_path)

    def reload(self) -> "NDBConfig":
        """Re-read the config file into this shared instance (F-15)."""
        try:
            cfg = ConfigParser()
            cfg.read(self.config_path, encoding=AuthenticationConfig.ENCODING)
        except Exception as e:
            raise RuntimeError(f"Failed to load config file '{self.config_path}': {e}") from e
        self._config = cfg
        self._validate_sections()
        self._apply_env_override()
        self._load_paths()
        self._load_logging()
        self._load_search_config()
        self._load_rank_config()
        self._load_segments()
        self._load_server()
        self._load_powerloss()
        self._load_llm()
        self._check_secure_permissions()
        return self

    # ------------------------------
    #  Private Utility Methods
    # ------------------------------

    @staticmethod
    def _resolve_path(path_vars: dict, value: str) -> Path:
        """Resolve variables using provided path_vars and environment, return a Path."""
        resolved = os.path.expandvars(Template(value).safe_substitute(path_vars))
        return Path(resolved).resolve()

    def _write(self):
        """Persist current config state back to disk (F-13: atomic + 600)."""
        tmp = None
        try:
            fd, tmp = tempfile.mkstemp(
                dir=str(self.config_path.parent),
                prefix=self.config_path.name + ".",
                suffix=".tmp",
            )
            with os.fdopen(fd, "w", encoding=AuthenticationConfig.ENCODING) as f:
                self._config.write(f)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    logger.warning("Config fsync failed for %s", self.config_path)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.config_path)
        finally:
            if tmp is not None:
                with contextlib.suppress(OSError):
                    if Path(tmp).exists() and Path(tmp).resolve() != self.config_path:
                        os.remove(tmp)

    def _write_key(self, section: str, key: str, value: str) -> None:
        """Update one key in the config file in place, preserving comments.

        F-13: ``ConfigParser.write`` drops every comment, so routine runtime
        updates (env override, key generation, cache migration) used to wipe
        hand-written notes. This edits only the target line — or appends it
        to the section when absent — and swaps the file atomically
        (tmp + ``os.replace`` + 600). Falls back to a full ``_write()`` when
        the value spans lines or the section/key cannot be located textually.
        The in-memory ``_config`` is always updated first, so state stays
        consistent even if the file write fails (callers log a warning).
        """
        self._config.set(section, key, value)
        if "\n" in value or "\r" in value:
            self._write()
            return
        try:
            text = self.config_path.read_text(encoding=AuthenticationConfig.ENCODING)
        except OSError:
            raise
        lines = text.splitlines(keepends=True)
        want_sec = section.strip().lower()
        want_key = key.strip().lower()
        in_sec = False
        sec_idx = -1
        next_sec_idx = -1
        patched = False
        for i, line in enumerate(lines):
            s = line.strip()
            if s.startswith("[") and s.endswith("]") and len(s) > 2:
                if in_sec and next_sec_idx == -1:
                    next_sec_idx = i
                name = s[1:-1].strip().lower()
                in_sec = name == want_sec
                if in_sec and sec_idx == -1:
                    sec_idx = i
                continue
            if not in_sec or patched:
                continue
            if not s or s.startswith(("#", ";")):
                continue
            for sep in ("=", ":"):
                if sep not in line:
                    continue
                k, _, _v = line.partition(sep)
                if k.strip().lower() == want_key:
                    eol = "\r\n" if line.endswith("\r\n") else "\n"
                    lines[i] = f"{k}{sep} {value}{eol}"
                    patched = True
                    break
        if not patched:
            if sec_idx == -1:
                self._write()
                return
            insert_at = next_sec_idx if next_sec_idx != -1 else len(lines)
            lines.insert(insert_at, f"{key} = {value}\n")
        tmp = None
        try:
            fd, tmp = tempfile.mkstemp(
                dir=str(self.config_path.parent),
                prefix=self.config_path.name + ".",
                suffix=".tmp",
            )
            with os.fdopen(fd, "w", encoding=AuthenticationConfig.ENCODING) as f:
                f.writelines(lines)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    logger.warning("Config fsync failed for %s", self.config_path)
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.config_path)
        finally:
            if tmp is not None:
                with contextlib.suppress(OSError):
                    if Path(tmp).exists() and Path(tmp).resolve() != self.config_path:
                        os.remove(tmp)

    def _check_secure_permissions(self) -> None:
        """F-05: warn when the config or secrets dir is group/other-accessible.

        The config and Storage/Secrets (plaintext user store + corpus
        metadata; passwords only as bcrypt hashes) should be owner-only
        (600/700). This check only warns — use chmod 600 / 700 to fix.
        """
        try:
            mode = self.config_path.stat().st_mode
            if mode & 0o077:
                logger.warning(
                    "Insecure permissions on %s (%o): run 'chmod 600 %s'.",
                    self.config_path, mode & 0o777, self.config_path,
                )
        except OSError:
            pass
        try:
            secrets_path = getattr(self, "NEBULONDB_ACCOUNTHUB_CORPUS_PATH", None)
            if secrets_path is not None and Path(secrets_path).exists():
                smode = Path(secrets_path).stat().st_mode
                if smode & 0o077:
                    logger.warning(
                        "Insecure permissions on secrets dir %s (%o): "
                        "run 'chmod 700 %s'.",
                        secrets_path, smode & 0o777, secrets_path,
                    )
        except OSError:
            pass

    def assert_runtime_writable(self) -> None:
        """P6-1 hard check: fail fast when this OS user cannot run the server.

        Called by server start and user creation (not by plain config loads,
        so read-only tools like ``check_manifest`` keep working). Raises
        ``PermissionError`` listing every unwritable location instead of
        failing later with obscure errors (missing-section KeyError, WAL
        write failures, silently lost users).
        """
        problems: list[str] = []
        if not os.access(self.config_path, os.W_OK):
            problems.append(
                f"config file not writable: {self.config_path} "
                f"(run as the file owner, or chown/chmod 600 it)"
            )
        targets = (
            ("Storage", getattr(self, "NEBULONDB_STORAGE_PATH", None)),
            ("logs", getattr(self, "NEBULONDB_LOG_PATH", None)),
        )
        for label, p in targets:
            if p is None:
                continue
            p = Path(p)
            probe = p if p.exists() else p.parent
            if not (os.access(probe, os.W_OK | os.X_OK)):
                problems.append(
                    f"{label} dir not writable: {p} "
                    f"(run as the directory owner, or fix ownership/permissions)"
                )
        if problems:
            raise PermissionError(
                "NebulonDB cannot run as this OS user (permission denied): "
                + "; ".join(problems)
            )

    def _validate_sections(self):
            required_sections = ['paths','vector', 'hnsw', 'server']
            for section in required_sections:
                if section not in self._config:
                    raise KeyError(f"Missing required section: '{section}' in config file.")

            if 'NEBULONDB_HOME' not in self._config['paths']:
                raise KeyError("Missing 'NEBULONDB_HOME' in [paths] section.")

    def _apply_env_override(self):
        # Override NEBULONDB_HOME (F-13: in-place edit preserves comments).
        env_home = os.environ.get('NEBULONDB_HOME')
        if env_home and self._config.get('paths', 'NEBULONDB_HOME') != env_home:
            try:
                self._write_key('paths', 'NEBULONDB_HOME', env_home)
            except OSError:
                logger.warning("Could not write back NEBULONDB_HOME to %s", self.config_path)

    # ------------------------------
    # Load Config Sections
    # ------------------------------

    def _load_paths(self):
        paths = dict(self._config['paths'])
        configured = Path(self._resolve_path(paths, self._config.get('paths', 'NEBULONDB_HOME')))
        # F-14: hard-coded Linux homes (e.g. /home/sathya/...) do not exist on
        # other machines. If the configured home is missing and no explicit
        # NEBULONDB_HOME env is set, fall back to the config file's directory
        # instead of silently using a wrong cwd-relative location.
        if not configured.exists() and not os.environ.get('NEBULONDB_HOME'):
            logger.warning(
                "Configured NEBULONDB_HOME %s does not exist; falling back to %s. "
                "Set NEBULONDB_HOME explicitly.",
                configured, self.config_path.parent,
            )
            configured = self.config_path.parent
        self.NEBULONDB_HOME = configured

        self.NEBULONDB_STORAGE_PATH = self.NEBULONDB_HOME / NDBMeta.Paths.STORAGE_DIR

        self.NEBULONDB_ACCOUNTHUB_CORPUS_PATH = self.NEBULONDB_STORAGE_PATH / NDBMeta.Paths.SECRETS_DIR
        self.NEBULONDB_DEFAULT_CORPUS_PATH = self.NEBULONDB_STORAGE_PATH / NDBMeta.Corpus.DEFAULT_CORPUS_NAME

        self.NEBULONDB_LOG_PATH = self.NEBULONDB_HOME / NDBMeta.Paths.LOG_DIR
        self.NEBULONDB_PID_FILE = self.NEBULONDB_HOME / NDBMeta.Paths.PID_FILE
        self.NEBULONDB_WEB_DIR =  self.NEBULONDB_HOME / NDBMeta.Paths.WEB_DIR

    def _load_llm(self):
        self.NEBULONDB_DEFAULT_MODE = self._config.getboolean('llm', 'NEBULONDB_DEFAULT_MODE', fallback=False)

        raw = self._config.get('llm', 'NEBULONDB_MODEL_CACHE_DIR', fallback='')
        # Expand ~ and $VARS so example values like ~/.cache/NebulonDB work.
        expanded = os.path.expandvars(os.path.expanduser(raw.strip())) if raw else ''
        configured = Path(expanded) if expanded else None

        # Env override wins (same pattern as NEBULONDB_HOME in _apply_env_override).
        env_cache = os.environ.get('NEBULONDB_MODEL_CACHE_DIR')
        if env_cache:
            effective = str(Path(os.path.expandvars(os.path.expanduser(env_cache.strip()))))
        elif configured is None or not configured.exists():
            # One-time migrate (Option A): stale /home/<other-user>/... or
            # missing dir -> platform cache dir, then write back so the
            # file stops lying. Old weights are moved, not re-downloaded.
            effective = str(Path(user_cache_dir(getattr(self, 'APP_NAME', None) or 'NebulonDB')))
            try:
                Path(effective).mkdir(parents=True, exist_ok=True)
            except OSError as e:
                raise PermissionError(
                    f"Model cache dir '{effective}' cannot be created (permission denied): {e}. "
                    f"Fix: mkdir -p '{effective}' with write access, or set "
                    f"NEBULONDB_MODEL_CACHE_DIR to a writable path."
                ) from e
            if configured is not None and configured.exists() and configured.resolve() != Path(effective).resolve():
                try:
                    for item in configured.iterdir():
                        dest = Path(effective) / item.name
                        if dest.exists():
                            continue
                        shutil.move(str(item), str(dest))
                except OSError:
                    logger.warning("Could not migrate model cache %s -> %s; models will re-download.",
                                   configured, effective)
            try:
                self._write_key('llm', 'nebulondb_model_cache_dir', effective)
            except OSError:
                logger.warning("Could not write back model cache dir to %s", self.config_path)
            logger.warning("Model cache dir %s missing; migrated to %s (written back one-time).",
                           configured if configured is not None else raw, effective)
        else:
            effective = str(configured)
            # Normalize ~-style values to absolute once so `cat cfg` is truthful.
            if raw.strip() != effective:
                try:
                    self._write_key('llm', 'nebulondb_model_cache_dir', effective)
                except OSError:
                    logger.warning("Could not write back model cache dir to %s", self.config_path)

        # Hard gate: cache must be creatable AND writable, or fail fast with
        # a clear permission error instead of an obscure download failure later.
        try:
            Path(effective).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise PermissionError(
                f"Model cache dir '{effective}' cannot be created (permission denied): {e}. "
                f"Fix: mkdir -p '{effective}' with write access, or set "
                f"NEBULONDB_MODEL_CACHE_DIR to a writable path."
            ) from e
        if not os.access(effective, os.W_OK | os.X_OK):
            raise PermissionError(
                f"Model cache dir '{effective}' is not writable (permission denied). "
                f"Fix: chown/chmod it (e.g. chown -R $(whoami) '{effective}' / chmod u+rwX '{effective}'), "
                f"or set NEBULONDB_MODEL_CACHE_DIR to a writable path."
            )

        self.NEBULONDB_MODEL_CACHE_DIR = effective
        self.NEBULONDB_EMBEDDING_MODEL = self._config.get('llm', 'NEBULONDB_EMBEDDING_MODEL')
        self.NEBULONDB_CROSS_ENCODER_MODEL = self._config.get('llm', 'NEBULONDB_CROSS_ENCODER_MODEL')
        self.NEBULONDB_EMBEDDING_BATCH_SIZE = self._config.getint('llm', 'NEBULONDB_EMBEDDING_BATCH_SIZE', fallback=0)
        self.NEBULONDB_CROSS_ENCODER_BATCH_SIZE = self._config.getint('llm', 'NEBULONDB_CROSS_ENCODER_BATCH_SIZE', fallback=0)
        self.NEBULONDB_EMBEDDING_MODEL_DEVICE = self._config.get('llm', 'NEBULONDB_EMBEDDING_MODEL_DEVICE', fallback='')
        self.NEBULONDB_CROSS_ENCODER_MODEL_DEVICE = self._config.get('llm', 'NEBULONDB_CROSS_ENCODER_MODEL_DEVICE', fallback='')
        self.NEBULONDB_WARM_MODELS = self._config.getboolean('llm', 'NEBULONDB_WARM_MODELS', fallback=True)

    def _load_logging(self):
        self.LOG_RETENTION_DAYS = self._config.getint('logging', 'DATE', fallback=NDBMeta.Logging.DEFAULT_RETENTION_DAYS)
        self.LOG_AUTO_DELETE = self._config.getboolean('logging', 'AUTO_DELETE', fallback=NDBMeta.Logging.DEFAULT_AUTO_DELETE)

    def _load_search_config(self):
        self.DEFAULT_CORPUS_CONFIG_DATA = {
            "dimension": self._config.getint('vector', 'DIMENSION'),
            "space": self._config.get('vector', 'SPACE'),
            "top_matches": self._config.getint('vector', 'TOP_MATCHES'),
            "min_score": self._config.getfloat('vector', 'MIN_SCORE'),
            "m": self._config.getint('hnsw', 'M'),
            "ef_construction": self._config.getint('hnsw', 'EF_CONSTRUCTION'),
            "ef_search": self._config.getint('hnsw', 'EF_SEARCH'),
            "bloom_enabled": self._config.get('bloom', 'ENABLED', fallback='false'),
            "bloom_bits_per_key": self._config.getint('bloom', 'BITS_PER_KEY', fallback=10),
            "bloom_hash_count": self._config.getint('bloom', 'HASH_COUNT', fallback=7),
        }
        self.VECTOR_COMPACTION_THRESHOLD = self._config.getfloat("vector", "COMPACTION_THRESHOLD", fallback=0.4)
        self.VECTOR_SAVE_EVERY_N = self._config.getint("vector", "SAVE_EVERY_N", fallback=100)

    def _load_rank_config(self):
        self.RANK_TOPK = self._config.getint('rank', 'RANK_TOPK', fallback=20)
        self.RANK_WEIGHTS = {
            "vector": self._config.getfloat('rank', 'WEIGHT_VECTOR', fallback=0.55),
            "bm25": self._config.getfloat('rank', 'WEIGHT_BM25', fallback=0.20),
            "metadata": self._config.getfloat('rank', 'WEIGHT_METADATA', fallback=0.10),
            "importance": self._config.getfloat('rank', 'WEIGHT_IMPORTANCE', fallback=0.10),
            "freshness": self._config.getfloat('rank', 'WEIGHT_FRESHNESS', fallback=0.05),
        }

    def _load_segments(self):
        self.FLUSH_RECORD_THRESHOLD = self._config.getint('segments', 'FLUSH_RECORD_THRESHOLD')
        self.WAL_AUTO_FLUSH = self._config.getboolean('segments', 'WAL_AUTO_FLUSH', fallback=True)
        self.WAL_FSYNC_INTERVAL = self._config.getint('segments', 'wal_fsync_interval', fallback=65536)
        self.DURABILITY_MODE = self._config.get('segments', 'durability_mode', fallback='process').strip().lower()
        if self.DURABILITY_MODE not in ('process', 'batch', 'per_ack'):
            raise ValueError(
                "Invalid durability_mode "
                f"{self.DURABILITY_MODE!r}; expected one of "
                "('process', 'batch', 'per_ack')"
            )
        self.COMPRESS_SEGMENTS = self._config.getboolean('segments', 'COMPRESS_SEGMENTS', fallback=True)
        self.BLOOM_FILTER_ENABLED = self._config.getboolean('segments', 'BLOOM_FILTER_ENABLED', fallback=True)
        self.MAX_OPEN_SEGMENTS = self._config.getint('segments', 'MAX_OPEN_SEGMENTS', fallback=50)
        self.COMPACTION_INTERVAL = self._config.getfloat('segments', 'COMPACTION_INTERVAL', fallback=60.0)
        self.MAX_SEGMENTS_BEFORE_COMPACT = self._config.getint('segments', 'MAX_SEGMENTS_BEFORE_COMPACT', fallback=10)
        self.FLUSH_INTERVAL = self._config.getfloat('segments', 'FLUSH_INTERVAL', fallback=5.0)

    def _load_server(self):
        self.APP_NAME = self._config.get('server', 'APP_NAME')
        self.HOST = self._config.get('server', 'HOST')
        self.PORT = self._config.getint('server', 'PORT')
        self.WORKERS = self._config.getint('server', 'WORKERS')
        if self.WORKERS != 1:
            logger.warning(
                "NebulonDB requires a single worker: in-memory Nova/Mesh state "
                "is not shared across processes. Forcing WORKERS=%s to 1.",
                self.WORKERS,
            )
            self.WORKERS = 1
        self.TIMEOUT = self._config.getint('server', 'TIMEOUT', fallback=30)
        self.KEEP_ALIVE = self._config.getint('server', 'KEEP_ALIVE', fallback=5)
        self.GRACEFUL_TIMEOUT = self._config.getint('server', 'GRACEFUL_TIMEOUT', fallback=30)
        self.ACCESS_LOGFILE = self._config.get('server', 'ACCESS_LOGFILE', fallback='')
        self.ERROR_LOGFILE = self._config.get('server', 'ERROR_LOGFILE', fallback='')
        self.LOG_LEVEL = self._config.get('server', 'LOG_LEVEL', fallback='info')
        self.NEBULONDB_CLEAR_CACHE = self._config.getboolean(
            'server', 'NEBULONDB_CLEAR_CACHE', fallback=True
        )

    def _load_powerloss(self):
        self.POWERLOSS_ENABLED = self._config.getboolean('powerloss', 'enabled', fallback=False)
        self.POWERLOSS_INTERVAL_SECONDS = self._config.getint('powerloss', 'interval_seconds', fallback=86400)
        modes = self._config.get('powerloss', 'modes', fallback='process,batch,per_ack')
        self.POWERLOSS_MODES = tuple(part.strip() for part in modes.split(',') if part.strip())
        workloads = self._config.get('powerloss', 'workloads', fallback='insert,bulk,mixed')
        self.POWERLOSS_WORKLOADS = tuple(part.strip() for part in workloads.split(',') if part.strip())
        self.POWERLOSS_SEGMENT = self._config.get('powerloss', 'segment', fallback='_main')
        self.POWERLOSS_SENTINEL_SEQ = NDBMeta.PowerLoss.SENTINEL_SEQ
        self.POWERLOSS_DISABLE_BACKGROUND = NDBMeta.PowerLoss.DISABLE_BACKGROUND
        self.POWERLOSS_KEEP_RUNS = self._config.getint('powerloss', 'keep_runs', fallback=7)
        self.POWERLOSS_NO_SYSCTL = self._config.getboolean('powerloss', 'no_sysctl', fallback=False)
        self.POWERLOSS_POLL_SECONDS = self._config.getint('powerloss', 'poll_seconds', fallback=60)
        self.POWERLOSS_STATE_FILE = self._config.get('powerloss', 'state_file', fallback='.powerloss_state.json')
        self.POWERLOSS_LOCK_FILE = self._config.get('powerloss', 'lock_file', fallback='.powerloss.lock')
        self._load_powerloss_harness()
        self._load_powerloss_worker()

    def _load_powerloss_harness(self):
        section = 'powerloss_harness'
        self.POWERLOSS_HARNESS_RUN_ROOT = self._config.get(section, 'run_root', fallback='/var/tmp/ndb_powerloss')
        self.POWERLOSS_HARNESS_RUN_DIR_FORMAT = self._config.get(section, 'run_dir_format', fallback='run_%Y%m%d_%H%M%S', raw=True)
        self.POWERLOSS_HARNESS_DM_REAL = NDBMeta.PowerLoss.Harness.DM_REAL
        self.POWERLOSS_HARNESS_DM_ORIGIN = NDBMeta.PowerLoss.Harness.DM_ORIGIN
        self.POWERLOSS_HARNESS_DM_SNAP = NDBMeta.PowerLoss.Harness.DM_SNAP
        self.POWERLOSS_HARNESS_DM_PREFIX = NDBMeta.PowerLoss.Harness.DM_PREFIX
        self.POWERLOSS_HARNESS_FS_LABEL = NDBMeta.PowerLoss.Harness.FS_LABEL
        self.POWERLOSS_HARNESS_SNAPSHOT_CHUNK_SIZE = self._config.getint(section, 'snapshot_chunk_size', fallback=8)
        sysctls = self._config.get(
            section, 'sysctls',
            fallback=('dirty_writeback_centisecs=0,'
                      'dirty_expire_centisecs=60000,'
                      'dirty_background_ratio=95,'
                      'dirty_ratio=95'),
        )
        self.POWERLOSS_HARNESS_SYSCTLS = {name.strip(): int(value.strip())
            for name, _, value in (
                item.partition('=') for item in sysctls.split(',') if item.strip()
            )
        }
        self.POWERLOSS_HARNESS_DEFAULT_TRIALS = self._config.getint(section, 'default_trials', fallback=20)
        self.POWERLOSS_HARNESS_DEFAULT_OPS = self._config.getint(section, 'default_ops', fallback=300)
        self.POWERLOSS_HARNESS_DEFAULT_SETUP_COUNT = self._config.getint(section, 'default_setup_count', fallback=40)
        self.POWERLOSS_HARNESS_DEFAULT_DELAY = self._config.getfloat(section, 'default_delay', fallback=0.005)
        self.POWERLOSS_HARNESS_DEFAULT_PROCESS_FSYNC_INTERVAL = self._config.getint(section, 'default_process_fsync_interval', fallback=8192)
        self.POWERLOSS_HARNESS_DEFAULT_MIN_DELAY = self._config.getfloat(section, 'default_min_delay', fallback=0.02)
        self.POWERLOSS_HARNESS_DEFAULT_MAX_DELAY = self._config.getfloat(section, 'default_max_delay', fallback=1.2)
        self.POWERLOSS_HARNESS_DEFAULT_READY_TIMEOUT = self._config.getfloat(section, 'default_ready_timeout', fallback=30.0)
        self.POWERLOSS_HARNESS_DEFAULT_SEED = self._config.getint(section, 'default_seed', fallback=20261026)
        self.POWERLOSS_HARNESS_DEFAULT_IMAGE_MB = self._config.getint(section, 'default_image_mb', fallback=256)
        self.POWERLOSS_HARNESS_DEFAULT_COW_MB = self._config.getint(section, 'default_cow_mb', fallback=512)
        self.POWERLOSS_HARNESS_CMD_TIMEOUT = self._config.getint(section, 'cmd_timeout', fallback=60)
        self.POWERLOSS_HARNESS_UMOUNT_TIMEOUT = self._config.getint(section, 'umount_timeout', fallback=20)
        self.POWERLOSS_HARNESS_CLEANUP_TIMEOUT = self._config.getint(section, 'cleanup_timeout', fallback=20)
        self.POWERLOSS_HARNESS_DM_REMOVE_ATTEMPTS = self._config.getint(section, 'dm_remove_attempts', fallback=4)
        self.POWERLOSS_HARNESS_DM_REMOVE_TIMEOUT = self._config.getint(section, 'dm_remove_timeout', fallback=20)
        self.POWERLOSS_HARNESS_LOOP_TIMEOUT = self._config.getint(section, 'loop_timeout', fallback=20)
        self.POWERLOSS_HARNESS_FSCK_TIMEOUT = self._config.getint(section, 'fsck_timeout', fallback=90)
        self.POWERLOSS_HARNESS_FSCK_REPAIR_TIMEOUT = self._config.getint(section, 'fsck_repair_timeout', fallback=120)
        self.POWERLOSS_HARNESS_MOUNT_TIMEOUT = self._config.getint(section, 'mount_timeout', fallback=30)
        self.POWERLOSS_HARNESS_RECOVERY_TIMEOUT = self._config.getint(section, 'recovery_timeout', fallback=120)
        self.POWERLOSS_HARNESS_KILL_WAIT_TIMEOUT = self._config.getint(section, 'kill_wait_timeout', fallback=15)
        self.POWERLOSS_HARNESS_READY_POLL_INTERVAL = self._config.getfloat(section, 'ready_poll_interval', fallback=0.01)
        self.POWERLOSS_HARNESS_RETRY_DELAY = self._config.getfloat(section, 'retry_delay', fallback=0.1)
        self.POWERLOSS_HARNESS_DM_RETRY_DELAY = self._config.getfloat(section, 'dm_retry_delay', fallback=0.15)
        self.POWERLOSS_HARNESS_KILL_DELAY_SEED_SALT = NDBMeta.PowerLoss.Harness.KILL_DELAY_SEED_SALT
        self.POWERLOSS_HARNESS_SEED_MODE_STRIDE = NDBMeta.PowerLoss.Harness.SEED_MODE_STRIDE
        self.POWERLOSS_HARNESS_SEED_WORKLOAD_STRIDE = NDBMeta.PowerLoss.Harness.SEED_WORKLOAD_STRIDE
        self.POWERLOSS_HARNESS_SEED_TRIAL_STRIDE = NDBMeta.PowerLoss.Harness.SEED_TRIAL_STRIDE
        self.POWERLOSS_HARNESS_SEED_MASK = NDBMeta.PowerLoss.Harness.SEED_MASK

    def _load_powerloss_worker(self):
        section = 'powerloss_worker'
        self.POWERLOSS_WORKER_DEFAULT_SEED = self._config.getint(section, 'default_seed', fallback=1)
        self.POWERLOSS_WORKER_DEFAULT_OPS = self._config.getint(section, 'default_ops', fallback=300)
        self.POWERLOSS_WORKER_DEFAULT_SETUP_COUNT = self._config.getint(section, 'default_setup_count', fallback=40)
        self.POWERLOSS_WORKER_DEFAULT_DELAY = self._config.getfloat(section, 'default_delay', fallback=0.002)
        self.POWERLOSS_WORKER_DEFAULT_WAL_FSYNC_INTERVAL = self._config.getint(section, 'default_wal_fsync_interval', fallback=65536)
        self.POWERLOSS_WORKER_IDLE_SLEEP = NDBMeta.PowerLoss.Worker.IDLE_SLEEP
        self.POWERLOSS_WORKER_BULK_INSERT_MIN = self._config.getint(section, 'bulk_insert_min', fallback=5)
        self.POWERLOSS_WORKER_BULK_INSERT_MAX = self._config.getint(section, 'bulk_insert_max', fallback=12)
        self.POWERLOSS_WORKER_MIXED_BULK_MIN = self._config.getint(section, 'mixed_bulk_min', fallback=4)
        self.POWERLOSS_WORKER_MIXED_BULK_MAX = self._config.getint(section, 'mixed_bulk_max', fallback=10)
        self.POWERLOSS_WORKER_DELETE_MIN = self._config.getint(section, 'delete_min', fallback=1)
        self.POWERLOSS_WORKER_DELETE_MAX = self._config.getint(section, 'delete_max', fallback=8)
        self.POWERLOSS_WORKER_INSERT_ROLL = self._config.getfloat(section, 'insert_roll', fallback=0.40)
        self.POWERLOSS_WORKER_BULK_ROLL = self._config.getfloat(section, 'bulk_roll', fallback=0.60)
        self.POWERLOSS_WORKER_UPDATE_ROLL = self._config.getfloat(section, 'update_roll', fallback=0.80)

    def update_model_config(self, device: str, batch_size: int, model_type: str):
        section = 'llm'
        prefix = f'NEBULONDB_{model_type.upper()}'

        device_key = f'{prefix}_MODEL_DEVICE'
        if self._config.get(section, device_key) != device:
            self._write_key(section, device_key, device)

        batch_key = f'{prefix}_BATCH_SIZE'
        if self._config.getint(section, batch_key) != batch_size:
            self._write_key(section, batch_key, str(batch_size))
