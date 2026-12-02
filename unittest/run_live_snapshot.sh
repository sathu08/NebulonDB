#!/bin/bash
# Run the live API suite against a snapshot copy of Storage (P7-1, §6).
#
# The live server on :6969 is never touched: a second server boots from a
# snapshot home on :9697, pytest runs against it, then the snapshot server
# is stopped and the snapshot deleted. Test data never lands in live Storage.
#
# Caveat: the Storage copy is taken while the live server runs, so a WAL
# tail in flight may be torn in the copy. The live suites only use unique
# names plus cleanup, so they never depend on snapshot fidelity.
#
# Usage:
#   NEBULONDB_USERNAME=<admin> NEBULONDB_PASSWORD=<admin-password> \
#       bash unittest/run_live_snapshot.sh [pytest-args...]
#   Example: NEBULONDB_USERNAME=<user> NEBULONDB_PASSWORD="$NDB_PW" \
#       bash unittest/run_live_snapshot.sh unittest/test_rbac.py -q
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SNAP_PORT="${NDB_SNAPSHOT_PORT:-9697}"
SNAP="$(mktemp -d "${TMPDIR:-/tmp}/ndb_snapshot_XXXXXX")"

cleanup() {
    echo "--- snapshot teardown ---"
    NEBULONDB_HOME="$SNAP" "$PROJECT/.venv/bin/python" "$PROJECT/nebulondb.py" stop --force >/dev/null 2>&1 || true
    rm -rf "$SNAP"
}
trap cleanup EXIT

echo "--- snapshot home: $SNAP ---"
cp "$PROJECT/nebulondb.cfg" "$SNAP/nebulondb.cfg"
ln -s "$PROJECT/ndb_host" "$SNAP/ndb_host"
mkdir -p "$SNAP/logs" "$SNAP/Storage"
cp -r "$PROJECT/Storage/." "$SNAP/Storage/"
# Point the snapshot server at its own port (in-place edit, snapshot only).
sed -i.bak -E "s/^port = .*/port = $SNAP_PORT/" "$SNAP/nebulondb.cfg" && rm -f "$SNAP/nebulondb.cfg.bak"
grep -q "^port = $SNAP_PORT$" "$SNAP/nebulondb.cfg"

echo "--- starting snapshot server on :$SNAP_PORT ---"
NEBULONDB_HOME="$SNAP" "$PROJECT/.venv/bin/python" "$PROJECT/nebulondb.py" start >/dev/null 2>&1
for i in $(seq 1 30); do
    if curl -s -o /dev/null "http://127.0.0.1:$SNAP_PORT/api/NebulonDB/auth/verify" -u "${NEBULONDB_USERNAME:?set NEBULONDB_USERNAME}:${NEBULONDB_PASSWORD:?set NEBULONDB_PASSWORD}"; then
        break
    fi
    sleep 1
    if [ "$i" = 30 ]; then echo "snapshot server did not come up" >&2; exit 1; fi
done

echo "--- running live suite against snapshot ---"
export NEBULONDB_URL="http://127.0.0.1:$SNAP_PORT/api/NebulonDB"
# Default to the live core suite when the caller passes only flags (e.g. -q).
_paths=()
for _a in "$@"; do case "$_a" in -*) ;; *) _paths+=("$_a");; esac; done
if [ "${#_paths[@]}" -gt 0 ]; then
    "$PROJECT/.venv/bin/python" -m pytest "$@" -p no:cacheprovider
else
    "$PROJECT/.venv/bin/python" -m pytest "$@" unittest/test_auth.py unittest/test_system.py unittest/test_rbac.py unittest/test_corpus.py unittest/test_segment.py -p no:cacheprovider
fi
