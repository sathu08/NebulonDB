"""
RBAC regression tests for F-01, F-02, F-03 (P1-6).

Live API only (server must be running). Run with:
    NEBULONDB_USERNAME=<admin> NEBULONDB_PASSWORD=<pw> \
        .venv/bin/python -m pytest unittest/test_rbac.py -v

Covers what test_auth.py / test_system.py missed:
  F-01  PUT /dashboard/config requires authentication (401) and SYSTEM role (403).
  F-02  /auth/register is admin-only (403) and refuses system/super_user roles (403).
  F-03  /auth/delete_user is admin-only (403), blocks self-delete (403) and
        equal/higher-rank deletes (403).
"""

import uuid

import pytest
import requests

from conftest import BASE_URL, TIMEOUT, require_auth

pytestmark = [pytest.mark.live]


@pytest.fixture(scope="module")
def client():
    s = requests.Session()
    s.headers.update({"Content-Type": "application/json"})
    return s


def _auth():
    return require_auth()


def _unique(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _register(client, auth, username, password, role):
    return client.post(
        f"{BASE_URL}/auth/register", auth=auth, timeout=TIMEOUT,
        json={"username": username, "password": password, "user_role": role},
    )


def _delete(client, auth, username):
    return client.post(
        f"{BASE_URL}/auth/delete_user", auth=auth, timeout=TIMEOUT,
        json={"username": username},
    )


# --- F-01: config PUT auth -----------------------------------------------

def test_config_put_requires_auth(client):
    r = client.put(
        f"{BASE_URL}/dashboard/config", timeout=TIMEOUT,
        json={"config": {"rank": {"RANK_TOPK": 20}}},
    )
    assert r.status_code == 401


def test_config_put_forbids_non_system(client):
    # Live admin is super_user; PUT requires SYSTEM, so this must be 403.
    r = client.put(
        f"{BASE_URL}/dashboard/config", auth=_auth(), timeout=TIMEOUT,
        json={"config": {"rank": {"RANK_TOPK": 20}}},
    )
    assert r.status_code == 403


# --- F-02: registration is admin-only --------------------------------------

def test_register_requires_auth(client):
    r = client.post(
        f"{BASE_URL}/auth/register", timeout=TIMEOUT,
        json={"username": _unique("nouser"), "password": "some-pass-123", "user_role": "user"},
    )
    assert r.status_code == 401


def test_register_requires_admin(client):
    admin_auth = _auth()
    uname, pwd = _unique("tmpuser"), "tmp-pass-123"
    try:
        assert _register(client, admin_auth, uname, pwd, "user").status_code == 201
        r = _register(client, (uname, pwd), _unique("victim"), "victim-pass-123", "user")
        assert r.status_code == 403
    finally:
        _delete(client, admin_auth, uname)


def test_register_forbidden_roles(client):
    admin_auth = _auth()
    for role in ("system", "super_user"):
        r = _register(client, admin_auth, _unique("badrole"), "bad-pass-123", role)
        assert r.status_code == 403, role


def test_register_equal_rank_blocked_and_admin_allowed(client):
    admin_auth = _auth()
    a1, a2 = _unique("adm1"), _unique("adm2")
    try:
        assert _register(client, admin_auth, a1, "adm1-pass-123", "admin_user").status_code == 201
        # admin_user (level 2) creating another admin_user (level 2): equal rank -> 403.
        r = _register(client, (a1, "adm1-pass-123"), a2, "adm2-pass-123", "admin_user")
        assert r.status_code == 403
        # super_user (level 3) creating admin_user (level 2): outranks -> 201.
        assert _register(client, admin_auth, a2, "adm2-pass-123", "admin_user").status_code == 201
    finally:
        _delete(client, admin_auth, a1)
        _delete(client, admin_auth, a2)


# --- F-03: deletion is admin-only ------------------------------------------

def test_delete_requires_auth(client):
    r = client.post(
        f"{BASE_URL}/auth/delete_user", timeout=TIMEOUT,
        json={"username": "nobody"},
    )
    assert r.status_code == 401


def test_delete_requires_admin(client):
    admin_auth = _auth()
    uname, victim = _unique("tmpuser"), _unique("victim")
    try:
        assert _register(client, admin_auth, uname, "tmp-pass-123", "user").status_code == 201
        assert _register(client, admin_auth, victim, "victim-pass-123", "user").status_code == 201
        r = _delete(client, (uname, "tmp-pass-123"), victim)
        assert r.status_code == 403
    finally:
        _delete(client, admin_auth, uname)
        _delete(client, admin_auth, victim)


def test_delete_self_blocked(client):
    admin_auth = _auth()
    r = _delete(client, admin_auth, admin_auth[0])
    assert r.status_code == 403


def test_delete_equal_rank_blocked(client):
    admin_auth = _auth()
    a1, a2 = _unique("adm1"), _unique("adm2")
    try:
        assert _register(client, admin_auth, a1, "adm1-pass-123", "admin_user").status_code == 201
        assert _register(client, admin_auth, a2, "adm2-pass-123", "admin_user").status_code == 201
        r = _delete(client, (a1, "adm1-pass-123"), a2)
        assert r.status_code == 403
    finally:
        _delete(client, admin_auth, a1)
        _delete(client, admin_auth, a2)
