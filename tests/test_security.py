from __future__ import annotations

import pytest

from cascade.db import Database
from cascade.errors import Forbidden, TooManyRequests, Unauthorized
from cascade.security import (ALL_SCOPES, AuditLog, Principal, RateLimiter, TokenBucket,
                              authenticate, issue_key, limiter_for, require, revoke_key)


def test_write_and_read(tmp_path):
    db = Database(tmp_path / "x.db")
    with db.write() as conn:
        conn.execute("INSERT INTO users(id, segment, created_at) VALUES ('u1','organic',1)")
    row = db.query_one("SELECT * FROM users WHERE id='u1'")
    assert row["segment"] == "organic"


def test_write_rolls_back_on_error(tmp_path):
    db = Database(tmp_path / "x.db")
    with pytest.raises(RuntimeError):
        with db.write() as conn:
            conn.execute("INSERT INTO users(id, segment, created_at) VALUES ('u1','organic',1)")
            raise RuntimeError("boom")
    assert db.query_one("SELECT * FROM users WHERE id='u1'") is None


def test_issue_and_authenticate(services):
    key = issue_key(services.db, "svc", ["recommend:read"])
    principal = authenticate(services.db, key["token"])
    assert principal.key_id == key["key_id"]
    assert principal.scopes == frozenset({"recommend:read"})


def test_token_never_stored_in_plaintext(services):
    key = issue_key(services.db, "svc", ["recommend:read"])
    row = services.db.query_one("SELECT digest FROM api_keys WHERE key_id=?", (key["key_id"],))
    assert key["token"].split(".", 1)[1] not in row["digest"]
    assert len(row["digest"]) == 64


@pytest.mark.parametrize("token", [None, "", "bad-token", "ck_nodot"])
def test_authenticate_rejects_malformed(services, token):
    with pytest.raises(Unauthorized):
        authenticate(services.db, token)


def test_authenticate_rejects_wrong_secret(services):
    key = issue_key(services.db, "svc", ["recommend:read"])
    key_id = key["key_id"]
    with pytest.raises(Unauthorized):
        authenticate(services.db, f"ck_{key_id}.deadbeef")


def test_authenticate_rejects_revoked(services):
    key = issue_key(services.db, "svc", ["recommend:read"])
    assert revoke_key(services.db, key["key_id"]) is True
    with pytest.raises(Unauthorized):
        authenticate(services.db, key["token"])
    assert revoke_key(services.db, key["key_id"]) is False


def test_issue_key_rejects_unknown_scope(services):
    with pytest.raises(Forbidden):
        issue_key(services.db, "svc", ["root:everything"])


def test_require_uses_or_semantics():
    principal = Principal(key_id="k1", name="t", scopes=frozenset({"catalog:read"}))
    require(principal, "recommend:read", "catalog:read")  # 命中其一即通过
    with pytest.raises(Forbidden):
        require(principal, "recommend:read")


def test_limiter_for_prefers_write_bucket_for_pure_writers():
    assert limiter_for({"feedback:write"}, settings=None) == "write"
    assert limiter_for({"recommend:read"}, settings=None) == "read"
    assert limiter_for({"recommend:read", "feedback:write"}, settings=None) == "read"


def test_token_bucket_exhausts_and_refills():
    bucket = TokenBucket(capacity=2, rate=1.0)
    assert bucket.take(1, now=100.0)[0] is True
    assert bucket.take(1, now=100.0)[0] is True
    ok, retry_after = bucket.take(1, now=100.0)
    assert ok is False and retry_after == pytest.approx(1.0)
    assert bucket.take(1, now=101.5)[0] is True


def test_rate_limiter_raises_429():
    limiter = RateLimiter(read_rps=0.001, read_burst=1, write_rps=0.001, write_burst=1)
    limiter.take("read", "k1")
    with pytest.raises(TooManyRequests):
        limiter.take("read", "k1")
    limiter.take("write", "k1")  # 读桶耗尽不影响写桶


def test_audit_chain_appends_and_verifies(services):
    audit = AuditLog(services.db)
    with services.db.write() as conn:
        audit.append(conn, "k1", "test.a", "t1", {"n": 1})
        audit.append(conn, "k1", "test.b", "t2", {"n": 2})
    result = audit.verify()
    assert result["ok"] is True
    assert result["checked"] == 2


def test_audit_chain_detects_tampering(services):
    audit = AuditLog(services.db)
    with services.db.write() as conn:
        audit.append(conn, "k1", "test.a", "t1", {"n": 1})
        audit.append(conn, "k1", "test.b", "t2", {"n": 2})
    with services.db.write() as conn:
        conn.execute("UPDATE audit_log SET detail='{\"n\":99}' WHERE seq=1")
    result = audit.verify()
    assert result["ok"] is False
    assert result["reason"] == "hash_mismatch"
    assert result["broken_at"] == 1


def test_audit_verify_detects_prev_hash_break(services):
    audit = AuditLog(services.db)
    with services.db.write() as conn:
        audit.append(conn, "k1", "a", "t1", {})
        audit.append(conn, "k1", "b", "t2", {})
    with services.db.write() as conn:
        conn.execute("UPDATE audit_log SET prev_hash='deadbeef' WHERE seq=2")
    assert audit.verify()["ok"] is False


def test_audit_genesis_chain_valid(services):
    assert AuditLog(services.db).verify()["ok"] is True


def test_all_scopes_are_documented():
    from cascade.security import SCOPE_DESCRIPTIONS

    assert set(ALL_SCOPES) == set(SCOPE_DESCRIPTIONS)
