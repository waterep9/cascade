from __future__ import annotations

import math

import pytest

from cascade.util import (bucket_of, canonical, clamp01, decay, jaccard, ms_to_iso,
                          iso_to_ms, sha256_hex, sigmoid)


def test_canonical_is_key_order_independent():
    assert canonical({"b": 1, "a": [2, 3]}) == canonical({"a": [2, 3], "b": 1})
    assert canonical({"a": 1.0}) == '{"a":1.0}'
    assert canonical({"中文": "值"}) == '{"中文":"值"}'


def test_bucket_is_stable_and_bounded():
    first = bucket_of("salt", "user-42")
    assert first == bucket_of("salt", "user-42")
    assert 0 <= first < 10_000
    assert bucket_of("salt", "user-42", mod=100) == first % 100
    assert len({bucket_of("salt", f"u{i}") for i in range(200)}) > 150


def test_bucket_salt_changes_assignment():
    same = sum(1 for i in range(200) if bucket_of("a", f"u{i}") == bucket_of("b", f"u{i}"))
    assert same < 20


def test_decay_halves_after_half_life():
    assert decay(0, 1000) == 1.0
    assert decay(1000, 1000) == pytest.approx(0.5)
    assert decay(2000, 1000) == pytest.approx(0.25)
    assert decay(500, 0) == 0.0


def test_sigmoid_and_clamp():
    assert sigmoid(0) == pytest.approx(0.5)
    assert sigmoid(100) == pytest.approx(1.0)
    assert sigmoid(-100) < 1e-10
    assert clamp01(-3) == 0.0 and clamp01(3) == 1.0
    assert math.isclose(clamp01(0.42), 0.42)


def test_jaccard():
    assert jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
    assert jaccard([], ["b"]) == 0.0
    assert jaccard(["a"], ["a"]) == 1.0


def test_ms_iso_roundtrip():
    moment = 1_800_000_000_000
    assert iso_to_ms(ms_to_iso(moment)) == moment
    assert ms_to_iso(0) == ""


def test_sha256_hex_matches_known_value():
    assert sha256_hex("abc").startswith("ba7816bf8f01cfea414140de5dae2223")
