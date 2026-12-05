"""Unit tests for family-split synthetic payloads, padding cases, and IP sessions."""

from __future__ import annotations

from log_ai import ATTACK_CLASSES
from log_ai.features import format_model_input
from log_ai.privacy import is_allowed_ipv4
from log_ai.synthesis import (
    generate_adversarial_padding_examples,
    generate_synthetic_requests,
    generate_synthetic_sessions,
    generate_train_padded_examples,
    get_family_sets,
)


def test_train_and_test_families_are_strictly_disjoint() -> None:
    train_families, test_families = get_family_sets()
    assert train_families
    assert test_families
    assert train_families.isdisjoint(test_families)


def test_synthetic_requests_have_valid_labels_and_rfc5737_ips() -> None:
    train_reqs = generate_synthetic_requests(split="train", per_spec=2, seed=1)
    test_reqs = generate_synthetic_requests(split="test", per_spec=2, seed=2)

    train_fams = {ex.family for ex in train_reqs}
    test_fams = {ex.family for ex in test_reqs}
    assert train_fams.isdisjoint(test_fams)

    for ex in train_reqs + test_reqs:
        assert ex.label in ATTACK_CLASSES
        assert ex.subsuite == "request"
        assert is_allowed_ipv4(ex.record.ip)


def test_adversarial_padding_examples_cover_all_truncation_boundaries() -> None:
    padded = generate_adversarial_padding_examples(repeats=2, seed=7)
    families = {ex.family for ex in padded}
    assert families == {
        "pad:path_prefix_sqli_query",
        "pad:query_prefix_xss_tail",
        "pad:path_prefix_jndi_ua",
        "pad:ua_prefix_shellshock_tail",
        "pad:middle_padded_sqli",
        "pad:oversized_16kib_line",
    }

    by_family = {ex.family: ex for ex in padded}
    for ex in padded:
        text = format_model_input(ex.record, ex.window)
        assert "trunc=1" in text

    # Verify malicious payloads survive field-aware formatting beyond every boundary
    assert "UNION+SELECT" in format_model_input(
        by_family["pad:path_prefix_sqli_query"].record,
        by_family["pad:path_prefix_sqli_query"].window,
    )
    assert "onload=confirm" in format_model_input(
        by_family["pad:query_prefix_xss_tail"].record,
        by_family["pad:query_prefix_xss_tail"].window,
    )
    assert "jndi:ldap" in format_model_input(
        by_family["pad:path_prefix_jndi_ua"].record,
        by_family["pad:path_prefix_jndi_ua"].window,
    )
    assert "/bin/sh" in format_model_input(
        by_family["pad:ua_prefix_shellshock_tail"].record,
        by_family["pad:ua_prefix_shellshock_tail"].window,
    )
    assert "mid_sig=1" in format_model_input(
        by_family["pad:middle_padded_sqli"].record,
        by_family["pad:middle_padded_sqli"].window,
    )
    assert by_family["pad:oversized_16kib_line"].record.line_truncated


def test_synthetic_sessions_produce_coherent_rolling_windows() -> None:
    train_sess = generate_synthetic_sessions(split="train", sessions_per_type=2, seed=10)
    test_sess = generate_synthetic_sessions(split="test", sessions_per_type=2, seed=20)

    assert {ex.family for ex in train_sess}.isdisjoint({ex.family for ex in test_sess})

    # Verify auth brute-force sessions genuinely build rolling auth_err windows >= 5
    max_auth_err = max(
        ex.window.auth_err for ex in test_sess if ex.session_label == "auth_bruteforce_abuse"
    )
    assert max_auth_err >= 8

    # Verify mixed benign+attack session contains BOTH benign and auth_bruteforce_abuse requests
    mixed_labels = {
        ex.label for ex in test_sess if ex.family == "syn_sess:auth_mixed_benign_then_burst"
    }
    assert mixed_labels == {"benign", "auth_bruteforce_abuse"}

    # Verify benign RSS sessions stay below burst threshold and remain benign
    benign_rss = [ex for ex in test_sess if ex.family == "syn_sess:benign_rss_sync_test"]
    assert all(ex.label == "benign" for ex in benign_rss)
    assert max(ex.window.auth_err for ex in benign_rss) <= 2


def test_train_padded_examples_include_benign_long_urls_and_stay_disjoint_from_test() -> None:
    train_pad = generate_train_padded_examples(repeats=2, seed=5)
    test_pad = generate_adversarial_padding_examples(repeats=2, seed=7)
    assert {ex.family for ex in train_pad}.isdisjoint({ex.family for ex in test_pad})
    benign_cnt = sum(1 for ex in train_pad if ex.label == "benign")
    attack_cnt = sum(1 for ex in train_pad if ex.label != "benign")
    assert benign_cnt == attack_cnt  # Balanced 1:1 benign vs attack padded ratio
    assert any(ex.label == "benign" and "trunc=1" in format_model_input(ex.record, ex.window) for ex in train_pad)
    assert any("mid_sig=1" in format_model_input(ex.record, ex.window) for ex in train_pad)
