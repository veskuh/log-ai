"""Validation tests for anonymized Phase 4 deployment templates."""

from __future__ import annotations

from pathlib import Path

import yaml

from log_ai.config import load_app_config

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPLOY_DIR = REPO_ROOT / "deploy"


def test_all_deploy_yaml_files_parse_cleanly() -> None:
    yaml_files = sorted(list(DEPLOY_DIR.rglob("*.yaml")) + list(DEPLOY_DIR.rglob("*.yml")))
    assert len(yaml_files) >= 5
    for path in yaml_files:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert parsed is not None, f"Empty YAML template: {path}"


def test_config_example_defaults_to_release_gate_tfidf_with_onnx_wired() -> None:
    cfg = load_app_config(DEPLOY_DIR / "config.example.yaml")
    assert cfg.model.backend == "tfidf"
    assert cfg.model.baseline_path.name == "baseline.joblib"
    assert cfg.model.bundle_dir.name == "current"


def test_hermes_skill_enforces_trust_boundary() -> None:
    skill_md = (DEPLOY_DIR / "hermes-skill" / "SKILL.md").read_text(encoding="utf-8")
    assert "disable_web_page_preview" in skill_md
    assert "verbatim" in skill_md.lower()
    assert "untrusted" in skill_md.lower()
