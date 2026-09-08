"""Tests for config defaults and env overrides."""

from __future__ import annotations

from rlm_lab.config import Config, ModelConfig, load_config


def test_defaults_match_project_spec():
    cfg = Config()
    assert cfg.models.root == "claude-sonnet-4-6"
    assert cfg.models.sub == "claude-haiku-4-5-20251001"
    assert cfg.budget.max_iterations == 15
    assert cfg.budget.max_sub_calls == 30
    assert cfg.budget.max_cost_usd == 0.50
    assert cfg.truncation.max_stdout_chars == 2000
    assert cfg.max_depth == 1


def test_phase23_model_roles_present_but_unused():
    m = ModelConfig()
    assert m.vision is None
    assert m.caption is None


def test_env_override_root_model(monkeypatch):
    monkeypatch.setenv("RLM_ROOT_MODEL", "claude-opus-4-8")
    cfg = load_config()
    assert cfg.models.root == "claude-opus-4-8"
    # sub falls back to default when its env var is unset
    assert cfg.models.sub == "claude-haiku-4-5-20251001"


def test_with_overrides_returns_copy():
    cfg = Config()
    cfg2 = cfg.with_overrides(max_tokens=99)
    assert cfg2.max_tokens == 99
    assert cfg.max_tokens != 99  # original untouched
