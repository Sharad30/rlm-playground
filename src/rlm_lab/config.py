"""Central configuration for rlm-lab.

Every tunable lives here so that models, budgets, truncation, and paths are
changed in exactly one place (a requirement from the project brief). Phase 2/3
model roles (vision/caption) are declared now, unused in Phase 1, so the config
shape does not change when those land — mirroring sanjaya's per-role model specs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

# Repo root = two levels up from this file (src/rlm_lab/config.py -> repo root).
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelConfig:
    """Per-role model IDs. Phase 1 uses root + sub; the rest are Phase 2/3 stubs.

    Sharad's confirmed defaults: root=sonnet-4-6, sub=haiku-4-5. Do not "upgrade"
    these to opus without an explicit request.
    """

    root: str = "claude-sonnet-4-6"
    sub: str = "claude-haiku-4-5-20251001"
    judge: str = "claude-sonnet-4-6"  # LLM-as-judge in eval/ (also metered)
    vision: str | None = None  # Phase 2 (VLM) — unused in Phase 1
    caption: str | None = None  # Phase 3 (frame captioning) — unused in Phase 1


@dataclass(frozen=True)
class BudgetConfig:
    """Hard per-query caps. On breach the loop stops gracefully and returns a
    best-effort answer with ``budget_exceeded=True`` and a termination reason.
    A query must never run away silently.
    """

    max_iterations: int = 15
    max_sub_calls: int = 30
    max_cost_usd: float = 0.50
    max_total_tokens: int | None = None  # None = no token cap


# Curated allowlist of "safe" stdlib modules the sandbox permits importing.
# This is a guardrail (like rlm-minimal / rlm-official restrict builtins), NOT a
# security boundary — do not run untrusted adversarial code in it. Anything not
# listed (os, sys, subprocess, socket, shutil, pathlib, importlib, ctypes, ...)
# is blocked at import time.
DEFAULT_ALLOWED_MODULES: tuple[str, ...] = (
    "re", "json", "math", "cmath", "statistics", "collections", "itertools",
    "functools", "operator", "string", "textwrap", "heapq", "bisect", "random",
    "datetime", "decimal", "fractions", "unicodedata", "difflib", "hashlib",
    "base64", "typing", "dataclasses", "enum", "copy", "numbers", "array", "pprint",
)


@dataclass(frozen=True)
class SandboxConfig:
    """Settings for the subprocess REPL sandbox (Milestone 2)."""

    cell_timeout_s: float = 30.0  # hard per-cell wall-clock cap (SIGALRM)
    allowed_modules: tuple[str, ...] = DEFAULT_ALLOWED_MODULES
    context_var: str = "ctx"  # REPL name the full input is bound to
    startup_timeout_s: float = 15.0  # max time to wait for the worker to boot


@dataclass(frozen=True)
class TruncationConfig:
    """How REPL stdout is truncated before it re-enters the root's history."""

    # Default 2000 chars with a `[truncated, total X chars]` marker (project spec).
    max_stdout_chars: int = 2000
    marker: str = "[truncated, total {total} chars]"


@dataclass(frozen=True)
class Config:
    """Top-level config object threaded through the whole system."""

    models: ModelConfig = field(default_factory=ModelConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    truncation: TruncationConfig = field(default_factory=TruncationConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)

    # Filesystem
    runs_dir: Path = REPO_ROOT / "runs"
    pricing_path: Path = REPO_ROOT / "pricing.toml"

    # Sub-LM recursion depth. Phase 1 = 1 (sub-LM is a single completion). The
    # injected llm_query is depth-parameterized so depth>1 needs no loop change.
    max_depth: int = 1

    # Anthropic request defaults
    max_tokens: int = 8192
    enable_prompt_caching: bool = True

    # Vanilla baseline: max document characters to stuff into a single call before
    # flagging truncation. ~700k chars ≈ 175k tokens — comfortably inside a 1M
    # window while keeping a single stuffed call from being absurdly expensive.
    # A document larger than this is truncated and the baseline is flagged lossy.
    vanilla_max_chars: int = 700_000

    def with_overrides(self, **kwargs: object) -> Config:
        """Return a copy with top-level fields replaced (config is frozen)."""
        return replace(self, **kwargs)


def load_config() -> Config:
    """Build the default Config, applying a few env-var overrides.

    Reads `.env` if python-dotenv is available so `ANTHROPIC_API_KEY` and any
    RLM_* overrides are picked up. The API key itself is never stored in Config
    (the SDK reads it straight from the environment) so it can't be logged.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env")
    except ImportError:  # dotenv is a hard dep, but don't crash if it's missing
        pass

    models = ModelConfig(
        root=os.environ.get("RLM_ROOT_MODEL", ModelConfig.root),
        sub=os.environ.get("RLM_SUB_MODEL", ModelConfig.sub),
    )
    return Config(models=models)
