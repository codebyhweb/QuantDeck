"""Scope guards: the things Phase 2 promises *not* to contain.

These are structural tests, and they are the only kind that can verify an absence.
A requirement like "no automated order execution exists" cannot be proved by
exercising behaviour - it has to be checked against the source, every time, so that
a future change cannot quietly add it. They are cheap and they fail loudly.

Phase-2 requirements 2, 42 and the definition-of-done items
"No automated order execution exists" and "No AI/ML exists".
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

#: Directories that contain QuantDeck's own source.
SOURCE_DIRS = ("app", "scripts", "tests")
TOP_LEVEL_FILES = ("main.py",)

#: This module necessarily names what it forbids, so it cannot also be scanned
#: for those names. It is the only file excluded.
SELF = Path(__file__).resolve()


def python_sources() -> list[Path]:
    """Every QuantDeck source file, excluding the venv, caches and this guard."""
    paths: list[Path] = []
    for directory in SOURCE_DIRS:
        paths.extend(sorted((PROJECT_ROOT / directory).rglob("*.py")))
    paths.extend(PROJECT_ROOT / name for name in TOP_LEVEL_FILES)
    return [
        path
        for path in paths
        if ".venv" not in path.parts
        and "__pycache__" not in path.parts
        and path.resolve() != SELF
    ]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


#: MetaTrader 5 order-execution entry points. QuantDeck is analysis only.
FORBIDDEN_ORDER_FUNCTIONS = (
    "order_send",
    "order_modify",
    "order_cancel",
    "order_close",
    "position_close",
    "positions_close",
    "position_modify",
    "trade_request",
    "OrderSend",
)

#: Third-party packages that would mean Phase 2 had grown a modelling layer.
FORBIDDEN_ML_PACKAGES = (
    "sklearn",
    "scikit_learn",
    "tensorflow",
    "torch",
    "keras",
    "xgboost",
    "lightgbm",
    "catboost",
    "statsmodels",
    "transformers",
    "openai",
    "anthropic",
    "gensim",
)

#: Web/service frameworks, explicitly excluded by the Phase-2 brief.
FORBIDDEN_WEB_PACKAGES = (
    "fastapi",
    "flask",
    "django",
    "starlette",
    "uvicorn",
    "streamlit",
    "dash",
)

FORBIDDEN_DATABASES = ("psycopg2", "pymongo", "redis", "sqlalchemy", "asyncpg")


class TestNoOrderExecution:
    def test_no_mt5_order_function_is_referenced_anywhere(self) -> None:
        offenders: list[str] = []
        for path in python_sources():
            text = read(path)
            for name in FORBIDDEN_ORDER_FUNCTIONS:
                if name in text:
                    offenders.append(f"{path.relative_to(PROJECT_ROOT)}: {name}")
        assert offenders == [], (
            "QuantDeck must never place, modify or close an order. Found: " + "; ".join(offenders)
        )

    def test_the_guard_would_catch_a_real_offender(self) -> None:
        # A guard that cannot fail is not a guard. This proves the detection works
        # by running the same check over a string that does contain the call.
        sample = "import MetaTrader5 as mt5\nmt5.order_send(request)\n"
        assert any(name in sample for name in FORBIDDEN_ORDER_FUNCTIONS)

    def test_no_order_constants_are_used(self) -> None:
        # ORDER_TYPE_BUY / TRADE_ACTION_DEAL only exist to build execution requests.
        offenders = [
            str(path.relative_to(PROJECT_ROOT))
            for path in python_sources()
            if re.search(r"\b(TRADE_ACTION_DEAL|ORDER_TYPE_BUY|ORDER_TYPE_SELL)\b", read(path))
        ]
        assert offenders == []


class TestNoMachineLearning:
    @pytest.mark.parametrize("package", FORBIDDEN_ML_PACKAGES)
    def test_no_ml_package_is_imported(self, package: str) -> None:
        offenders = [
            str(path.relative_to(PROJECT_ROOT))
            for path in python_sources()
            if re.search(rf"^\s*(import|from)\s+{re.escape(package)}\b", read(path), re.MULTILINE)
        ]
        assert offenders == [], f"{package} would mean Phase 2 had grown an ML layer"

    def test_no_ml_package_is_declared_as_a_dependency(self) -> None:
        declared = read(PROJECT_ROOT / "requirements.txt").lower()
        for package in FORBIDDEN_ML_PACKAGES + FORBIDDEN_WEB_PACKAGES + FORBIDDEN_DATABASES:
            assert package not in declared, f"{package} must not be a dependency"


class TestNoWebSurface:
    @pytest.mark.parametrize("package", FORBIDDEN_WEB_PACKAGES + FORBIDDEN_DATABASES)
    def test_no_web_or_server_dependency_is_imported(self, package: str) -> None:
        offenders = [
            str(path.relative_to(PROJECT_ROOT))
            for path in python_sources()
            if re.search(rf"^\s*(import|from)\s+{re.escape(package)}\b", read(path), re.MULTILINE)
        ]
        assert offenders == []

    def test_the_runtime_dependencies_are_the_expected_set(self) -> None:
        # The brief's technology list: Python, MetaTrader5, SQLite, pandas, numpy,
        # pytest, python-dotenv. A new runtime dependency should be a deliberate
        # decision, not an accident - and notably there is no ML or web package.
        lines = [
            line.strip().lower()
            for line in read(PROJECT_ROOT / "requirements.txt").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        allowed = {"metatrader5", "pandas", "python-dotenv", "numpy", "pytest"}
        names = {re.split(r"[<>=!~\[;]", line)[0].strip() for line in lines}
        assert names <= allowed, f"unexpected dependency: {sorted(names - allowed)}"
        assert {"metatrader5", "pandas", "python-dotenv"} <= names


class TestRandomnessIsAbsent:
    """Determinism: no randomness anywhere in the analysis path."""

    def test_no_random_module_is_used_in_the_engine(self) -> None:
        engine_paths = [
            *(PROJECT_ROOT / "app" / "analysis").rglob("*.py"),
            *(PROJECT_ROOT / "app" / "signals").rglob("*.py"),
            *(PROJECT_ROOT / "app" / "services").rglob("*.py"),
        ]
        offenders = [
            str(path.relative_to(PROJECT_ROOT))
            for path in engine_paths
            if re.search(r"^\s*(import|from)\s+(random|secrets|uuid4)\b", read(path), re.MULTILINE)
        ]
        assert offenders == []

    def test_no_decision_function_reads_a_clock(self) -> None:
        # The rule that actually matters: a decision must depend on the market
        # data, never on when it was computed. Stamping a provenance timestamp is
        # allowed (``build_context`` records ``generated_at``); reading the clock
        # inside an analysis or scoring function is not.
        decision_prefixes = ("analyze_", "score_", "evaluate_", "build_risk")
        offenders: list[str] = []
        for path in [
            *(PROJECT_ROOT / "app" / "analysis").rglob("*.py"),
            *(PROJECT_ROOT / "app" / "signals").rglob("*.py"),
        ]:
            source = read(path)
            tree = ast.parse(source)
            total_lines = source.splitlines()
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                if not node.name.startswith(decision_prefixes):
                    continue
                body = "\n".join(
                    total_lines[node.lineno - 1 : (node.end_lineno or node.lineno)]
                )
                # Ignore the type annotation/signature line itself.
                if "utc_now" in body.split("\n", 1)[-1]:
                    offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{node.name}")
        assert offenders == [], "a decision must not depend on the wall clock"

    def test_the_service_layer_is_where_the_clock_lives(self) -> None:
        # The counterpart: the clock *is* read in the orchestration layer, which is
        # what supplies ``now`` to the pure analysis functions.
        service = read(PROJECT_ROOT / "app" / "services" / "signal_service.py")
        assert "utc_now" in service


class TestCandleDataIsReal:
    def test_the_engine_never_synthesises_candles(self) -> None:
        # No analysis module may construct prices; it only consumes them. The test
        # fixtures legitimately build frames, hence the exclusion by directory.
        offenders: list[str] = []
        for path in [
            *(PROJECT_ROOT / "app" / "analysis").rglob("*.py"),
            *(PROJECT_ROOT / "app" / "signals").rglob("*.py"),
        ]:
            tree = ast.parse(read(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and any(
                    keyword in node.name for keyword in ("synthesise", "synthesize", "fake", "mock_price")
                ):
                    offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{node.name}")
        assert offenders == []
