"""Configuration tests (Phase-1 requirement 26, "Configuration tests")."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Config, parse_symbols, parse_timeframes
from app.errors import ConfigError
from tests.conftest import make_config


# ---------------------------------------------------------------------------
# Valid configuration
# ---------------------------------------------------------------------------
class TestValidConfiguration:
    def test_full_configuration_is_parsed(self, tmp_path: Path) -> None:
        config = make_config(
            tmp_path,
            SYMBOLS="EURUSD, xauusd ,GBPUSD",
            DEFAULT_TIMEFRAME="h1",
            SYNC_TIMEFRAMES="m15,H4",
            HISTORY_DAYS="90",
            MT5_LOGIN="113801072",
            MT5_PASSWORD="secret-value",
            MT5_SERVER="MetaQuotes-Demo",
        )

        assert config.app_name == "QuantDeck"
        assert config.symbols == ("EURUSD", "XAUUSD", "GBPUSD")  # normalised, de-duplicated
        assert config.default_timeframe == "H1"
        assert config.sync_timeframes == ("M15", "H4")
        assert config.history_days == 90
        assert config.has_explicit_login is True
        assert config.database_path == tmp_path / "quantdeck.db"
        assert config.log_path == tmp_path / "quantdeck.log"

    def test_credentials_are_optional(self, tmp_path: Path) -> None:
        config = make_config(tmp_path)
        assert config.mt5_login is None
        assert config.has_explicit_login is False

    def test_defaults_apply_when_only_symbols_are_given(self, tmp_path: Path) -> None:
        config = Config.from_mapping({"SYMBOLS": "EURUSD"}, base_dir=tmp_path)
        assert config.default_timeframe == "M15"
        assert config.sync_timeframes == ("M15",)
        assert config.history_days == 365
        assert config.log_level == "INFO"
        assert config.mt5_timeout_ms == 60_000

    def test_relative_paths_resolve_against_base_dir(self, tmp_path: Path) -> None:
        config = Config.from_mapping(
            {"SYMBOLS": "EURUSD", "DATABASE_PATH": "db/custom.db"},
            base_dir=tmp_path,
        )
        assert config.database_path == tmp_path / "db" / "custom.db"

    def test_sync_timeframes_fall_back_to_default_timeframe(self, tmp_path: Path) -> None:
        config = Config.from_mapping(
            {"SYMBOLS": "EURUSD", "DEFAULT_TIMEFRAME": "H4"}, base_dir=tmp_path
        )
        assert config.sync_timeframes == ("H4",)

    def test_safe_summary_never_exposes_the_password(self, tmp_path: Path) -> None:
        config = make_config(
            tmp_path,
            MT5_LOGIN="113801072",
            MT5_PASSWORD="super-secret-password",
            MT5_SERVER="MetaQuotes-Demo",
        )
        summary = config.safe_summary()
        assert "super-secret-password" not in str(summary)
        assert summary["mt5_password"] == "set"
        assert summary["mt5_login"] == "set"
        # The value itself is still available for log redaction purposes.
        assert config.secrets() == ("super-secret-password",)


# ---------------------------------------------------------------------------
# Missing / malformed configuration
# ---------------------------------------------------------------------------
class TestInvalidConfiguration:
    def test_missing_symbol_list_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError) as excinfo:
            Config.from_mapping({}, base_dir=tmp_path)
        assert "SYMBOLS" in str(excinfo.value)

    def test_empty_symbol_list_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError):
            Config.from_mapping({"SYMBOLS": "   "}, base_dir=tmp_path)

    @pytest.mark.parametrize(
        "raw",
        [
            "EUR USD",  # embedded space
            "EUR;USD",  # wrong separator
            "123USD",  # must start with a letter
            "EUR/USD",  # slash is not a valid broker symbol character
        ],
    )
    def test_malformed_symbol_list_is_rejected(self, raw: str, tmp_path: Path) -> None:
        with pytest.raises(ConfigError) as excinfo:
            Config.from_mapping({"SYMBOLS": raw}, base_dir=tmp_path)
        assert "SYMBOLS" in str(excinfo.value)

    def test_broker_style_symbols_are_accepted(self) -> None:
        assert parse_symbols("EURUSDm, XAUUSD.a, USDJPY_ecn, GOLD#") == (
            "EURUSDM",
            "XAUUSD.A",
            "USDJPY_ECN",
            "GOLD#",
        )

    @pytest.mark.parametrize("raw", ["M7", "15m", "H2", "D5", "hour"])
    def test_invalid_timeframe_is_rejected(self, raw: str, tmp_path: Path) -> None:
        with pytest.raises(ConfigError) as excinfo:
            Config.from_mapping({"SYMBOLS": "EURUSD", "DEFAULT_TIMEFRAME": raw}, base_dir=tmp_path)
        assert "timeframe" in str(excinfo.value).lower()

    def test_invalid_timeframe_in_the_sync_list_is_rejected(self) -> None:
        with pytest.raises(ConfigError):
            parse_timeframes("M15,XX")

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("HISTORY_DAYS", "0"),
            ("HISTORY_DAYS", "-5"),
            ("HISTORY_DAYS", "many"),
            ("MT5_TIMEOUT_MS", "0"),
            ("MT5_MAX_BARS_PER_REQUEST", "-1"),
            ("MT5_LOGIN", "not-a-number"),
        ],
    )
    def test_numeric_settings_are_validated(self, key: str, value: str, tmp_path: Path) -> None:
        with pytest.raises(ConfigError):
            Config.from_mapping({"SYMBOLS": "EURUSD", key: value}, base_dir=tmp_path)

    def test_invalid_log_level_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError) as excinfo:
            Config.from_mapping({"SYMBOLS": "EURUSD", "LOG_LEVEL": "LOUD"}, base_dir=tmp_path)
        assert "LOG_LEVEL" in str(excinfo.value)

    @pytest.mark.parametrize(
        ("values", "missing"),
        [
            ({"MT5_LOGIN": "123"}, "MT5_PASSWORD"),
            ({"MT5_PASSWORD": "pw"}, "MT5_LOGIN"),
            ({"MT5_LOGIN": "123", "MT5_PASSWORD": "pw"}, "MT5_SERVER"),
        ],
    )
    def test_partial_credentials_are_rejected(
        self, values: dict[str, str], missing: str, tmp_path: Path
    ) -> None:
        with pytest.raises(ConfigError) as excinfo:
            Config.from_mapping({"SYMBOLS": "EURUSD", **values}, base_dir=tmp_path)
        assert missing in str(excinfo.value)


# ---------------------------------------------------------------------------
# .env handling
# ---------------------------------------------------------------------------
class TestEnvFile:
    def test_env_file_is_loaded(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "APP_NAME=QuantDeckTest\n"
            "SYMBOLS=EURUSD,XAUUSD\n"
            "DEFAULT_TIMEFRAME=H4\n"
            "HISTORY_DAYS=42\n"
            "MT5_PASSWORD=from-dotenv\n"
            "MT5_LOGIN=555\n"
            "MT5_SERVER=Some-Demo\n",
            encoding="utf-8",
        )
        for key in ("APP_NAME", "SYMBOLS", "DEFAULT_TIMEFRAME", "HISTORY_DAYS"):
            monkeypatch.delenv(key, raising=False)

        config = Config.load(env_file, base_dir=tmp_path)

        assert config.env_file_loaded is True
        assert config.app_name == "QuantDeckTest"
        assert config.symbols == ("EURUSD", "XAUUSD")
        assert config.default_timeframe == "H4"
        assert config.history_days == 42
        assert config.has_explicit_login is True

    def test_missing_env_file_is_not_fatal(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        for key in (
            "APP_NAME",
            "SYMBOLS",
            "DATABASE_PATH",
            "LOG_PATH",
            "DEFAULT_TIMEFRAME",
            "SYNC_TIMEFRAMES",
            "HISTORY_DAYS",
            "LOG_LEVEL",
            "MT5_PATH",
            "MT5_LOGIN",
            "MT5_PASSWORD",
            "MT5_SERVER",
            "MT5_TIMEOUT_MS",
            "MT5_MAX_BARS_PER_REQUEST",
        ):
            monkeypatch.delenv(key, raising=False)

        # No .env at all, but SYMBOLS provided the only way left: the environment.
        monkeypatch.setenv("SYMBOLS", "EURUSD")
        config = Config.load(tmp_path / "does-not-exist.env", base_dir=tmp_path)

        assert config.env_file_loaded is False
        assert config.env_file == tmp_path / "does-not-exist.env"
        assert config.symbols == ("EURUSD",)

    def test_real_environment_variables_win_over_env_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("SYMBOLS=EURUSD\nHISTORY_DAYS=10\n", encoding="utf-8")
        monkeypatch.setenv("SYMBOLS", "GBPUSD")

        config = Config.load(env_file, base_dir=tmp_path)

        assert config.symbols == ("GBPUSD",)
        assert config.history_days == 10
