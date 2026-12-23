"""Daily all-factor training, zero costs and source-lineage checks."""

from __future__ import annotations

import importlib
import json
import tomllib
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import cosmosalpha.modeling.lightgbm as modeling
from cosmosalpha.core import CoreValidationError, stable_sha256, to_json, to_json_value
from cosmosalpha.data import FixedSampleMarketDataProvider, MarketDataRequest
from cosmosalpha.data.qlib_mask import write_qlib_field
from cosmosalpha.evaluation import forward_session_returns
from cosmosalpha.modeling import (
    LIGHTGBM_MONTHLY_CONFIG_SCHEMA_VERSION,
    DateSegmentConfig,
    FactorExclusion,
    FactorSelectionResult,
    LightGBMIntegrationConfig,
    LightGBMPreflightReport,
    ModelFactorInput,
    ModelRuntimeVersions,
    PortfolioMetrics,
    SignalMetrics,
    load_lightgbm_integration_config,
    load_lightgbm_integration_config_values,
    load_lightgbm_monthly_integration_config_values,
    select_factors_greedily,
    select_month_end_rows,
)
from cosmosalpha.storage import LocalArtifactRepository, LocalExperimentRepository
from tests.fixtures import candidate, model_config, write_factor_source


def select_all(
    features: dict[str, np.ndarray],
    *,
    candidates: tuple[ModelFactorInput, ...] | None = None,
    returns: np.ndarray | None = None,
    pre_exclusions: tuple[FactorExclusion, ...] = (),
) -> FactorSelectionResult:
    """Use strict IC coverage settings that must not screen unfiltered features."""
    return select_factors_greedily(
        (
            tuple(candidate(name) for name in features)
            if candidates is None
            else candidates
        ),
        features,
        np.full(8, np.nan) if returns is None else returns,
        datetimes=("2020-01-02",) * 4 + ("2022-01-03",) * 4,
        eligible=np.ones(8, dtype=bool),
        train_segment=DateSegmentConfig("2020-01-02", "2020-01-02"),
        enabled=False,
        threshold=0.8,
        min_cross_section_samples=100,
        min_daily_effective_stock_ratio=1.0,
        min_effective_date_ratio=1.0,
        pre_exclusions=pre_exclusions,
    )


def test_daily_example_and_omitted_cost_defaults_are_zero() -> None:
    config = load_lightgbm_integration_config(
        "configs/lightgbm_integration.example.toml"
    )
    values = to_json_value(config)
    assert isinstance(values, dict)
    values.pop("backtest")
    values.pop("correlation_filter")
    values.pop("label")
    values.pop("factor_source")
    values["factor_source"] = {"storage_root": "runs", "run_id": "source"}
    defaults = load_lightgbm_integration_config_values(values)
    for checked in (config, defaults):
        assert checked.factor_source.include_rejected_factors
        assert not checked.correlation_filter.enabled
        assert checked.label.horizon_days == 1
        assert checked.label.return_definition == "open_t2_over_open_t1"
        assert checked.label.normalization == "qlib_cs_rank_norm_v1"
        assert checked.feature_preprocessing.neutralization_enabled
        assert checked.feature_preprocessing.protocol == "model_feature_neutralized_v1"
        assert checked.feature_preprocessing.industry_field == "industry_id"
        assert checked.feature_preprocessing.continuous_exposures == (
            "log_mkt_cap",
            "ret20",
            "turn20",
            "vol20",
        )
        assert checked.model.num_threads == 4
        assert checked.parallel.factor_workers == 1
        assert checked.parallel.native_threads == 1
        assert (
            checked.backtest.open_cost,
            checked.backtest.close_cost,
            checked.backtest.min_cost,
            checked.backtest.impact_cost,
        ) == (0, 0, 0, 0)
        assert (checked.backtest.topk, checked.backtest.n_drop) == (50, 5)
        assert checked.backtest.return_mode == "absolute"
        assert checked.backtest.benchmark == ""
        assert checked.backtest.method_sell == "bottom"
        assert checked.backtest.method_buy == "top"
        assert checked.backtest.deal_price == "open"


@pytest.mark.parametrize("override", [None, True], ids=["default", "explicit"])
def test_daily_and_monthly_backtest_direction_setting(override: bool | None) -> None:
    with Path("configs/lightgbm_integration.example.toml").open("rb") as config_file:
        values = tomllib.load(config_file)
    backtest = values["backtest"]
    assert backtest.pop("forbid_all_trade_at_limit") is False
    if override is not None:
        backtest["forbid_all_trade_at_limit"] = override

    daily = load_lightgbm_integration_config_values(values)
    values["schema_version"] = LIGHTGBM_MONTHLY_CONFIG_SCHEMA_VERSION
    monthly = load_lightgbm_monthly_integration_config_values(values)
    for config in (daily, monthly):
        assert config.backtest.forbid_all_trade_at_limit is bool(override)
        assert not config.backtest.only_tradable


def test_model_uses_in_window_labels_and_retains_final_validation_signal(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qlib")
    dates = (
        "2020-01-06",
        "2020-01-07",
        "2020-01-08",
        "2020-01-09",
        "2020-01-10",
        "2020-01-13",
        "2020-01-14",
        "2020-01-15",
        "2020-01-16",
    )
    config = model_config(tmp_path)
    segments = replace(
        config.segments,
        train=DateSegmentConfig(dates[0], dates[2]),
        valid=DateSegmentConfig(dates[3], dates[5]),
        test=DateSegmentConfig(dates[6], dates[8]),
    )
    config = replace(
        config,
        segments=segments,
        data=replace(config.data, start_date=dates[0], end_date=dates[-1]),
    )
    returns = modeling._limit_labels_to_segments(
        np.full(len(dates), 0.05), dates, segments, exit_offset=2
    )
    np.testing.assert_allclose(returns, [0.05, np.nan, np.nan] * 3)
    dataset, _ = modeling._build_qlib_dataset(
        config,
        ("factor",),
        {"factor": np.arange(len(dates), dtype=float)},
        returns,
        dates,
        ("sh600000",) * len(dates),
    )
    assert len(dataset.prepare("train", data_key="learn")) == 1
    assert len(dataset.prepare("valid", data_key="learn")) == 1
    assert dataset.prepare("valid", data_key="infer").index[-1][0].isoformat()[:10] == (
        dates[5]
    )


@pytest.mark.parametrize(("price_field", "entry_offset"), (("open", 1), ("close", 0)))
def test_month_end_labels_follow_configured_price_session(
    price_field: str, entry_offset: int
) -> None:
    values = to_json_value(
        load_lightgbm_integration_config("configs/lightgbm_integration.example.toml")
    )
    assert isinstance(values, dict)
    values["schema_version"] = LIGHTGBM_MONTHLY_CONFIG_SCHEMA_VERSION
    values.pop("label")
    if price_field == "close":
        values["label"] = {"return_definition": "close_t20_over_close_t"}
    config = load_lightgbm_monthly_integration_config_values(values)
    assert config.label.price_field == price_field

    calendar = np.arange("2020-01-31", "2020-03-03", dtype="datetime64[D]")
    dates = tuple(np.datetime_as_string(calendar[np.is_busday(calendar)]))
    exit_offset = 20 + entry_offset
    assert select_month_end_rows(
        dates,
        start_date=dates[0],
        end_date=dates[exit_offset - 1],
        horizon=20,
        entry_offset=entry_offset,
    ) == ((), ())
    rows, sampled_dates = select_month_end_rows(
        dates,
        start_date=dates[0],
        end_date=dates[exit_offset],
        horizon=20,
        entry_offset=entry_offset,
    )
    assert (rows, sampled_dates) == ((0,), ("2020-01-31",))
    prices = np.arange(100, 100 + len(dates), dtype=float)
    returns = forward_session_returns(
        prices,
        datetimes=np.asarray(dates),
        instruments=np.repeat("sh600000", len(dates)),
        holding_period=20,
        price_field=price_field,
    )
    assert returns[rows[0]] == pytest.approx(
        prices[exit_offset] / prices[entry_offset] - 1.0
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_neutralization_switch_resolves_protocol_and_rejects_conflicts(
    enabled: bool,
) -> None:
    with Path("configs/lightgbm_integration.example.toml").open("rb") as config_file:
        values = tomllib.load(config_file)
    preprocessing = values["feature_preprocessing"]
    preprocessing["neutralization_enabled"] = enabled
    expected = (
        "model_feature_neutralized_v1" if enabled else "model_feature_mad_zscore_v1"
    )
    resolved = load_lightgbm_integration_config_values(values)
    assert resolved.feature_preprocessing.protocol == expected
    assert resolved.feature_preprocessing.neutralization_enabled is enabled
    preprocessing["protocol"] = (
        "model_feature_mad_zscore_v1" if enabled else "model_feature_neutralized_v1"
    )
    with pytest.raises(CoreValidationError, match="must agree"):
        load_lightgbm_integration_config_values(values)


def test_unfiltered_features_ignore_rank_ic_correlations_and_status() -> None:
    values = np.arange(8, dtype=float)
    features = {
        "positive": values,
        "negative": -values,
        "duplicate": values.copy(),
        "constant": np.ones(8),
        "sparse": np.array([1, np.nan, np.nan, np.nan] * 2),
    }
    first_candidates = tuple(candidate(name, "accepted") for name in features)
    second_candidates = tuple(candidate(name, "rejected") for name in features)
    first = select_all(features, candidates=first_candidates)
    second = select_all(features, candidates=second_candidates, returns=-values)
    assert (
        first.selected_factor_ids
        == second.selected_factor_ids
        == tuple(sorted(features))
    )
    assert all(
        d.rank_ic_mean is None and d.blocker_factor_id is None for d in first.decisions
    )
    assert first.included_statuses == ("accepted", "rejected")
    assert first.schema_version == "lightgbm-factor-selection/1.1"
    assert '"rank_ic_mean":null' in modeling.to_json(first)


def test_only_training_feature_availability_controls_admission() -> None:
    features = {"a": np.arange(8, dtype=float)}
    first = select_all(features, returns=np.arange(8, dtype=float))
    changed_labels = np.array([0, 1, 2, 3, 1e9, -1e9, np.nan, 0], dtype=float)
    second = select_all(features, returns=changed_labels)
    assert first == second
    future_missing = {"a": np.array([0, 1, 2, 3, np.nan, np.nan, np.nan, np.nan])}
    assert select_all(future_missing).selected_factor_ids == ("a",)


def test_missing_failed_and_training_empty_features_are_audited() -> None:
    candidates = tuple(
        candidate(name) for name in ("good", "missing", "error", "future")
    )
    features = {
        "good": np.arange(8, dtype=float),
        "future": np.array([np.nan] * 4 + [1.0] * 4),
    }
    failure = FactorExclusion(
        "error",
        "rejected",
        "feature_calculation",
        "CALCULATION_FAILED",
        "fixed failure",
    )
    result = select_all(features, candidates=candidates, pre_exclusions=(failure,))
    assert result.selected_factor_ids == ("good",)
    reasons = {item.factor_id: item.error_code for item in result.excluded_factors}
    assert reasons == {
        "error": "CALCULATION_FAILED",
        "missing": "FEATURE_NOT_AVAILABLE",
        "future": "NO_FINITE_TRAINING_FEATURE_VALUES",
    }
    with pytest.raises(
        modeling.LightGBMIntegrationError, match="EMPTY_AFTER_EXCLUSIONS"
    ):
        select_all({"empty": np.full(8, np.nan)})
    with pytest.raises(modeling.LightGBMIntegrationError, match="UNIQUE_CANDIDATES"):
        select_all({})
    with pytest.raises(modeling.LightGBMIntegrationError, match="INDEX_MISMATCH"):
        select_all({"bad": np.ones(3)})


def test_optional_correlation_filter_still_works() -> None:
    values = np.array([1, 2, 3, 4] * 2, dtype=float)
    result = select_factors_greedily(
        (candidate("a"), candidate("b")),
        {"a": values, "b": -values},
        values,
        datetimes=("2020-01-02",) * 4 + ("2020-01-03",) * 4,
        eligible=np.ones(8, dtype=bool),
        train_segment=DateSegmentConfig("2020-01-02", "2020-01-03"),
        enabled=True,
        threshold=0.8,
        min_cross_section_samples=4,
        min_daily_effective_stock_ratio=1.0,
        min_effective_date_ratio=1.0,
    )
    assert len(result.selected_factor_ids) == 1
    assert sum(not item.selected for item in result.decisions) == 1


def test_legacy_graph_source_snapshot_remains_readable(tmp_path: Path) -> None:
    write_factor_source(tmp_path)
    (snapshot_path,) = (tmp_path / "source/objects/config_snapshot").glob("*.json")
    snapshot = json.loads(snapshot_path.read_bytes())
    snapshot["config"].pop("mcts")
    snapshot["config"]["schema_version"] = "experiment-config/1.5"
    snapshot["config"]["returns"].update(
        single_factor="close_t1_over_close_t", suspension_compression="clip_10_percent"
    )
    snapshot["redacted_json"] = to_json(snapshot["config"])
    snapshot["snapshot_id"] = stable_sha256(snapshot["config"])
    legacy_path = snapshot_path.with_name(f'{snapshot["snapshot_id"]}.json')
    legacy_bytes = to_json(snapshot).encode()
    snapshot_path.unlink()
    legacy_path.write_bytes(legacy_bytes)
    config = model_config(tmp_path)
    source = modeling._load_source_bundle(config)
    modeling._validate_source_compatibility(config, source.source_config)
    assert source.source_config.snapshot_id == snapshot["snapshot_id"]
    assert source.source_config.config.schema_version == "experiment-config/1.5"
    assert source.source_config.config.mcts is None
    assert legacy_path.read_bytes() == legacy_bytes


def test_native_source_includes_both_statuses_and_excludes_failed(
    tmp_path: Path,
) -> None:
    write_factor_source(tmp_path)
    config = model_config(tmp_path)
    source = modeling._load_source_bundle(config)
    assert tuple(c.source_status for c in source.candidates) == ("accepted", "rejected")
    assert source.excluded_status_counts == (("failed", 1),)
    modeling._validate_source_compatibility(config, source.source_config)
    invalid = replace(
        source.source_config,
        config=replace(
            source.source_config.config,
            architecture=replace(
                source.source_config.config.architecture, name="chain"
            ),
        ),
    )
    with pytest.raises(modeling.LightGBMIntegrationError, match="MUST_BE_GRAPH"):
        modeling._validate_source_compatibility(config, invalid)
    overlapping = replace(
        source.source_config,
        config=replace(
            source.source_config.config,
            data=replace(source.source_config.config.data, end_date="2020-01-04"),
        ),
    )
    with pytest.raises(modeling.LightGBMIntegrationError, match="SOURCE_"):
        modeling._validate_source_compatibility(config, overlapping)
    csv_path = tmp_path / "source/factor_library/factors.csv"
    csv_path.write_text(
        csv_path.read_text(encoding="utf-8").replace("rejected", "accepted"),
        encoding="utf-8",
    )
    with pytest.raises(modeling.LightGBMIntegrationError, match="LINEAGE_MISMATCH"):
        modeling._load_source_bundle(config)


def test_model_source_identity_checks_allow_relocation(tmp_path: Path) -> None:
    write_factor_source(tmp_path)
    config = model_config(tmp_path)
    source = modeling._load_source_bundle(config).source_config
    for name in ("market", "exposure", "mask"):
        provider = getattr(config.qlib, name)
        relocated = replace(
            config,
            qlib=replace(
                config.qlib,
                **{name: replace(provider, provider_uri="different-directory")},
            ),
        )
        modeling._validate_source_compatibility(relocated, source)
        changed_fields = replace(
            provider,
            fields=(replace(provider.fields[0], expression="$high"),),
        )
        invalid = replace(config, qlib=replace(config.qlib, **{name: changed_fields}))
        with pytest.raises(
            modeling.LightGBMIntegrationError, match="DATA_IDENTITY_MISMATCH"
        ):
            modeling._validate_source_compatibility(invalid, source)


@pytest.mark.parametrize(
    "definition", ("open_t2_over_open_t1", "close_t1_over_close_t")
)
def test_model_preflight_needs_no_market_manifest(
    tmp_path: Path, definition: str
) -> None:
    write_factor_source(tmp_path)
    config = model_config(tmp_path)
    config = replace(config, label=replace(config.label, return_definition=definition))
    assert not (
        Path(config.qlib.market.provider_uri) / "cosmosalpha_market_manifest.json"
    ).exists()
    report = modeling.preflight_lightgbm_integration(config, "valid-model")
    assert report.candidate_count == 2
    assert {issue.code for issue in report.issues} <= {"MODEL_DEPENDENCY_MISSING"}
    assert not (tmp_path / "valid-model").exists()


@pytest.mark.parametrize("source_name", ("market", "exposure", "mask"))
def test_model_preflight_checks_source_without_outputs(
    tmp_path: Path, source_name: str
) -> None:
    write_factor_source(tmp_path)
    config = model_config(tmp_path)
    provider = getattr(config.qlib, source_name)
    changed = replace(
        provider, fields=(replace(provider.fields[0], expression="$high"),)
    )
    config = replace(config, qlib=replace(config.qlib, **{source_name: changed}))
    report = modeling.preflight_lightgbm_integration(config, "invalid-model")
    assert not report.ready
    issues = [
        issue for issue in report.issues if issue.code == "SOURCE_OR_CONFIG_INVALID"
    ]
    assert len(issues) == 1
    assert "DATA_IDENTITY_MISMATCH" in issues[0].message
    assert not (tmp_path / "invalid-model").exists()


@pytest.mark.parametrize(
    ("definition", "price_field"),
    (("open_t2_over_open_t1", "open"), ("close_t1_over_close_t", "close")),
)
def test_model_assembly_passes_all_features_and_saves_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    definition: str,
    price_field: str,
) -> None:
    write_factor_source(tmp_path)
    config = model_config(tmp_path)
    config = replace(config, label=replace(config.label, return_definition=definition))
    observed: dict[str, object] = {}

    class FakeBooster:
        best_iteration = 2

        def model_to_string(self) -> str:
            return "fixed model"

    class FakeModel:
        model = FakeBooster()

        def predict(self, dataset: object, *, segment: str) -> object:
            observed.setdefault("predicted", []).append(segment)
            return segment

    def fixed_snapshot(
        _config: LightGBMIntegrationConfig,
        _specs: object,
        artifacts: LocalArtifactRepository,
    ) -> object:
        provider = FixedSampleMarketDataProvider(
            artifacts,
            instruments=tuple(f"sh{600000 + index}" for index in range(12)),
        )
        return provider.load_snapshot(
            MarketDataRequest(
                market="cn",
                universe="all_a_share",
                start_date="2020-01-02",
                end_date="2020-01-04",
                warmup_start_date="2020-01-01",
                frequency="1d",
                fields=(price_field, "volume"),
                dataset_version="fixed-model",
                price_adjustment="post_adjusted",
                schema_version="market-data/1.0",
            )
        )

    def fixed_dataset(
        _config: object, selected: tuple[str, ...], *_args: object
    ) -> tuple[object, object]:
        observed["selected"] = selected
        return object(), object()

    monkeypatch.setattr(
        modeling,
        "preflight_lightgbm_integration",
        lambda *_: LightGBMPreflightReport("model", True, 2, ()),
    )
    monkeypatch.setattr(modeling, "_load_model_snapshot", fixed_snapshot)
    monkeypatch.setattr(modeling, "_build_qlib_dataset", fixed_dataset)
    monkeypatch.setattr(
        modeling,
        "_fit_qlib_model",
        lambda *_: (
            FakeModel(),
            {"valid": {"l2": [1.0]}},
            ModelRuntimeVersions("3.12", "mock", "mock", "mock"),
        ),
    )
    monkeypatch.setattr(
        modeling,
        "_evaluate_predictions",
        lambda *_args, **_kwargs: (
            ({"datetime": "2020-01-04", "prediction": 0.1},),
            ({"datetime": "2020-01-04", "ic": 0.2},),
            SignalMetrics(0.2, 0.1, 2.0, 0.3, 0.1, 3.0, 12, 1),
        ),
    )
    monkeypatch.setattr(modeling, "_concat_prediction_segments", lambda *_: object())
    monkeypatch.setattr(
        modeling,
        "_run_qlib_backtest",
        lambda *_: (
            PortfolioMetrics(0.1, 1.0, -0.1, 1.0),
            ({"datetime": "2020-01-04", "return": 0.01},),
            (),
        ),
    )
    result = modeling.run_lightgbm_integration(config, "model")
    assert observed["selected"] == ("factor-0", "factor-1")
    assert observed["predicted"] == ["valid", "test"]
    assert (result.candidate_factor_count, result.selected_factor_count) == (2, 2)
    artifacts = LocalArtifactRepository(tmp_path / "model")
    for ref in (
        result.model_ref,
        result.predictions_ref,
        result.training_curve_ref,
        result.portfolio_report_ref,
    ):
        assert artifacts.verify(ref)
    objects = LocalExperimentRepository(tmp_path / "model")
    selection = objects.get_object(result.factor_selection_ref, FactorSelectionResult)
    assert selection.included_statuses == ("accepted", "rejected")
    assert not selection.excluded_factors


@pytest.mark.parametrize("mask_scope", ("legacy", "full", "partial"))
def test_daily_backtest_uses_opening_limits_and_passes_zero_costs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mask_scope: str,
) -> None:
    qlib = pytest.importorskip("qlib")
    pd = pytest.importorskip("pandas")
    backtest_module = importlib.import_module("qlib.backtest")
    evaluate = importlib.import_module("qlib.contrib.evaluate")
    from types import SimpleNamespace

    config = model_config(tmp_path)
    start, end = config.segments.test.start_date, "2020-01-05"
    config = replace(
        config,
        data=replace(config.data, end_date=end),
        segments=replace(config.segments, test=DateSegmentConfig(start, end)),
    )
    trade_date = pd.Timestamp(start)
    stocks = tuple(f"sh{600000 + index}" for index in range(7))
    index = pd.MultiIndex.from_product(
        [stocks, [trade_date]], names=("instrument", "datetime")
    )
    if mask_scope == "legacy":
        manifest = {"schema_version": "tushare-mask-age-derived/1.0"}
    else:
        manifest = {"rule": "open"}
        if mask_scope == "partial":
            manifest.update(universe="opening_scope", start=start, end=start)
    (Path(config.qlib.mask.provider_uri) / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    mask_rows = pd.DataFrame(
        {
            "$entry_tradable_mask": [1, 0, 1, 1, np.nan, np.nan, 0],
            "$exit_tradable_mask": [1, 1, 1, 0, np.nan, np.nan, 0],
        },
        index=index,
    )
    coverage = {stocks[i]: [(trade_date, trade_date)] for i in (0, 1, 3, 4, 6)}

    def features(
        codes: list[str] | dict[str, object],
        fields: list[str],
        *,
        start_time: str,
        end_time: str,
        freq: str,
    ) -> pd.DataFrame:
        assert start_time == start and freq == "day"
        if mask_scope == "partial":
            assert codes == coverage and end_time == start
        else:
            assert codes == list(stocks) and end_time == end
        return mask_rows.loc[list(codes), fields]

    monkeypatch.setattr(
        importlib.import_module("qlib.data"),
        "D",
        SimpleNamespace(
            instruments=lambda name: name,
            list_instruments=lambda name, **_: (
                coverage if name == "opening_scope" else list(stocks)
            ),
            features=features,
        ),
    )
    observed: dict[str, object] = {}
    report = pd.DataFrame(
        {"return": [0.01, -0.02], "cost": [0.0, 0.0]},
        index=pd.to_datetime(["2020-01-04", "2020-01-05"]),
    )

    def backtest(**kwargs: object) -> tuple[dict[str, object], dict[str, object]]:
        observed.update(kwargs)
        return {"1day": (report, {})}, {}

    monkeypatch.setattr(qlib, "init", lambda **_: None)
    monkeypatch.setattr(backtest_module, "backtest", backtest)
    monkeypatch.setattr(
        evaluate,
        "risk_analysis",
        lambda *_args, **_kwargs: pd.DataFrame(
            {"risk": [0.25, 1.5, -0.15]},
            index=["annualized_return", "information_ratio", "max_drawdown"],
        ),
    )
    metrics, _, _ = modeling._run_qlib_backtest(config, object())
    assert observed["executor"]["kwargs"]["time_per_step"] == "day"
    exchange_config = observed["exchange_kwargs"]["exchange"]
    exchange_settings = exchange_config["kwargs"]
    assert exchange_settings["deal_price"] == "open"
    assert all(
        exchange_settings[name] == 0
        for name in ("open_cost", "close_cost", "min_cost", "impact_cost")
    )
    assert observed["strategy"]["kwargs"]["topk"] == 50
    assert observed["strategy"]["kwargs"]["n_drop"] == 5
    assert metrics.annualized_return == 0.25

    exchange = object.__new__(exchange_config["class"])
    exchange.buy_price = "$open"
    exchange.quote_df = pd.DataFrame(
        {
            "$open": [np.nan, 10.1, 11.0, 9.5, 10.0, 10.0, 10.0],
            "$close": [10.0, 11.1, 10.0, 10.0, 10.0, 10.0, 10.0],
            "$change": [0.0, 0.11, 0.0, 0.0, 0.0, 0.0, 0.0],
            "Ref($close,1)": [10.0, 10.0, 10.0, 10.0, 10.0, np.nan, 10.0],
        },
        index=index,
    )
    exchange._update_limit(exchange_settings["limit_threshold"])
    quotes = exchange.quote_df.droplevel("datetime").to_dict(orient="index")
    exchange.quote = SimpleNamespace(
        get_all_stock=lambda: quotes.keys(),
        get_data=lambda stock, _start, _end, field, method=None: quotes[stock].get(
            field, False
        ),
    )
    buy = backtest_module.Order.BUY
    sell = backtest_module.Order.SELL
    assert not exchange.is_stock_tradable("sh600000", trade_date, trade_date)
    assert not exchange.check_stock_suspended("sh600000", trade_date, trade_date)
    assert exchange.get_close("sh600000", trade_date, trade_date) == 10.0
    assert not exchange.is_stock_tradable("sh600001", trade_date, trade_date, buy)
    assert exchange.is_stock_tradable("sh600001", trade_date, trade_date, sell)
    assert exchange.is_stock_tradable("sh600002", trade_date, trade_date, buy) == (
        mask_scope == "full"
    )
    assert exchange.is_stock_tradable("sh600003", trade_date, trade_date, buy)
    assert not exchange.is_stock_tradable("sh600003", trade_date, trade_date, sell)
    assert exchange.is_stock_tradable("sh600004", trade_date, trade_date, buy) == (
        mask_scope == "legacy"
    )
    assert not exchange.is_stock_tradable("sh600005", trade_date, trade_date, buy)
    assert not exchange.is_stock_tradable("sh600006", trade_date, trade_date)


@pytest.mark.parametrize(
    "forbid_both_sides", [False, True], ids=["default", "explicit"]
)
@pytest.mark.parametrize("use_legacy_mask", [False, True], ids=["threshold", "legacy"])
def test_topdrop_executes_trades_in_allowed_opening_directions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forbid_both_sides: bool,
    use_legacy_mask: bool,
) -> None:
    qlib = pytest.importorskip("qlib")
    pd = pytest.importorskip("pandas")
    monkeypatch.setattr(qlib, "init", partial(qlib.init, kernels=1))

    dates = pd.bdate_range("2020-01-01", periods=6).strftime("%Y-%m-%d").tolist()
    first_trade, rotate = dates[3:5]
    # Limit-up, limit-down, suspended, invalid, and normal opening quotes.
    limit_move = 0.5 if use_legacy_mask else 1.0
    opening_prices = (10.0 + limit_move, 10.0 - limit_move, np.nan, 0.0, 10.0)
    cohort_size = len(opening_prices)
    stocks = tuple(f"SH{600000 + i}" for i in range(2 * cohort_size))
    held, candidates = stocks[:cohort_size], stocks[cohort_size:]

    config = model_config(tmp_path)
    backtest = replace(config.backtest, topk=cohort_size, n_drop=cohort_size)
    if forbid_both_sides:
        backtest = replace(backtest, forbid_all_trade_at_limit=True)
    config = replace(
        config,
        backtest=backtest,
        data=replace(config.data, end_date=rotate),
        segments=replace(config.segments, test=DateSegmentConfig(first_trade, rotate)),
    )
    market = Path(config.qlib.market.provider_uri)
    mask = Path(config.qlib.mask.provider_uri)
    calendar = "\n".join(dates) + "\n"
    for provider in (market, mask):
        for name in ("day.txt", "day_future.txt"):
            (provider / "calendars" / name).write_text(calendar, encoding="utf-8")
    if use_legacy_mask:
        (mask / "manifest.json").write_text(
            json.dumps({"schema_version": "tushare-mask-age-derived/1.0"}),
            encoding="utf-8",
        )
    (market / "instruments" / f"{config.universe.name}.txt").write_text(
        "".join(f"{stock}\t{dates[0]}\t{dates[-1]}\n" for stock in stocks),
        encoding="utf-8",
    )
    for stock, price in zip(stocks, opening_prices * 2, strict=True):
        opens = np.full(len(dates), 10.0)
        closes = opens.copy()
        opens[4] = price
        closes[4] = np.nan if np.isnan(price) else 10.2
        write_qlib_field(market, stock, "open", 0, opens)
        write_qlib_field(market, stock, "close", 0, closes)
        write_qlib_field(market, stock, "factor", 0, np.ones(len(dates)))
        write_qlib_field(market, stock, "volume", 0, np.full(len(dates), 1e6))
        if use_legacy_mask:
            entry = np.ones(len(dates))
            exit_ = np.ones(len(dates))
            entry[4] = price != 10.0 + limit_move
            exit_[4] = price != 10.0 - limit_move
            write_qlib_field(mask, stock, "entry_tradable_mask", 0, entry)
            write_qlib_field(mask, stock, "exit_tradable_mask", 0, exit_)

    signal = pd.Series(
        [1.0] * cohort_size + [0.0] * (2 * cohort_size) + [1.0] * cohort_size,
        index=pd.MultiIndex.from_product(
            [pd.to_datetime(dates[2:4]), stocks],
            names=("datetime", "instrument"),
        ),
    )
    _, _, positions = modeling._run_qlib_backtest(config, signal)
    positions = tuple(row for row in positions if "amount" in row)
    before = {row["instrument"] for row in positions if row["datetime"] == first_trade}
    after = {row["instrument"] for row in positions if row["datetime"] == rotate}
    assert before == set(held)
    assert before - after == ({held[4]} if forbid_both_sides else {held[0], held[4]})
    assert after - before == (
        {candidates[4]} if forbid_both_sides else {candidates[1], candidates[4]}
    )
