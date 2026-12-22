"""Fixed numerical, mask and causality regression checks."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cosmosalpha.core import (
    ObjectRef,
    ReturnsConfig,
    decode_record_artifact,
    encode_columnar_records,
)
from cosmosalpha.factors import (
    CalculationFrame,
    FactorCalculationError,
    FactorCalculator,
    evaluate_factor_spec,
)
from cosmosalpha.storage import LocalArtifactRepository
from tests.fixtures import make_frame, make_spec


class FactorOperatorExecutionTest(unittest.TestCase):
    """Verify base operator execution semantics."""

    def test_elementwise_operators_preserve_missing_and_invalid_domains(self) -> None:
        frame = make_frame(
            datetimes=("2020-01-01",) * 5,
            instruments=("a", "b", "c", "d", "e"),
            fields={
                "close": (4.0, -1.0, 0.0, math.nan, 9.0),
                "open": (2.0, 2.0, 0.0, 1.0, math.nan),
            },
        )

        np.testing.assert_allclose(
            evaluate_factor_spec(
                make_spec("div(close, open)", required_fields=("close", "open")),
                frame,
            ),
            np.array([2.0, -0.5, math.nan, math.nan, math.nan]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("sqrt(close)"), frame),
            np.array([2.0, math.nan, 0.0, math.nan, 3.0]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("log(close)"), frame),
            np.array([math.log(4.0), math.nan, math.nan, math.nan, math.log(9.0)]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("inv(close)"), frame),
            np.array([0.25, -1.0, math.nan, math.nan, 1.0 / 9.0]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("sigmoid(close)"), frame),
            1.0 / (1.0 + np.exp(-np.array([4.0, -1.0, 0.0, math.nan, 9.0]))),
            equal_nan=True,
        )

    def test_rank_operators_are_by_date_and_use_eligible_tie_ranks(self) -> None:
        frame = make_frame(
            datetimes=("2020-01-01",) * 3 + ("2020-01-02",) * 3,
            instruments=("a", "b", "c", "a", "b", "c"),
            fields={
                "close": (1.0, 2.0, 100.0, 5.0, 5.0, 7.0),
                "open": (3.0, 2.0, 1.0, 7.0, 5.0, 5.0),
            },
            eligible=(True, True, False, True, True, True),
        )

        rank_close = evaluate_factor_spec(make_spec("rank(close)"), frame)
        np.testing.assert_allclose(
            rank_close,
            np.array([0.5, 1.0, math.nan, 0.5, 0.5, 1.0]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(
                make_spec("rank_sub(close, open)", required_fields=("close", "open")),
                frame,
            ),
            rank_close - np.array([1.0, 0.5, math.nan, 1.0, 0.5, 0.5]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(
                make_spec("rank_div(close, open)", required_fields=("close", "open")),
                frame,
            ),
            rank_close / np.array([1.0, 0.5, math.nan, 1.0, 0.5, 0.5]),
            equal_nan=True,
        )

    def test_indneutralize_uses_date_industry_and_eligible_samples(self) -> None:
        frame = make_frame(
            datetimes=("2020-01-01",) * 4 + ("2020-01-02",) * 4,
            instruments=("a", "b", "c", "d", "a", "b", "c", "d"),
            fields={"close": (1.0, 3.0, 100.0, 10.0, 2.0, 6.0, 8.0, 9.0)},
            industry=(1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0),
            eligible=(True, True, False, True, True, True, True, False),
        )

        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("indneutralize(close)"), frame),
            np.array([-1.0, 1.0, math.nan, 0.0, -2.0, 2.0, 0.0, math.nan]),
            equal_nan=True,
        )

        missing_context = make_frame(
            datetimes=("2020-01-01",),
            instruments=("a",),
            fields={"close": (1.0,)},
            industry=(math.nan,),
        )
        # A supplied, entirely unknown industry column is not absent context.
        np.testing.assert_equal(
            evaluate_factor_spec(make_spec("indneutralize(close)"), missing_context),
            [math.nan],
        )
        missing_context = CalculationFrame(
            datetimes=missing_context.datetimes,
            instruments=missing_context.instruments,
            fields=missing_context.fields,
            context_fields={},
            eligible_mask=missing_context.eligible_mask,
        )
        with self.assertRaises(FactorCalculationError):
            evaluate_factor_spec(make_spec("indneutralize(close)"), missing_context)

        # Record conversion must not turn an absent field into a supplied NaN column.
        missing_frame = CalculationFrame.from_records(
            market_records=(
                {"datetime": "2020-01-01", "instrument": "a", "close": 1.0},
            ),
            exposure_records=({"datetime": "2020-01-01", "instrument": "a"},),
            mask_records=(
                {"datetime": "2020-01-01", "instrument": "a", "eligible_mask": True},
            ),
            required_fields=("close",),
        )
        self.assertNotIn("industry_id", missing_frame.context_fields)
        with self.assertRaisesRegex(FactorCalculationError, "MISSING_OPERATOR_CONTEXT"):
            evaluate_factor_spec(make_spec("indneutralize(close)"), missing_frame)

    def test_indneutralize_does_not_group_unknown_industries(self) -> None:
        frame = make_frame(
            datetimes=("2020-01-01",) * 4,
            instruments=("a", "b", "c", "d"),
            fields={"close": (1.0, 3.0, 100.0, 200.0)},
            industry=(801780.0, 801780.0, math.nan, math.nan),
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("indneutralize(close)"), frame),
            np.array([-1.0, 1.0, math.nan, math.nan]),
            equal_nan=True,
        )

    def test_rolling_operators_respect_groups_and_min_periods(self) -> None:
        frame = make_frame(
            datetimes=tuple(f"2020-01-{day:02d}" for day in range(1, 7)),
            instruments=("a",) * 6,
            fields={"close": (1.0, 2.0, 3.0, math.nan, 5.0, 6.0)},
        )

        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("delay(close, 5)"), frame),
            np.array([math.nan, math.nan, math.nan, math.nan, math.nan, 1.0]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("delta(close, 5)"), frame),
            np.array([math.nan, math.nan, math.nan, math.nan, math.nan, 5.0]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("ts_sum(close, 5)"), frame),
            np.array([math.nan, math.nan, math.nan, math.nan, 11.0, 16.0]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("ts_min(close, 5)"), frame),
            np.array([math.nan, math.nan, math.nan, math.nan, 1.0, 2.0]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("ts_max(close, 5)"), frame),
            np.array([math.nan, math.nan, math.nan, math.nan, 5.0, 6.0]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("ts_argmin(close, 5)"), frame),
            np.array([math.nan, math.nan, math.nan, math.nan, 1.0, 1.0]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("ts_argmax(close, 5)"), frame),
            np.array([math.nan, math.nan, math.nan, math.nan, 5.0, 5.0]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("ts_rank(close, 5)"), frame),
            np.array([math.nan, math.nan, math.nan, math.nan, 1.0, 1.0]),
            equal_nan=True,
        )
        tied_frame = make_frame(
            datetimes=frame.datetimes,
            instruments=frame.instruments,
            fields={"close": (1.0, 2.0, 2.0, math.nan, 2.0, 3.0)},
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("ts_rank(close, 5)"), tied_frame),
            np.array([math.nan, math.nan, math.nan, math.nan, 0.75, 1.0]),
            equal_nan=True,
        )
        with self.assertRaises(FactorCalculationError):
            evaluate_factor_spec(make_spec("ts_sum(close, 6)"), frame)

    def test_rolling_sample_statistics_and_future_information_constraint(self) -> None:
        base_frame = make_frame(
            datetimes=tuple(f"2020-01-{day:02d}" for day in range(1, 7)),
            instruments=("a",) * 6,
            fields={
                "close": (1.0, 2.0, 3.0, 4.0, 5.0, 999.0),
                "open": (2.0, 4.0, 6.0, 8.0, 10.0, -999.0),
            },
        )
        changed_future = make_frame(
            datetimes=base_frame.datetimes,
            instruments=base_frame.instruments,
            fields={
                "close": (1.0, 2.0, 3.0, 4.0, 5.0, -999.0),
                "open": (2.0, 4.0, 6.0, 8.0, 10.0, 999.0),
            },
        )

        std = evaluate_factor_spec(make_spec("ts_stddev(close, 5)"), base_frame)
        zscore = evaluate_factor_spec(make_spec("ts_zscore(close, 5)"), base_frame)
        cov = evaluate_factor_spec(
            make_spec("cov(close, open, 5)", required_fields=("close", "open")),
            base_frame,
        )
        corr = evaluate_factor_spec(
            make_spec("corr(close, open, 5)", required_fields=("close", "open")),
            base_frame,
        )

        self.assertAlmostEqual(std[4], math.sqrt(2.5))
        self.assertAlmostEqual(zscore[4], 2.0 / math.sqrt(2.5))
        self.assertAlmostEqual(cov[4], 5.0)
        self.assertAlmostEqual(corr[4], 1.0)

        missing_frame = make_frame(
            datetimes=tuple(f"2020-02-{day:02d}" for day in range(1, 6)),
            instruments=("a",) * 5,
            fields={
                "close": (1.0, 2.0, math.nan, 4.0, 5.0),
                "open": (2.0, 4.0, math.nan, 8.0, 10.0),
            },
        )
        expected_std = math.sqrt(10.0 / 3.0)
        self.assertAlmostEqual(
            evaluate_factor_spec(make_spec("ts_stddev(close, 5)"), missing_frame)[4],
            expected_std,
        )
        self.assertAlmostEqual(
            evaluate_factor_spec(make_spec("ts_zscore(close, 5)"), missing_frame)[4],
            2.0 / expected_std,
        )
        self.assertAlmostEqual(
            evaluate_factor_spec(
                make_spec("cov(close, open, 5)", required_fields=("close", "open")),
                missing_frame,
            )[4],
            20.0 / 3.0,
        )
        self.assertAlmostEqual(
            evaluate_factor_spec(
                make_spec("corr(close, open, 5)", required_fields=("close", "open")),
                missing_frame,
            )[4],
            1.0,
        )
        np.testing.assert_allclose(
            evaluate_factor_spec(make_spec("ts_sum(close, 5)"), base_frame)[:5],
            evaluate_factor_spec(make_spec("ts_sum(close, 5)"), changed_future)[:5],
            equal_nan=True,
        )


def test_trailing_operator_does_not_read_future_values() -> None:
    dates = tuple(f"2020-01-{index:02d}" for index in range(1, 11))
    fields = {"close": tuple(float(index) for index in range(10))}
    first = make_frame(datetimes=dates, instruments=("a",) * 10, fields=fields)
    second = make_frame(
        datetimes=dates,
        instruments=("a",) * 10,
        fields={"close": fields["close"][:6] + (900.0,) * 4},
    )
    spec = make_spec("ts_sum(close, 5)")
    np.testing.assert_allclose(
        evaluate_factor_spec(spec, first)[:6],
        evaluate_factor_spec(spec, second)[:6],
        equal_nan=True,
    )


@pytest.mark.parametrize(
    ("definition", "price_field", "entry_offset", "exit_offset", "times"),
    (
        ("open_t2_over_open_t1", "open", 1, 2, ("open_t1", "open_t2")),
        ("close_t1_over_close_t", "close", 0, 1, ("close_t", "close_t1")),
    ),
)
def test_forward_returns_align_by_instrument_and_leave_tail_missing(
    tmp_path: Path,
    definition: str,
    price_field: str,
    entry_offset: int,
    exit_offset: int,
    times: tuple[str, str],
) -> None:
    from cosmosalpha.evaluation import ForwardReturnCalculator
    from cosmosalpha.pipeline.smoke import _build_smoke_snapshot

    artifacts = LocalArtifactRepository(tmp_path)
    snapshot = _build_smoke_snapshot(artifacts)
    market = decode_record_artifact(artifacts.get_bytes(snapshot.market_data.data_ref))
    result = ForwardReturnCalculator(
        artifacts, config=ReturnsConfig(single_factor=definition)
    ).calculate(snapshot)
    records = decode_record_artifact(artifacts.get_bytes(result.return_values_ref))
    assert len(records) == len(market)
    assert result.return_definition == definition
    assert result.factor_timestamp == "close_t"
    assert (result.entry_time, result.exit_time) == times
    tail_count = 8 * exit_offset
    for index in range(len(records) - tail_count):
        assert records[index]["forward_return"] == pytest.approx(
            market[index + 8 * exit_offset][price_field]
            / market[index + 8 * entry_offset][price_field]
            - 1.0
        )
    assert all(row["forward_return"] is None for row in records[-tail_count:])
    if price_field == "open":
        for index, row in enumerate(records[:-8]):
            assert row["close_forward_return"] == pytest.approx(
                market[index + 8]["close"] / market[index]["close"] - 1.0
            )
        assert all(row["close_forward_return"] is None for row in records[-8:])
    else:
        assert "close_forward_return" not in records[0]


def test_single_factor_preprocessing_independent_of_future_quote_availability(
    tmp_path: Path,
) -> None:
    from cosmosalpha.evaluation import (
        ForwardReturnCalculator,
        GplearnNeutralizedPreprocessor,
    )
    from cosmosalpha.pipeline.smoke import _build_smoke_snapshot

    artifacts = LocalArtifactRepository(tmp_path)
    snapshot = _build_smoke_snapshot(artifacts)
    calculation = FactorCalculator(artifacts).calculate(
        make_spec("mul(close, volume)", required_fields=("close", "volume")),
        snapshot,
        validation_report_ref=ObjectRef(
            "validation_report", "fixed", "validation-report/1.0"
        ),
    )
    returns = ForwardReturnCalculator(artifacts).calculate(snapshot)
    records = decode_record_artifact(artifacts.get_bytes(returns.return_values_ref))
    unavailable = artifacts.put_bytes(
        encode_columnar_records(
            tuple({**row, "forward_return": None} for row in records)
        ),
        kind=returns.return_values_ref.kind,
        media_type=returns.return_values_ref.media_type,
    )
    processor = GplearnNeutralizedPreprocessor(artifacts, min_cross_section_samples=4)
    before = processor.preprocess(calculation, returns, snapshot)
    after = processor.preprocess(
        calculation,
        replace(
            returns,
            return_values_ref=unavailable,
            valid_sample_count=0,
            missing_sample_count=len(records),
        ),
        snapshot,
    )
    assert before.effective_sample_count > returns.valid_sample_count
    assert before.evaluated_factor_values_ref == after.evaluated_factor_values_ref


def test_forward_returns_skip_labels_with_missing_entry_or_exit_opens() -> None:
    from cosmosalpha.evaluation import forward_open_returns

    # Instrument B has no row on Jan 6, while A has a missing open on Jan 7.
    returns = forward_open_returns(
        np.array([90, 210, 100, 200, 110, np.nan, 220, 130, 225]),
        datetimes=np.array(
            ["2020-01-02"] * 2
            + ["2020-01-03"] * 2
            + ["2020-01-06"]
            + ["2020-01-07"] * 2
            + ["2020-01-08"] * 2
        ),
        instruments=np.array(["a", "b", "a", "b", "a", "a", "b", "a", "b"]),
        holding_period=1,
    )
    np.testing.assert_allclose(returns, [0.1] + [np.nan] * 8)


def test_legacy_close_compression_clips_only_returns_across_gaps() -> None:
    from cosmosalpha.evaluation.preprocessing import _compressed_close_returns

    returns = _compressed_close_returns(np.array([100.0, np.nan, 150.0, 120.0]))
    np.testing.assert_allclose(returns, [0.1, np.nan, -0.2, np.nan])


def test_neutralization_preserves_missing_industry_and_current_date_only() -> None:
    from cosmosalpha.evaluation import preprocess_feature_values

    rng = np.random.default_rng(17)
    industry = np.tile(np.repeat(np.arange(3, dtype=float), 8), 2)
    industry[23] = np.nan
    dates = ("2020-01-01",) * 24 + ("2020-01-02",) * 24
    raw = rng.normal(size=48)
    continuous = rng.normal(size=(48, 4))
    arguments = dict(
        datetimes=dates,
        industry=industry,
        continuous=continuous,
        eligible=np.ones(48, dtype=bool),
        mad_multiplier=5.0,
        min_cross_section_samples=8,
    )
    first = preprocess_feature_values(raw, **arguments)
    altered = raw.copy()
    altered[24:] = 1e9
    second = preprocess_feature_values(altered, **arguments)
    np.testing.assert_allclose(first[:24], second[:24], equal_nan=True)
    assert np.isnan(first[23])
    finite = first[:23]
    assert np.isfinite(finite).all()
    assert float(np.mean(finite)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.std(finite)) == pytest.approx(1.0, abs=1e-12)
