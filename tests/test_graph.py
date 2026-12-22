"""Bounded Graph replay, publication and resume contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cosmosalpha.agents import AcceptanceDecision, EvaluationResult
from cosmosalpha.core import (
    ExperimentConfig,
    ObjectRef,
    ReturnsConfig,
    from_json_value,
    load_experiment_config,
)
from cosmosalpha.data.providers import FixedSampleMarketDataProvider
from cosmosalpha.evaluation import ForwardReturnResult, evaluation_protocol_for_returns
from cosmosalpha.pipeline.graph import (
    GraphConfig,
    GraphResult,
    QualityPoint,
    normalize_quality_point,
)
from cosmosalpha.pipeline.runtime import (
    FormalRuntimeError,
    RuntimeDependencies,
    run_formal_runtime,
)
from cosmosalpha.pipeline.smoke import run_fixed_replay_smoke_loop
from cosmosalpha.storage import LocalArtifactRepository, LocalExperimentRepository
from tests.fixtures import graph_runtime_config, mock_config


def test_graph_quality_normalization_uses_versioned_anchors() -> None:
    public_graph = load_experiment_config().graph
    assert public_graph is not None
    quality = from_json_value(public_graph, GraphConfig).quality
    assert quality.normalization_version == "graph-quality-normalization/3.0"

    prior_upper = QualityPoint("prior-upper", (0.05, -0.07, 0.0008))
    current_upper = QualityPoint("current-upper", (0.08, -0.07, 0.0012))
    assert normalize_quality_point(prior_upper, quality) == pytest.approx(
        (0.625, 0.5, 2 / 3)
    )
    assert normalize_quality_point(current_upper, quality) == pytest.approx(
        (1.0, 0.5, 1.0)
    )

    legacy = replace(
        quality,
        normalization_version="graph-quality-normalization/2.0",
        rank_ic=replace(quality.rank_ic, upper=0.05),
        top20_return=replace(quality.top20_return, upper=0.0008),
    )
    assert normalize_quality_point(prior_upper, legacy) == pytest.approx(
        (1.0, 0.5, 1.0)
    )


@pytest.mark.parametrize("use_close", (False, True))
def test_graph_cold_start_duplicate_budget_and_resume(
    tmp_path: Path, use_close: bool
) -> None:
    config = graph_runtime_config(tmp_path)
    if use_close:
        config = replace(
            config,
            returns=ReturnsConfig("close_t1_over_close_t", "clip_10_percent", 1),
        )
    result = run_formal_runtime(config, run_id="graph", resume=False)
    assert result.architecture_name == "graph"
    assert result.graph_result_ref is not None
    objects = LocalExperimentRepository(tmp_path / "graph")
    graph = objects.get_object(result.graph_result_ref, GraphResult)
    assert len(graph.graph.nodes) == 1
    assert graph.attempts_used == 1
    assert result.factor_library_entry_refs == ()
    assert Path(result.factor_library_csv_path).is_file()
    (return_id,) = objects.list_object_ids("forward_return_result")
    forward_returns = objects.get_object(
        ObjectRef("forward_return_result", return_id, "forward-return-result/1.0"),
        ForwardReturnResult,
    )
    assert forward_returns.return_definition == config.returns.single_factor
    (node,) = graph.graph.nodes.values()
    assert node.evaluation_protocol_id == evaluation_protocol_for_returns(
        config.returns
    )
    assert f"/{config.returns.single_factor}" in node.evaluation_protocol_id
    evaluation = objects.get_object(node.evaluation_result_ref, EvaluationResult)
    metrics = {metric.name: metric for metric in evaluation.metrics}
    if use_close:
        assert "close_rank_ic_mean" not in metrics
    else:
        assert (
            0
            < metrics["close_rank_ic_mean"].sample_count
            <= metrics["rank_ic_mean"].sample_count
        )
        assert (
            "close_rank_ic_mean"
            in Path(result.factor_library_csv_path).read_text().splitlines()[0]
        )
    resumed = run_formal_runtime(config, run_id="graph", resume=True)
    assert resumed.resumed
    assert resumed.graph_result_ref == result.graph_result_ref
    assert resumed.experiment_record_refs == result.experiment_record_refs


def test_incompatible_resume_preserves_config_snapshot(tmp_path: Path) -> None:
    config = graph_runtime_config(tmp_path)
    run_formal_runtime(config, run_id="graph", resume=False)
    objects = LocalExperimentRepository(tmp_path / "graph")
    snapshots = objects.list_object_ids("config_snapshot")
    alternate = replace(config, returns=ReturnsConfig("close_t1_over_close_t"))
    with pytest.raises(FormalRuntimeError, match="RUN_INPUT_MISMATCH"):
        run_formal_runtime(alternate, run_id="graph", resume=True)
    assert len(snapshots) == 1
    assert objects.list_object_ids("config_snapshot") == snapshots


def test_zero_rank_ic_is_rejected_at_the_production_threshold(tmp_path: Path) -> None:
    # This cross-section gives zero RankIC with distinct residual ranks under
    # the next-open return convention.
    instruments = tuple(
        [f"sh{600000 + index:06d}" for index in range(19)]
        + [f"sz{index + 1:06d}" for index in range(9)]
    )

    def provider_factory(
        artifacts: LocalArtifactRepository,
        _config: ExperimentConfig,
    ) -> FixedSampleMarketDataProvider:
        return FixedSampleMarketDataProvider(artifacts, instruments=instruments)

    result = run_formal_runtime(
        mock_config(tmp_path),
        run_id="rejected",
        resume=False,
        dependencies=RuntimeDependencies(market_data_provider_factory=provider_factory),
    )
    objects = LocalExperimentRepository(tmp_path / "rejected")
    evaluation = objects.get_object(result.evaluation_result_refs[0], EvaluationResult)
    assert next(
        m.value for m in evaluation.metrics if m.name == "rank_ic_mean"
    ) == pytest.approx(0)
    decision = objects.get_object(
        result.acceptance_decision_refs[0], AcceptanceDecision
    )
    assert not decision.accepted
    assert "FAIL_RANKIC_THRESHOLD" in decision.reason_codes
    assert not result.factor_library_entry_refs


def test_explicitly_accepted_fixed_sample_is_published(tmp_path: Path) -> None:
    result = run_fixed_replay_smoke_loop(tmp_path)
    assert result.result.experiment_record is not None
    assert result.result.experiment_record.status.value == "accepted"
    objects = LocalExperimentRepository(tmp_path)
    ref = result.result.candidate_results[0].acceptance_decision_ref
    assert ref is not None
    assert objects.get_object(ref, AcceptanceDecision).accepted


def test_graph_acceptance_gate_mismatch_is_not_bypassed(tmp_path: Path) -> None:
    config = graph_runtime_config(tmp_path)
    config = replace(
        config, evaluation=replace(config.evaluation, acceptance_threshold=0.02)
    )
    with pytest.raises(Exception, match="GRAPH_ACCEPTANCE_GATE_MISMATCH"):
        run_formal_runtime(config, run_id="mismatch", resume=False)
