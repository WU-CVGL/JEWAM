import logging
import os
import traceback
import uuid
from collections import Counter
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Union

import hydra
import numpy as np
import pandas as pd
from hydra.utils import instantiate
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.utils.multithreading.worker_pool import Task, WorkerPool
from omegaconf import DictConfig, OmegaConf

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import PDMResults, SensorConfig
from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.common.enums import SceneFrameType
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.scoring.scene_aggregator import SceneAggregator
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex
from navsim.traffic_agents_policies.abstract_traffic_agents_policy import AbstractTrafficAgentsPolicy

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"


def _positive_int(value: object, name: str) -> int:
    parsed_value = int(value)
    if parsed_value < 1:
        raise ValueError(f"{name} must be >= 1, got {parsed_value}.")
    return parsed_value


def _chunk_by_size(items: List[str], batch_size: int) -> List[List[str]]:
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


def _failed_score_row(token: str) -> pd.DataFrame:
    score_row = pd.DataFrame([PDMResults.get_empty_results()])
    score_row["valid"] = False
    score_row["token"] = token
    return score_row


def _score_trajectory(
    token: str,
    metric_cache,
    trajectory,
    simulator: PDMSimulator,
    scorer: PDMScorer,
    traffic_agents_policy: AbstractTrafficAgentsPolicy,
) -> pd.DataFrame:
    score_row, ego_simulated_states = pdm_score(
        metric_cache=metric_cache,
        model_trajectory=trajectory,
        future_sampling=simulator.proposal_sampling,
        simulator=simulator,
        scorer=scorer,
        traffic_agents_policy=traffic_agents_policy,
    )
    score_row["valid"] = True
    score_row["log_name"] = metric_cache.log_name
    score_row["frame_type"] = metric_cache.scene_type
    score_row["start_time"] = metric_cache.timepoint.time_s
    end_pose = StateSE2(
        x=trajectory.poses[-1, 0],
        y=trajectory.poses[-1, 1],
        heading=trajectory.poses[-1, 2],
    )
    absolute_endpoint = relative_to_absolute_poses(metric_cache.ego_state.rear_axle, [end_pose])[0]
    score_row["endpoint_x"] = absolute_endpoint.x
    score_row["endpoint_y"] = absolute_endpoint.y
    score_row["start_point_x"] = metric_cache.ego_state.rear_axle.x
    score_row["start_point_y"] = metric_cache.ego_state.rear_axle.y
    score_row["ego_simulated_states"] = [ego_simulated_states]  # used for two-frames extended comfort
    score_row["token"] = token
    return score_row


def _score_single_token(
    token: str,
    agent: AbstractAgent,
    scene_loader: SceneLoader,
    metric_cache_loader: MetricCacheLoader,
    simulator: PDMSimulator,
    scorer: PDMScorer,
    traffic_agents_policy: AbstractTrafficAgentsPolicy,
) -> pd.DataFrame:
    try:
        metric_cache = metric_cache_loader.get_from_token(token)
        agent_input = scene_loader.get_agent_input_from_token(token)
        if agent.requires_scene:
            trajectory = agent.compute_trajectory(agent_input, scene_loader.get_scene_from_token(token))
        else:
            trajectory = agent.compute_trajectory(agent_input)
        return _score_trajectory(
            token,
            metric_cache,
            trajectory,
            simulator,
            scorer,
            traffic_agents_policy,
        )
    except Exception:
        logger.warning("----------- Agent failed for token %s:", token)
        traceback.print_exc()
        return _failed_score_row(token)


def _score_stage(
    stage_name: str,
    tokens_to_evaluate: List[str],
    agent_batch_size: int,
    agent: AbstractAgent,
    scene_loader: SceneLoader,
    metric_cache_loader: MetricCacheLoader,
    simulator: PDMSimulator,
    scorer: PDMScorer,
    traffic_agents_policy: AbstractTrafficAgentsPolicy,
    thread_id: str,
    node_id: int,
) -> List[pd.DataFrame]:
    """Run one NavHard stage, batching only the agent inference step."""
    batched_agent_inference = (
        agent_batch_size > 1 and not agent.requires_scene and callable(getattr(agent, "compute_trajectories", None))
    )
    logger.info(
        "%s: scenarios=%s, agent_batch_size=%s, batched_agent_inference=%s.",
        stage_name,
        len(tokens_to_evaluate),
        agent_batch_size,
        batched_agent_inference,
    )

    pdm_results: List[pd.DataFrame] = []
    for batch_start, token_batch in enumerate(_chunk_by_size(tokens_to_evaluate, agent_batch_size)):
        batch_index_start = (batch_start * agent_batch_size) + 1
        batch_index_end = batch_index_start + len(token_batch) - 1
        logger.info(
            "Processing %s scenarios %s-%s / %s in thread_id=%s, node_id=%s",
            stage_name,
            batch_index_start,
            batch_index_end,
            len(tokens_to_evaluate),
            thread_id,
            node_id,
        )

        if not batched_agent_inference:
            for token in token_batch:
                pdm_results.append(
                    _score_single_token(
                        token,
                        agent,
                        scene_loader,
                        metric_cache_loader,
                        simulator,
                        scorer,
                        traffic_agents_policy,
                    )
                )
            continue

        batch_tokens = []
        batch_metric_caches = []
        batch_agent_inputs = []
        for token in token_batch:
            try:
                batch_metric_caches.append(metric_cache_loader.get_from_token(token))
                batch_agent_inputs.append(scene_loader.get_agent_input_from_token(token))
                batch_tokens.append(token)
            except Exception:
                logger.warning("----------- Agent input loading failed for token %s:", token)
                traceback.print_exc()
                pdm_results.append(_failed_score_row(token))

        if not batch_agent_inputs:
            continue

        try:
            trajectories = agent.compute_trajectories(batch_agent_inputs)
            if len(trajectories) != len(batch_agent_inputs):
                raise RuntimeError(
                    f"Agent returned {len(trajectories)} trajectories for {len(batch_agent_inputs)} inputs."
                )
        except Exception:
            logger.warning(
                "----------- Batched agent inference failed for %s tokens %s; "
                "falling back to single-token inference.",
                stage_name,
                batch_tokens,
            )
            traceback.print_exc()
            for token in batch_tokens:
                pdm_results.append(
                    _score_single_token(
                        token,
                        agent,
                        scene_loader,
                        metric_cache_loader,
                        simulator,
                        scorer,
                        traffic_agents_policy,
                    )
                )
            continue

        for token, metric_cache, trajectory in zip(batch_tokens, batch_metric_caches, trajectories):
            try:
                pdm_results.append(
                    _score_trajectory(
                        token,
                        metric_cache,
                        trajectory,
                        simulator,
                        scorer,
                        traffic_agents_policy,
                    )
                )
            except Exception:
                logger.warning("----------- PDM scoring failed for token %s:", token)
                traceback.print_exc()
                pdm_results.append(_failed_score_row(token))

    return pdm_results


def run_pdm_score(
    args: List[Dict[str, Union[List[str], DictConfig]]],
) -> List[pd.DataFrame]:
    """
    Helper function to run PDMS evaluation in.
    :param args: input arguments
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

    log_names = sorted({a["log_file"] for a in args})
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert (
        simulator.proposal_sampling == scorer.proposal_sampling
    ), "Simulator and scorer proposal sampling has to be identical"
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        synthetic_sensor_path=Path(cfg.synthetic_sensor_path),
        original_sensor_path=Path(cfg.original_sensor_path),
        data_path=Path(cfg.navsim_log_path),
        synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    agent_batch_size = _positive_int(cfg.get("agent_batch_size", 1), "agent_batch_size")
    traffic_agents_policy_stage_one: AbstractTrafficAgentsPolicy = instantiate(
        cfg.traffic_agents_policy.reactive, simulator.proposal_sampling
    )
    tokens_to_evaluate_stage_one = sorted(set(scene_loader.tokens_stage_one) & set(metric_cache_loader.tokens))
    pdm_results = _score_stage(
        "stage one",
        tokens_to_evaluate_stage_one,
        agent_batch_size,
        agent,
        scene_loader,
        metric_cache_loader,
        simulator,
        scorer,
        traffic_agents_policy_stage_one,
        thread_id,
        node_id,
    )

    traffic_agents_policy_stage_two: AbstractTrafficAgentsPolicy = instantiate(
        cfg.traffic_agents_policy.reactive, simulator.proposal_sampling
    )
    reactive_tokens_stage_two = scene_loader.reactive_tokens_stage_two or []
    tokens_to_evaluate_stage_two = sorted(set(reactive_tokens_stage_two) & set(metric_cache_loader.tokens))
    pdm_results.extend(
        _score_stage(
            "stage two",
            tokens_to_evaluate_stage_two,
            agent_batch_size,
            agent,
            scene_loader,
            metric_cache_loader,
            simulator,
            scorer,
            traffic_agents_policy_stage_two,
            thread_id,
            node_id,
        )
    )

    return pdm_results


def compute_final_scores(pdm_score_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute final scores after injecting the two-frame extended comfort score
    into the weighted metrics.

    :param pdm_score_df: Original PDM score DataFrame with all tokens
    :return: DataFrame with final score computed
    """
    df = pdm_score_df.reset_index()

    assert (
        not df["two_frame_extended_comfort"].isna().any()
    ), "Found NaN in 'two_frame_extended_comfort'. Please check aggregator completeness."

    two_frame_scores = df["two_frame_extended_comfort"].to_numpy()
    weighted_metrics = np.stack(df["weighted_metrics"].to_numpy())  # shape: (N, M)
    weighted_metrics_array = np.stack(df["weighted_metrics_array"].to_numpy())  # shape: (N, M)

    two_frame_idx = WeightedMetricIndex.TWO_FRAME_EXTENDED_COMFORT
    weighted_metrics[:, two_frame_idx] = two_frame_scores

    weighted_sum = (weighted_metrics * weighted_metrics_array).sum(axis=1)
    total_weight = weighted_metrics_array.sum(axis=1)

    assert np.all(total_weight > 0), "Found total_weight == 0 during score computation."

    weighted_metric_scores = weighted_sum / total_weight
    df["score"] = df["multiplicative_metrics_prod"].to_numpy() * weighted_metric_scores

    df.drop(columns=["weighted_metrics", "weighted_metrics_array", "multiplicative_metrics_prod"], inplace=True)

    return df


def calculate_weighted_average_score(df: pd.DataFrame) -> pd.Series:
    """
    Calculate the weighted average for all score columns in the dataframe.
    Automatically normalizes weights if they do not sum to 1.
    """
    score_cols = [c for c in df.columns if c not in {"weight", "token"}]

    if df.empty:
        return pd.Series([np.nan] * len(score_cols), index=score_cols)

    weights = df["weight"].to_numpy()
    scores = df[score_cols].to_numpy()
    total_weight = weights.sum()

    if total_weight == 0:
        return pd.Series([np.nan] * len(score_cols), index=score_cols)

    weighted_avg = (scores * weights[:, None]).sum(axis=0) / total_weight
    return pd.Series(weighted_avg, index=score_cols)


def calculate_individual_mapping_scores(
    pdm_score_df: pd.DataFrame, all_mappings: Dict[Tuple[str, str], List[Tuple[str, str]]]
) -> pd.Series:
    """
    Args:
        pdm_score_df: DataFrame containing scores for all tokens
        all_mappings: Two-stage mapping dictionary
    Returns:
        Average score calculated using group multiplication
    """
    all_group_scores = []
    stage1_group_scores = []
    stage2_group_scores = []

    for (orig_token, prev_token), second_stage_pairs in all_mappings.items():

        first_tokens = [pair[0] for pair in second_stage_pairs if len(pair) > 0]
        second_tokens = [pair[1] for pair in second_stage_pairs if len(pair) > 1]

        group1_stage1_df = pdm_score_df[pdm_score_df["token"] == orig_token]
        group1_stage2_df = pdm_score_df[pdm_score_df["token"].isin(first_tokens)]

        group2_stage1_df = pdm_score_df[pdm_score_df["token"] == prev_token]
        group2_stage2_df = pdm_score_df[pdm_score_df["token"].isin(second_tokens)]

        group1_stage1_scores = calculate_weighted_average_score(group1_stage1_df)
        group1_stage2_scores = calculate_weighted_average_score(group1_stage2_df)

        group2_stage1_scores = calculate_weighted_average_score(group2_stage1_df)
        group2_stage2_scores = calculate_weighted_average_score(group2_stage2_df)

        stage1_group_scores.append(group1_stage1_scores)
        stage1_group_scores.append(group2_stage1_scores)

        stage2_group_scores.append(group1_stage2_scores)
        stage2_group_scores.append(group2_stage2_scores)

        group1_scores = group1_stage1_scores * group1_stage2_scores

        group2_scores = group2_stage1_scores * group2_stage2_scores

        avg_scores = (group1_scores + group2_scores) / 2
        all_group_scores.append(avg_scores)

    return (
        pd.DataFrame(all_group_scores).mean(),
        pd.DataFrame(stage1_group_scores).mean(),
        pd.DataFrame(stage2_group_scores).mean(),
    )


def create_scene_aggregators(
    all_mappings: Dict[Tuple[str, str], List[Tuple[str, str]]],
    full_score_df: pd.DataFrame,
    proposal_sampling: TrajectorySampling,
) -> pd.DataFrame:

    full_score_df["two_frame_extended_comfort"] = np.nan
    full_score_df["weight"] = np.nan
    full_score_df = full_score_df.set_index("token")

    all_updates = []

    for (now_frame, previous_frame), second_stage in all_mappings.items():
        aggregator = SceneAggregator(
            now_frame=now_frame,
            previous_frame=previous_frame,
            second_stage=second_stage,
            score_df=full_score_df,
            proposal_sampling=proposal_sampling,
        )
        updated_rows = aggregator.aggregate_scores()

        all_updates.append(updated_rows)

    all_updates_df = pd.concat(all_updates, ignore_index=True).set_index("token")
    full_score_df.update(all_updates_df)
    full_score_df.reset_index(inplace=True)
    full_score_df = full_score_df.drop(columns=["ego_simulated_states"])

    return full_score_df


def _validate_scored_tokens(pdm_score_df: pd.DataFrame, expected_tokens: List[str]) -> None:
    """Fail before aggregation unless every expected NavHard token has exactly one score row."""
    expected_counts = Counter(expected_tokens)
    actual_counts = Counter(pdm_score_df["token"].tolist())
    if actual_counts == expected_counts:
        return

    missing = sorted((expected_counts - actual_counts).elements())
    unexpected = sorted((actual_counts - expected_counts).elements())
    duplicates = {token: count for token, count in sorted(actual_counts.items()) if count > 1}
    raise RuntimeError(
        "NavHard scoring token mismatch before aggregation: "
        f"missing={missing}, unexpected={unexpected}, duplicates={duplicates}."
    )


def _positive_float_or_none(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"", "none", "null"}:
        return None

    parsed_value = float(value)
    if parsed_value <= 0:
        return None
    return parsed_value


def _positive_int_or_none(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {"", "none", "null"}:
        return None

    parsed_value = int(value)
    if parsed_value <= 0:
        return None
    return parsed_value


def _task_gpu_value(value: float | None) -> int | float | None:
    if value is None:
        return None
    return int(value) if value.is_integer() else value


def _balance_log_data_points(
    data_points: List[Dict[str, Union[str, int, List[str], DictConfig]]],
    num_shards: int,
) -> List[List[Dict[str, Union[str, int, List[str], DictConfig]]]]:
    """Balance complete-log work items by token count without splitting a log."""
    shards: List[List[Dict[str, Union[str, int, List[str], DictConfig]]]] = [[] for _ in range(num_shards)]
    shard_loads = [0] * num_shards

    def score_token_count(
        data_point: Dict[str, Union[str, int, List[str], DictConfig]],
    ) -> int:
        return int(data_point.get("score_token_count", len(data_point["tokens"])))

    sorted_data_points = sorted(data_points, key=lambda item: (-score_token_count(item), item["log_file"]))
    for data_point in sorted_data_points:
        shard_index = min(range(num_shards), key=lambda index: (shard_loads[index], index))
        shards[shard_index].append(data_point)
        shard_loads[shard_index] += score_token_count(data_point)

    return [shard for shard in shards if shard]


def run_pdm_score_with_worker(
    worker: WorkerPool,
    cfg: DictConfig,
    data_points: List[Dict[str, Union[str, int, List[str], DictConfig]]],
) -> List[pd.DataFrame]:
    """Dispatch complete-log NavHard work items across scoring workers."""
    if not data_points:
        return []

    OmegaConf.resolve(cfg)

    requested_gpus_per_worker = _positive_float_or_none(cfg.get("num_gpus_per_worker", None))
    requested_score_workers = _positive_int_or_none(cfg.get("num_score_workers", None))
    total_gpus = worker.config.number_of_nodes * worker.config.number_of_gpus_per_node
    task_num_gpus = None
    num_shards = requested_score_workers

    if requested_gpus_per_worker is not None:
        if total_gpus <= 0:
            raise RuntimeError(
                f"num_gpus_per_worker={requested_gpus_per_worker} was requested, but the worker reports 0 GPUs."
            )
        task_num_gpus = _task_gpu_value(requested_gpus_per_worker)
        if num_shards is None:
            num_shards = max(1, int(total_gpus / requested_gpus_per_worker))
        logger.info(
            "NavHard scoring with GPU reservation: total_gpus=%s, num_gpus_per_worker=%s, score_shards=%s.",
            total_gpus,
            task_num_gpus,
            num_shards,
        )

    if num_shards is None:
        num_shards = worker.number_of_threads

    num_shards = min(max(1, num_shards), len(data_points))
    data_point_shards = _balance_log_data_points(data_points, num_shards)
    shard_loads = [
        sum(int(data_point.get("score_token_count", len(data_point["tokens"]))) for data_point in shard)
        for shard in data_point_shards
    ]
    logger.info(
        "Dispatching %s complete-log NavHard shard(s) with token loads %s.",
        len(data_point_shards),
        shard_loads,
    )

    score_rows = worker.map(Task(fn=run_pdm_score, num_gpus=task_num_gpus), data_point_shards)
    return [score_row for shard_rows in score_rows for score_row in shard_rows]


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running PDMS evaluation.
    :param cfg: omegaconf dictionary
    """

    build_logger(cfg)
    worker = build_worker(cfg)

    # Extract scenes based on scene-loader to know which tokens to distribute across workers
    # TODO: infer the tokens per log from metadata, to not have to load metric cache and scenes here
    scene_loader = SceneLoader(
        synthetic_sensor_path=None,
        original_sensor_path=None,
        data_path=Path(cfg.navsim_log_path),
        synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    metric_cache_tokens = set(metric_cache_loader.tokens)
    tokens_to_evaluate_stage_one = sorted(set(scene_loader.tokens_stage_one))
    reactive_tokens_stage_two = scene_loader.reactive_tokens_stage_two or []
    tokens_to_evaluate_stage_two = sorted(set(reactive_tokens_stage_two))
    tokens_to_evaluate = tokens_to_evaluate_stage_one + tokens_to_evaluate_stage_two
    expected_scene_tokens = set(tokens_to_evaluate)
    num_missing_metric_cache_tokens = len(expected_scene_tokens - metric_cache_tokens)
    num_unused_metric_cache_tokens = len(set(metric_cache_loader.tokens) - set(scene_loader.tokens))
    if not tokens_to_evaluate:
        raise RuntimeError("The configured NavHard split contains no Stage 1 or reactive Stage 2 tokens.")
    if num_missing_metric_cache_tokens > 0:
        raise RuntimeError(
            f"Missing metric cache for {num_missing_metric_cache_tokens} NavHard token(s). "
            "Rebuild the metric cache with the same train_test_split settings used for scoring."
        )
    if num_unused_metric_cache_tokens > 0:
        logger.warning(f"Unused metric cache for {num_unused_metric_cache_tokens} tokens. Skipping these tokens.")
    logger.info(
        "Starting NavHard scoring of %s scenarios: stage_one=%s, stage_two=%s.",
        len(tokens_to_evaluate),
        len(tokens_to_evaluate_stage_one),
        len(tokens_to_evaluate_stage_two),
    )

    tokens_to_evaluate_set = set(tokens_to_evaluate)
    data_points = []
    for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items():
        score_token_count = len(tokens_to_evaluate_set & set(tokens_list))
        if score_token_count == 0:
            continue
        data_points.append(
            {
                "cfg": cfg,
                "log_file": log_file,
                "tokens": tokens_list,
                "score_token_count": score_token_count,
            }
        )

    score_rows: List[pd.DataFrame] = run_pdm_score_with_worker(worker, cfg, data_points)

    pdm_score_df = pd.concat(score_rows)
    _validate_scored_tokens(pdm_score_df, tokens_to_evaluate)

    num_mappings = 0
    try:
        raw_mapping = cfg.train_test_split.reactive_all_mapping
        all_mappings: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}

        for orig_token, prev_token, two_stage_pairs in raw_mapping:
            if prev_token in set(scene_loader.tokens) or orig_token in set(scene_loader.tokens):
                all_mappings[(orig_token, prev_token)] = [tuple(pair) for pair in two_stage_pairs]
        num_mappings = len(all_mappings)

        pdm_score_df = create_scene_aggregators(
            all_mappings, pdm_score_df, instantiate(cfg.simulator.proposal_sampling)
        )
        pdm_score_df = compute_final_scores(pdm_score_df)
        pseudo_closed_loop_valid = True

    except Exception:
        logger.warning("----------- Failed to calculate pseudo closed-loop weights or comfort:")
        traceback.print_exc()
        pdm_score_df["weight"] = 1.0
        pseudo_closed_loop_valid = False

    num_sucessful_scenarios = pdm_score_df["valid"].sum()
    num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
    if num_failed_scenarios > 0:
        failed_tokens = pdm_score_df[~pdm_score_df["valid"]]["token"].to_list()
    else:
        failed_tokens = []

    score_cols = [
        c
        for c in pdm_score_df.columns
        if (
            (any(score.name in c for score in fields(PDMResults)) or c == "two_frame_extended_comfort" or c == "score")
            and c != "pdm_score"
        )
    ]

    pcl_group_score, pcl_stage1_score, pcl_stage2_score = calculate_individual_mapping_scores(
        pdm_score_df[score_cols + ["token", "weight"]], all_mappings
    )

    for col in score_cols:
        stage_one_mask = pdm_score_df["frame_type"] == SceneFrameType.ORIGINAL
        stage_two_mask = pdm_score_df["frame_type"] == SceneFrameType.SYNTHETIC

        pdm_score_df.loc[stage_one_mask, f"{col}_stage_one"] = pdm_score_df.loc[stage_one_mask, col]
        pdm_score_df.loc[stage_two_mask, f"{col}_stage_two"] = pdm_score_df.loc[stage_two_mask, col]

    pdm_score_df.drop(columns=score_cols, inplace=True)
    pdm_score_df["score"] = pdm_score_df["score_stage_one"].combine_first(pdm_score_df["score_stage_two"])
    pdm_score_df.drop(columns=["score_stage_one", "score_stage_two"], inplace=True)

    stage1_cols = [f"{col}_stage_one" for col in score_cols if col != "score"]
    stage2_cols = [f"{col}_stage_two" for col in score_cols if col != "score"]
    score_cols = stage1_cols + stage2_cols + ["score"]

    pdm_score_df = pdm_score_df[["token", "valid"] + score_cols]

    summary_rows = []

    stage1_row = pd.Series(index=pdm_score_df.columns, dtype=object)
    stage1_row["token"] = "extended_pdm_score_stage_one"
    stage1_row["valid"] = pseudo_closed_loop_valid
    stage1_row["score"] = pcl_stage1_score.get("score", np.nan)
    for col in pcl_stage1_score.index:
        if col not in ["token", "valid", "score"]:
            stage1_row[f"{col}_stage_one"] = pcl_stage1_score[col]
    summary_rows.append(stage1_row)

    stage2_row = pd.Series(index=pdm_score_df.columns, dtype=object)
    stage2_row["token"] = "extended_pdm_score_stage_two"
    stage2_row["valid"] = pseudo_closed_loop_valid
    stage2_row["score"] = pcl_stage2_score.get("score", np.nan)
    for col in pcl_stage2_score.index:
        if col not in ["token", "valid", "score"]:
            stage2_row[f"{col}_stage_two"] = pcl_stage2_score[col]
    summary_rows.append(stage2_row)

    combined_row = pd.Series(index=pdm_score_df.columns, dtype=object)
    combined_row["token"] = "extended_pdm_score_combined"
    combined_row["valid"] = pseudo_closed_loop_valid
    combined_row["score"] = pcl_group_score["score"]

    for col in pcl_stage1_score.index:
        if col not in ["token", "valid", "score"]:
            combined_row[f"{col}_stage_one"] = pcl_stage1_score[col]

    for col in pcl_stage2_score.index:
        if col not in ["token", "valid", "score"]:
            combined_row[f"{col}_stage_two"] = pcl_stage2_score[col]
    summary_rows.append(combined_row)

    pdm_score_df = pd.concat([pdm_score_df, pd.DataFrame(summary_rows)], ignore_index=True)

    save_path = Path(cfg.output_dir)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    pdm_score_df.to_csv(save_path / f"{timestamp}.csv")

    logger.info(
        f"""
        Finished running evaluation.
            Number of successful scenarios: {num_sucessful_scenarios}.
            Number of failed scenarios: {num_failed_scenarios}.
            Number of pseudo-closed-loop mappings: {num_mappings}.
            Final extended pdm score of valid results: {pdm_score_df[pdm_score_df["token"] == "extended_pdm_score_combined"]["score"].iloc[0]}.
            Results are stored in: {save_path / f"{timestamp}.csv"}.
        """
    )

    logger.info(
        "NavHard metric breakdown for experiment %s (stage-one / stage-two / combined):\n%s",
        cfg.experiment_name,
        pdm_score_df.iloc[-3:].T.to_string(),
    )
    if num_failed_scenarios > 0:
        logger.info(
            f"""
            List of failed tokens:
            {failed_tokens}
            """
        )


if __name__ == "__main__":
    main()
