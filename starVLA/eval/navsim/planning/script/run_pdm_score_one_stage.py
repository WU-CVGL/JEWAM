import logging
import os
import traceback
import uuid
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Union

import hydra
import numpy as np
import pandas as pd
from hydra.utils import instantiate
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.utils.multithreading.worker_pool import Task, WorkerPool
from nuplan.planning.utils.multithreading.worker_utils import chunk_list
from omegaconf import DictConfig, OmegaConf

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import PDMResults, SensorConfig
from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.common.enums import SceneFrameType
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.scoring.scene_aggregator import (
    SceneAggregator,
)
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
    PDMSimulator,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    WeightedMetricIndex,
)
from navsim.traffic_agents_policies.abstract_traffic_agents_policy import (
    AbstractTrafficAgentsPolicy,
)

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"


def _positive_int(value: object, name: str) -> int:
    parsed_value = int(value)
    if parsed_value < 1:
        raise ValueError(f"{name} must be >= 1, got {parsed_value}.")
    return parsed_value


def _chunk_by_size(items: List[str], batch_size: int) -> List[List[str]]:
    return [
        items[index : index + batch_size] for index in range(0, len(items), batch_size)
    ]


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
    absolute_endpoint = relative_to_absolute_poses(
        metric_cache.ego_state.rear_axle, [end_pose]
    )[0]
    score_row["endpoint_x"] = absolute_endpoint.x
    score_row["endpoint_y"] = absolute_endpoint.y
    score_row["start_point_x"] = metric_cache.ego_state.rear_axle.x
    score_row["start_point_y"] = metric_cache.ego_state.rear_axle.y
    score_row["ego_simulated_states"] = [
        ego_simulated_states
    ]  # used for two-frames extended comfort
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
            scene = scene_loader.get_scene_from_token(token)
            trajectory = agent.compute_trajectory(agent_input, scene)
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
        logger.warning(f"----------- Agent failed for token {token}:")
        traceback.print_exc()
        return _failed_score_row(token)


def run_pdm_score(
    args: List[Dict[str, Union[str, List[str], DictConfig]]],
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

    if cfg.traffic_agents == "non_reactive":
        traffic_agents_policy: AbstractTrafficAgentsPolicy = instantiate(
            cfg.traffic_agents_policy.non_reactive, simulator.proposal_sampling
        )
    elif cfg.traffic_agents == "reactive":
        traffic_agents_policy: AbstractTrafficAgentsPolicy = instantiate(
            cfg.traffic_agents_policy.reactive, simulator.proposal_sampling
        )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        original_sensor_path=Path(cfg.original_sensor_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    tokens_to_evaluate = list(
        set(scene_loader.tokens) & set(metric_cache_loader.tokens)
    )
    agent_batch_size = _positive_int(cfg.get("agent_batch_size", 1), "agent_batch_size")
    batched_agent_inference = (
        agent_batch_size > 1
        and not agent.requires_scene
        and callable(getattr(agent, "compute_trajectories", None))
    )
    logger.info(
        "Worker agent_batch_size=%s, batched_agent_inference=%s.",
        agent_batch_size,
        batched_agent_inference,
    )

    pdm_results: List[pd.DataFrame] = []
    for batch_start, token_batch in enumerate(
        _chunk_by_size(tokens_to_evaluate, agent_batch_size)
    ):
        batch_index_start = (batch_start * agent_batch_size) + 1
        batch_index_end = batch_index_start + len(token_batch) - 1
        logger.info(
            f"Processing scenarios {batch_index_start}-{batch_index_end} / {len(tokens_to_evaluate)} "
            f"in thread_id={thread_id}, node_id={node_id}"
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
                metric_cache = metric_cache_loader.get_from_token(token)
                agent_input = scene_loader.get_agent_input_from_token(token)
                batch_metric_caches.append(metric_cache)
                batch_agent_inputs.append(agent_input)
                batch_tokens.append(token)
            except Exception:
                logger.warning(
                    f"----------- Agent input loading failed for token {token}:"
                )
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
                "----------- Batched agent inference failed for tokens %s; falling back to single-token inference.",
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

        for token, metric_cache, trajectory in zip(
            batch_tokens, batch_metric_caches, trajectories
        ):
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
                logger.warning(f"----------- PDM scoring failed for token {token}:")
                traceback.print_exc()
                pdm_results.append(_failed_score_row(token))
    return pdm_results


def infer_start_adjacent_mapping(
    score_df: pd.DataFrame, time_gap_threshold: float = 0.55
) -> Dict[str, str]:
    """
    Infers an adjacent mapping from the score_df DataFrame by start time.
    Each current-token is mapped to its previous-token if they are adjacent.
    Used to create the two-frame extended comfort score (reversed direction).

    :param score_df: DataFrame containing at least 'token', 'log_name', 'start_time'.
    :param time_gap_threshold: Maximum allowed gap (in seconds) between two frames to
                               consider them "adjacent".
    :return: Dictionary mapping each current-token to one previous-token.
    """
    adjacent_mapping: Dict[str, str] = {}

    for log_name, group_df in score_df[
        score_df["frame_type"] == SceneFrameType.ORIGINAL
    ].groupby("log_name"):
        group_df = group_df.sort_values(by="start_time").reset_index(drop=True)

        for i in range(1, len(group_df)):
            prev_row = group_df.iloc[i - 1]
            current_row = group_df.iloc[i]

            prev_token = prev_row["token"]
            current_token = current_row["token"]
            time_diff = current_row["start_time"] - prev_row["start_time"]

            if abs(time_diff) <= time_gap_threshold:
                adjacent_mapping[current_token] = prev_token

    return adjacent_mapping


def build_adjacent_preflight_df(
    metric_cache_loader: MetricCacheLoader,
    tokens: List[str],
    scene_loader: SceneLoader | None = None,
) -> pd.DataFrame:
    """
    Build the minimal score-like table needed to verify one-stage adjacent-frame aggregation.
    This avoids running the agent when the scene split and metric cache cannot form adjacent pairs.
    """
    rows = []
    token_set = set(tokens)
    loaded_from_scenes = set()

    if scene_loader is not None:
        for token, frame_list in scene_loader.scene_frames_dicts.items():
            if token not in token_set:
                continue

            current_frame = next(
                (frame for frame in frame_list if frame["token"] == token), None
            )
            if current_frame is None:
                continue

            rows.append(
                {
                    "token": token,
                    "log_name": current_frame["log_name"],
                    "frame_type": SceneFrameType.ORIGINAL,
                    "start_time": current_frame["timestamp"] / 1e6,
                }
            )
            loaded_from_scenes.add(token)

    fallback_tokens = sorted(token_set - loaded_from_scenes)
    if fallback_tokens:
        logger.info(
            "Adjacent preflight falling back to loading %s metric cache file(s).",
            len(fallback_tokens),
        )

    for token in fallback_tokens:
        metric_cache = metric_cache_loader.get_from_token(token)
        rows.append(
            {
                "token": token,
                "log_name": metric_cache.log_name,
                "frame_type": metric_cache.scene_type,
                "start_time": metric_cache.timepoint.time_s,
            }
        )
    logger.info(
        "Built adjacent preflight table for %s token(s) from scene metadata and %s metric-cache fallback token(s).",
        len(rows),
        len(fallback_tokens),
    )
    return pd.DataFrame(rows)


def compute_final_scores(pdm_score_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute final scores for each row in pdm_score_df after updating
    the weighted metrics with two-frame extended comfort.

    If 'two_frame_extended_comfort' is NaN for a row, the corresponding
    metric and its weight are set to zero, effectively ignoring it
    during normalization.

    :param pdm_score_df: DataFrame containing PDM scores and metrics.
    :return: A new DataFrame with the computed final scores.
    """
    df = pdm_score_df.copy()

    two_frame_scores = df["two_frame_extended_comfort"].to_numpy()  # shape: (N, )
    weighted_metrics = np.stack(df["weighted_metrics"].to_numpy())  # shape: (N, M)
    weighted_metrics_array = np.stack(
        df["weighted_metrics_array"].to_numpy()
    )  # shape: (N, M)

    mask = np.isnan(two_frame_scores)
    two_frame_idx = WeightedMetricIndex.TWO_FRAME_EXTENDED_COMFORT

    weighted_metrics[mask, two_frame_idx] = 0.0
    weighted_metrics_array[mask, two_frame_idx] = 0.0

    non_mask = ~mask
    weighted_metrics[non_mask, two_frame_idx] = two_frame_scores[non_mask]

    weighted_sum = (weighted_metrics * weighted_metrics_array).sum(axis=1)
    total_weight = weighted_metrics_array.sum(axis=1)
    total_weight[total_weight == 0.0] = np.nan
    weighted_metric_scores = weighted_sum / total_weight

    df["score"] = df["multiplicative_metrics_prod"].to_numpy() * weighted_metric_scores
    df.drop(
        columns=[
            "weighted_metrics",
            "weighted_metrics_array",
            "multiplicative_metrics_prod",
        ],
        inplace=True,
    )

    return df


def create_scene_aggregators(
    all_mappings: Dict[str, str],
    full_score_df: pd.DataFrame,
    proposal_sampling: TrajectorySampling,
) -> pd.DataFrame:

    full_score_df["two_frame_extended_comfort"] = np.nan
    full_score_df = full_score_df.set_index("token")

    if not all_mappings:
        raise RuntimeError(
            "No adjacent original frame pairs were found for one-stage scoring. "
            "Use `train_test_split.scene_filter.frame_interval=1` and rebuild the metric cache with the same "
            "scene_filter/MAX_SCENES settings used for scoring."
        )

    all_updates = []

    for now_frame, previous_frame in all_mappings.items():
        aggregator = SceneAggregator(
            now_frame=now_frame,
            previous_frame=previous_frame,
            score_df=full_score_df,
            proposal_sampling=proposal_sampling,
        )
        updated_rows = aggregator.aggregate_scores(one_stage_only=True)

        all_updates.append(updated_rows)

    all_updates_df = pd.concat(all_updates, ignore_index=True).set_index("token")
    full_score_df.update(all_updates_df)
    full_score_df.reset_index(inplace=True)
    full_score_df = full_score_df.drop(columns=["ego_simulated_states"])

    return full_score_df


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


def run_pdm_score_with_worker(
    worker: WorkerPool,
    cfg: DictConfig,
    data_points: List[Dict[str, Union[str, List[str], DictConfig]]],
) -> List[pd.DataFrame]:
    """
    Dispatch PDM scoring. When GPUs are reserved, shard work by visible GPU count instead of CPU count.
    """
    if not data_points:
        return []

    # Hydra-specific resolvers (for example ``now`` in ``output_dir``) are
    # registered in the driver process but are not guaranteed to exist in Ray
    # workers. Resolve the shared config before it crosses that process boundary.
    OmegaConf.resolve(cfg)

    requested_gpus_per_worker = _positive_float_or_none(
        cfg.get("num_gpus_per_worker", None)
    )
    requested_score_workers = _positive_int_or_none(cfg.get("num_score_workers", None))
    total_gpus = worker.config.number_of_nodes * worker.config.number_of_gpus_per_node
    task_num_gpus = None
    num_shards = requested_score_workers

    if requested_gpus_per_worker is not None:
        if total_gpus > 0:
            task_num_gpus = _task_gpu_value(requested_gpus_per_worker)
            if num_shards is None:
                num_shards = max(1, int(total_gpus / requested_gpus_per_worker))
            logger.info(
                "Scoring with GPU reservation: total_gpus=%s, num_gpus_per_worker=%s, score_shards=%s.",
                total_gpus,
                task_num_gpus,
                num_shards,
            )
        else:
            logger.warning(
                "num_gpus_per_worker=%s was requested, but the worker reports 0 visible GPUs. "
                "Scoring will run without explicit GPU reservation.",
                requested_gpus_per_worker,
            )

    if num_shards is None:
        num_shards = worker.number_of_threads

    num_shards = min(max(1, num_shards), len(data_points))
    data_point_chunks = chunk_list(data_points, num_shards)
    logger.info(
        "Dispatching %s scoring shard(s) for %s token(s).",
        len(data_point_chunks),
        len(data_points),
    )

    score_rows = worker.map(
        Task(fn=run_pdm_score, num_gpus=task_num_gpus), data_point_chunks
    )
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
        original_sensor_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    tokens_to_evaluate = sorted(
        set(scene_loader.tokens) & set(metric_cache_loader.tokens)
    )
    num_missing_metric_cache_tokens = len(
        set(scene_loader.tokens) - set(metric_cache_loader.tokens)
    )
    num_unused_metric_cache_tokens = len(
        set(metric_cache_loader.tokens) - set(scene_loader.tokens)
    )
    if num_missing_metric_cache_tokens > 0:
        logger.warning(
            f"Missing metric cache for {num_missing_metric_cache_tokens} tokens. Skipping these tokens."
        )
    if num_unused_metric_cache_tokens > 0:
        logger.warning(
            f"Unused metric cache for {num_unused_metric_cache_tokens} tokens. Skipping these tokens."
        )
    logger.info(f"Starting pdm scoring of {len(tokens_to_evaluate)} scenarios...")

    if not tokens_to_evaluate:
        raise RuntimeError(
            "No overlapping NAVSIM tokens between the scene split and metric cache. "
            "Rebuild the metric cache with the same `train_test_split.scene_filter` settings used for scoring."
        )

    adjacent_preflight_df = build_adjacent_preflight_df(
        metric_cache_loader, tokens_to_evaluate, scene_loader
    )
    start_adjacent_mapping = infer_start_adjacent_mapping(adjacent_preflight_df)
    if not start_adjacent_mapping:
        raise RuntimeError(
            "No adjacent original frame pairs were found before agent evaluation. "
            f"scene_tokens={len(scene_loader.tokens)}, cache_tokens={len(metric_cache_loader.tokens)}, "
            f"overlap_tokens={len(tokens_to_evaluate)}, missing_cache_tokens={num_missing_metric_cache_tokens}, "
            f"unused_cache_tokens={num_unused_metric_cache_tokens}. "
            "For one-stage NAVSIM, use `FRAME_INTERVAL=1` and rebuild or isolate the metric cache, for example "
            "`FRAME_INTERVAL=1 FORCE_METRIC_CACHE=1 METRIC_CACHE_PATH=.../metric_cache_mini_fi1_max100`."
        )

    tokens_to_evaluate_set = set(tokens_to_evaluate)
    data_points = [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": [token],
        }
        for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items()
        for token in tokens_list
        if token in tokens_to_evaluate_set
    ]
    score_rows: List[pd.DataFrame] = run_pdm_score_with_worker(worker, cfg, data_points)

    pdm_score_df = pd.concat(score_rows)

    pdm_score_df = create_scene_aggregators(
        start_adjacent_mapping,
        pdm_score_df,
        instantiate(cfg.simulator.proposal_sampling),
    )
    pdm_score_df = compute_final_scores(pdm_score_df)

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
            (
                any(score.name in c for score in fields(PDMResults))
                or c == "two_frame_extended_comfort"
                or c == "score"
            )
            and c != "pdm_score"
        )
    ]

    # Calculate average score
    average_row = pdm_score_df[score_cols].mean(skipna=True)
    average_row["token"] = "average_all_frames"
    average_row["valid"] = pdm_score_df["valid"].all()

    # append average and pseudo closed loop scores
    pdm_score_df = pdm_score_df[["token", "valid"] + score_cols]
    pdm_score_df.loc[len(pdm_score_df)] = average_row

    save_path = Path(cfg.output_dir)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    result_csv_path = save_path / f"{timestamp}.csv"
    pdm_score_df.to_csv(result_csv_path)

    average_metrics = average_row[score_cols]
    average_metric_lines = "\n".join(
        f"    {metric_name}: {metric_value:.6f}"
        for metric_name, metric_value in average_metrics.items()
    )
    summary_message = (
        "Finished running one-stage NAVSIM evaluation.\n"
        f"  Number of successful scenarios: {num_sucessful_scenarios}.\n"
        f"  Number of failed scenarios: {num_failed_scenarios}.\n"
        f"  Final average score: {average_row['score']:.6f}.\n"
        f"  Results are stored in: {result_csv_path}.\n"
        "  Average metrics:\n"
        f"{average_metric_lines}"
    )

    logger.info(summary_message)
    print(summary_message, flush=True)

    if cfg.verbose:
        logger.info(f"""
            Detailed results:
            {pdm_score_df.iloc[-3:].T}
            """)
    if num_failed_scenarios > 0:
        logger.info(f"""
            List of failed tokens:
            {failed_tokens}
            """)


if __name__ == "__main__":
    main()
