import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Union

import hydra
import numpy as np
import pandas as pd
from hydra.utils import instantiate
from nuplan.planning.script.builders.logging_builder import build_logger
from omegaconf import DictConfig, open_dict

from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import MetricCacheLoader, SceneLoader
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.planning.script.run_pdm_score_one_stage import run_pdm_score_with_worker
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
    ego_is_comfortable,
)

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"

PDMS_REQUIRED_COLUMNS = [
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "ego_progress",
]

PDMS_OUTPUT_COLUMNS = [
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "ego_progress",
    "comfort",
    "pdms_score",
    "score",
]

DIAGNOSTIC_COLUMNS = [
    "driving_direction_compliance",
    "traffic_light_compliance",
    "lane_keeping",
    "history_comfort",
]


def _disable_human_penalty_filter(cfg: DictConfig) -> None:
    """PDMS v1 should not use the EPDMS human false-positive filter."""
    if "scorer" not in cfg or "config" not in cfg.scorer:
        return

    current_value = cfg.scorer.config.get("human_penalty_filter", None)
    if current_value not in {False, None}:
        logger.info(
            "Overriding scorer.config.human_penalty_filter=%s to False for PDMS.",
            current_value,
        )

    with open_dict(cfg.scorer.config):
        cfg.scorer.config.human_penalty_filter = False


def _compute_comfort_from_states(states: object, interval_length: float) -> float:
    if not isinstance(states, np.ndarray):
        return np.nan

    if states.ndim != 2:
        return np.nan

    time_point_s = np.arange(states.shape[0], dtype=np.float64) * interval_length
    return float(ego_is_comfortable(states[None, ...], time_point_s).all(axis=-1)[0])


def compute_pdms_scores(
    pdm_score_df: pd.DataFrame, interval_length: float
) -> pd.DataFrame:
    """
    Recompute NAVSIM v1-style PDMS from the one-stage scorer sub-metrics.

    Formula:
        PDMS = NC * DAC * (5 * TTC + 5 * EP + 2 * C) / 12
    """
    missing_columns = [
        column for column in PDMS_REQUIRED_COLUMNS if column not in pdm_score_df.columns
    ]
    if missing_columns:
        raise KeyError(f"Missing required PDMS columns: {missing_columns}")

    df = pdm_score_df.copy()
    if "ego_simulated_states" in df.columns:
        df["comfort"] = df["ego_simulated_states"].apply(
            lambda states: _compute_comfort_from_states(states, interval_length)
        )
    else:
        df["comfort"] = np.nan

    weighted_score = (
        5.0 * df["time_to_collision_within_bound"]
        + 5.0 * df["ego_progress"]
        + 2.0 * df["comfort"]
    ) / 12.0
    df["pdms_score"] = (
        df["no_at_fault_collisions"] * df["drivable_area_compliance"] * weighted_score
    )
    df["score"] = df["pdms_score"]

    return df


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    build_logger(cfg)
    _disable_human_penalty_filter(cfg)
    worker = build_worker(cfg)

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
            "Missing metric cache for %s tokens. Skipping these tokens.",
            num_missing_metric_cache_tokens,
        )
    if num_unused_metric_cache_tokens > 0:
        logger.warning(
            "Unused metric cache for %s tokens. Skipping these tokens.",
            num_unused_metric_cache_tokens,
        )
    logger.info("Starting PDMS scoring of %s scenarios...", len(tokens_to_evaluate))

    if not tokens_to_evaluate:
        raise RuntimeError(
            "No overlapping NAVSIM tokens between the scene split and metric cache. "
            "Rebuild the metric cache with the same `train_test_split.scene_filter` settings used for scoring."
        )

    tokens_to_evaluate_set = set(tokens_to_evaluate)
    data_points: List[Dict[str, Union[str, List[str], DictConfig]]] = [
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
    pdm_score_df = pd.concat(score_rows, ignore_index=True)

    proposal_sampling = instantiate(cfg.simulator.proposal_sampling)
    pdms_score_df = compute_pdms_scores(pdm_score_df, proposal_sampling.interval_length)

    num_successful_scenarios = int(pdms_score_df["valid"].sum())
    num_failed_scenarios = len(pdms_score_df) - num_successful_scenarios
    failed_tokens = (
        pdms_score_df[~pdms_score_df["valid"]]["token"].to_list()
        if num_failed_scenarios > 0
        else []
    )

    score_cols = [
        column
        for column in PDMS_OUTPUT_COLUMNS + DIAGNOSTIC_COLUMNS
        if column in pdms_score_df.columns
    ]

    average_row = pdms_score_df[score_cols].mean(skipna=True)
    average_row["token"] = "average_all_frames"
    average_row["valid"] = pdms_score_df["valid"].all()

    pdms_score_df = pdms_score_df[["token", "valid"] + score_cols]
    pdms_score_df.loc[len(pdms_score_df)] = average_row

    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    result_csv_path = save_path / f"{timestamp}.csv"
    pdms_score_df.to_csv(result_csv_path)

    average_metrics = average_row[score_cols]
    average_metric_lines = "\n".join(
        f"    {metric_name}: {metric_value:.6f}"
        for metric_name, metric_value in average_metrics.items()
    )
    summary_message = (
        "Finished running one-stage NAVSIM PDMS evaluation.\n"
        f"  Number of successful scenarios: {num_successful_scenarios}.\n"
        f"  Number of failed scenarios: {num_failed_scenarios}.\n"
        f"  Final average PDMS score: {average_row['pdms_score']:.6f}.\n"
        f"  Results are stored in: {result_csv_path}.\n"
        "  Average metrics:\n"
        f"{average_metric_lines}"
    )

    logger.info(summary_message)
    print(summary_message, flush=True)

    if cfg.verbose:
        logger.info(
            """
            Detailed results:
            %s
            """,
            pdms_score_df.iloc[-3:].T,
        )
    if num_failed_scenarios > 0:
        logger.info(
            """
            List of failed tokens:
            %s
            """,
            failed_tokens,
        )


if __name__ == "__main__":
    main()
