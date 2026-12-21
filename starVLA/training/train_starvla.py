"""Distributed JEWAM training with optional NAVSIM validation."""
import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import gather_object, set_seed
from omegaconf import OmegaConf

from starVLA.dataloader import build_dataloader
from starVLA.model.framework import build_framework, prepare_config_for_from_pretrained
from starVLA.training.trainer_utils.trainer_tools import init_logging, setup_optimizer_and_scheduler

logger = logging.getLogger(__name__)


class NavsimValidation:
    def __init__(self, cfg, accelerator):
        self.config = cfg
        self.accelerator = accelerator
        loader = build_dataloader(cfg.datasets.val_data, cfg.output_dir)
        self.loader = accelerator.prepare_data_loader(loader, device_placement=False)

    @torch.no_grad()
    def evaluate(self, model, step):
        self.completed_steps = step
        state = self._build_navsim_eval_state()
        model.eval()
        rows = []
        for examples in self.loader:
            with self.accelerator.autocast():
                out = model.history_rollout_eval(
                    examples, context_frames=state["context_frames"],
                    future_steps=state["future_steps"],
                )
            rows.extend(self._score_navsim_eval_batch(examples, out, state))
        model.train()
        rows = gather_object(rows)
        metrics = {}
        if self.accelerator.is_main_process:
            metrics, path = self._finalize_navsim_eval_scores(rows)
            self._write_navsim_eval_metrics(metrics, path)
        self.accelerator.wait_for_everyone()
        return metrics

    def _build_navsim_eval_state(self) -> dict[str, Any]:
        """Build NAVSIM PDM scorer objects for the current validation pass."""
        from starVLA.dataloader.navsim_vjepa_eval_dataset import (
            ensure_navsim_import_path,
        )

        ensure_navsim_import_path()

        from navsim.common.dataclasses import Trajectory
        from navsim.planning.script.run_pdm_score_one_stage import (
            _failed_score_row,
            _score_trajectory,
        )
        from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
            PDMScorer,
            PDMScorerConfig,
        )
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
            PDMSimulator,
        )
        from navsim.traffic_agents_policies.log_replay_traffic_agents import (
            LogReplayTrafficAgents,
        )
        from nuplan.planning.simulation.trajectory.trajectory_sampling import (
            TrajectorySampling,
        )

        val_data_cfg = self.config.datasets.get("val_data", {})
        context_frames = int(val_data_cfg.get("context_frames", 4))
        trajectory_time_horizon = float(
            val_data_cfg.get("trajectory_time_horizon", 4.0)
        )
        trajectory_interval_length = float(
            val_data_cfg.get("trajectory_interval_length", 0.5)
        )
        trajectory_sampling = TrajectorySampling(
            time_horizon=trajectory_time_horizon,
            interval_length=trajectory_interval_length,
        )
        future_steps = int(
            val_data_cfg.get("future_steps", trajectory_sampling.num_poses)
        )
        if future_steps != int(trajectory_sampling.num_poses):
            raise ValueError(
                "NAVSIM validation `future_steps` must match trajectory_sampling.num_poses: "
                f"{future_steps} != {trajectory_sampling.num_poses}."
            )

        proposal_sampling = TrajectorySampling(
            num_poses=int(val_data_cfg.get("proposal_num_poses", 40)),
            interval_length=float(val_data_cfg.get("proposal_interval_length", 0.1)),
        )
        simulator = PDMSimulator(proposal_sampling=proposal_sampling)
        scorer = PDMScorer(
            proposal_sampling=proposal_sampling,
            config=PDMScorerConfig(human_penalty_filter=True),
        )
        traffic_agents_policy = LogReplayTrafficAgents(proposal_sampling)

        return {
            "context_frames": context_frames,
            "future_steps": future_steps,
            "trajectory_sampling": trajectory_sampling,
            "proposal_sampling": proposal_sampling,
            "simulator": simulator,
            "scorer": scorer,
            "traffic_agents_policy": traffic_agents_policy,
            "trajectory_cls": Trajectory,
            "score_trajectory_fn": _score_trajectory,
            "failed_score_row_fn": _failed_score_row,
        }

    def _score_navsim_eval_batch(
        self,
        examples: list[dict[str, Any]],
        output_dict: dict[str, Any],
        navsim_eval_state: dict[str, Any],
    ) -> list[Any]:
        import traceback

        poses = (
            output_dict["predicted_navsim_poses"]
            .detach()
            .cpu()
            .float()
            .numpy()
            .astype(np.float32)
        )
        if poses.shape[0] != len(examples):
            raise RuntimeError(
                f"NAVSIM validation got {poses.shape[0]} predicted trajectories for {len(examples)} examples."
            )

        score_rows = []
        trajectory_cls = navsim_eval_state["trajectory_cls"]
        for index, example in enumerate(examples):
            token = str(example["navsim_token"])
            try:
                trajectory = trajectory_cls(
                    poses[index],
                    navsim_eval_state["trajectory_sampling"],
                )
                score_rows.append(
                    navsim_eval_state["score_trajectory_fn"](
                        token,
                        example["navsim_metric_cache"],
                        trajectory,
                        navsim_eval_state["simulator"],
                        navsim_eval_state["scorer"],
                        navsim_eval_state["traffic_agents_policy"],
                    )
                )
            except Exception:
                logger.warning(
                    f"----------- NAVSIM validation failed for token {token}:"
                )
                traceback.print_exc()
                score_rows.append(navsim_eval_state["failed_score_row_fn"](token))

        return score_rows

    @staticmethod
    def _dedupe_navsim_score_df(score_df: Any) -> Any:
        """Restore one row per NAVSIM token after distributed eval padding/gathering."""
        import pandas as pd

        if "token" not in score_df:
            return score_df.reset_index(drop=True)

        deduped_rows = []
        for _, token_group in score_df.groupby("token", sort=False):
            if "valid" in token_group:
                valid_mask = token_group["valid"].fillna(False).astype(bool)
                if valid_mask.any():
                    deduped_rows.append(token_group[valid_mask].iloc[[0]])
                    continue
            deduped_rows.append(token_group.iloc[[0]])

        return pd.concat(deduped_rows, ignore_index=True)

    def _finalize_navsim_eval_scores(
        self, score_rows: list[Any]
    ) -> tuple[dict[str, float], Path | None]:
        import pandas as pd
        from dataclasses import fields

        from starVLA.dataloader.navsim_vjepa_eval_dataset import (
            ensure_navsim_import_path,
        )

        ensure_navsim_import_path()

        from navsim.common.dataclasses import PDMResults
        from navsim.planning.script.run_pdm_score_one_stage import (
            compute_final_scores,
            create_scene_aggregators,
            infer_start_adjacent_mapping,
        )
        from nuplan.planning.simulation.trajectory.trajectory_sampling import (
            TrajectorySampling,
        )

        raw_score_df = pd.concat(score_rows, ignore_index=True)
        num_gathered_rows = len(raw_score_df)
        raw_score_df = self._dedupe_navsim_score_df(raw_score_df)
        if len(raw_score_df) != num_gathered_rows:
            logger.info(
                "Deduplicated NAVSIM validation score rows from %s gathered rows to %s unique token rows.",
                num_gathered_rows,
                len(raw_score_df),
            )
        eval_dir = Path(self.config.output_dir) / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)

        valid_rate = (
            float(raw_score_df["valid"].mean()) if "valid" in raw_score_df else 0.0
        )
        metrics: dict[str, float] = {
            "val/navsim_num_scenes": float(len(raw_score_df)),
            "val/navsim_valid_rate": valid_rate,
        }
        result_csv_path: Path | None = None

        try:
            adjacent_mapping = infer_start_adjacent_mapping(raw_score_df)
            if not adjacent_mapping:
                logger.warning(
                    "NAVSIM validation could not compute final score because no adjacent "
                    "original frame pairs were found."
                )
                raw_csv_path = eval_dir / f"navsim_step_{self.completed_steps}_raw.csv"
                raw_score_df.to_csv(raw_csv_path)
                return metrics, raw_csv_path

            val_data_cfg = self.config.datasets.get("val_data", {})
            proposal_sampling = TrajectorySampling(
                num_poses=int(val_data_cfg.get("proposal_num_poses", 40)),
                interval_length=float(
                    val_data_cfg.get("proposal_interval_length", 0.1)
                ),
            )
            pdm_score_df = create_scene_aggregators(
                adjacent_mapping,
                raw_score_df,
                proposal_sampling,
            )
            pdm_score_df = compute_final_scores(pdm_score_df)
        except Exception:
            logger.exception("NAVSIM validation final score aggregation failed.")
            raw_csv_path = eval_dir / f"navsim_step_{self.completed_steps}_raw.csv"
            raw_score_df.to_csv(raw_csv_path)
            return metrics, raw_csv_path

        score_cols = [
            column
            for column in pdm_score_df.columns
            if (
                (
                    any(score.name in column for score in fields(PDMResults))
                    or column == "two_frame_extended_comfort"
                    or column == "score"
                )
                and column != "pdm_score"
            )
        ]
        for column in score_cols:
            column_mean = pd.to_numeric(pdm_score_df[column], errors="coerce").mean(
                skipna=True
            )
            if not pd.isna(column_mean):
                metrics[f"val/navsim_{column}"] = float(column_mean)
        if "val/navsim_score" in metrics:
            metrics["val/navsim_pdsm"] = metrics["val/navsim_score"]

        result_csv_path = eval_dir / f"navsim_step_{self.completed_steps}.csv"
        pdm_score_df.to_csv(result_csv_path)
        return metrics, result_csv_path

    def _write_navsim_eval_metrics(
        self, eval_metrics: dict[str, float], result_csv_path: Path | None
    ) -> None:
        eval_dir = Path(self.config.output_dir) / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": int(self.completed_steps),
            **{key: float(value) for key, value in eval_metrics.items()},
            "result_csv_path": (
                str(result_csv_path) if result_csv_path is not None else None
            ),
        }
        with (eval_dir / "navsim_metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")


def save_model(accelerator, model, path):
    # All ranks participate in gathering partitioned ZeRO-3 weights.
    state = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)
    accelerator.wait_for_everyone()


def main(cfg):
    trainer = cfg.trainer
    accelerator = Accelerator(gradient_accumulation_steps=trainer.gradient_accumulation_steps)
    set_seed(cfg.seed)
    out = Path(cfg.output_dir)
    backend = init_logging(cfg, accelerator.is_main_process)
    checkpoint = trainer.get("pretrained_checkpoint")
    if checkpoint:
        cfg = prepare_config_for_from_pretrained(cfg, checkpoint)
    model = build_framework(cfg)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state, strict=True)
        del state
    if accelerator.is_main_process:
        out.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, out / "config.full.yaml", resolve=True)
    loader = build_dataloader(cfg.datasets.vla_data)
    optimizer, scheduler = setup_optimizer_and_scheduler(model, cfg)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    validation = None
    if trainer.eval_interval and cfg.datasets.get("val_data"):
        validation = NavsimValidation(cfg, accelerator)

    step = epoch = 0
    model.train()
    while step < trainer.max_train_steps:
        loader.dataset.set_epoch(epoch)
        for examples in loader:
            with accelerator.accumulate(model):
                output = model(batch=examples, global_step=step)
                loss = output["action_loss"]
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), trainer.gradient_clipping)
                optimizer.step()
                optimizer.zero_grad()
                if not accelerator.sync_gradients or accelerator.optimizer_step_was_skipped:
                    continue
                scheduler.step()
                unwrapped = accelerator.unwrap_model(model)
                unwrapped.update_ema_teacher()
            step += 1
            metrics = {}
            if step % trainer.logging_frequency == 0:
                for key in ("action_loss", "action_l1_loss", "future_latent_loss"):
                    metrics[f"train/{key}"] = accelerator.reduce(output[key].detach(), "mean").item()
                for group in optimizer.param_groups:
                    metrics[f"lr/{group['name']}"] = group["lr"]
            del loss, output
            if validation and step % trainer.eval_interval == 0:
                metrics.update(validation.evaluate(unwrapped, step))
            if metrics and accelerator.is_main_process:
                logger.info("step %d %s", step, metrics)
                if backend:
                    backend.log(metrics, step=step)
            if trainer.save_interval and step % trainer.save_interval == 0:
                save_model(accelerator, model, out / "checkpoints" / f"steps_{step}_pytorch_model.pt")
            if step >= trainer.max_train_steps:
                break
        epoch += 1
    save_model(accelerator, model, out / "final_model/pytorch_model.pt")
    if backend:
        backend.finish()
    accelerator.end_training()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_yaml", required=True)
    parser.add_argument("overrides", nargs="*", help="OmegaConf key=value overrides")
    args = parser.parse_args()
    main(OmegaConf.merge(OmegaConf.load(args.config_yaml), OmegaConf.from_dotlist(args.overrides)))
