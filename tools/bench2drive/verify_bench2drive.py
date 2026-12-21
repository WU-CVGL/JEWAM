"""Verify preprocessing using the JEWAM dataloader."""

import argparse
import json
from pathlib import Path

import numpy as np

from process_bench2drive import COMMAND_MAP, REFLECTION, convert_pose, write_json


def self_check():
    angle = np.pi / 2
    right_pose = np.eye(4)
    right_pose[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    right_pose[:3, 3] = [10, 20, 0]
    annotation = {
        "bounding_boxes": [{"class": "ego_vehicle", "world2ego":
                            (REFLECTION @ np.linalg.inv(right_pose) @ REFLECTION).tolist()}],
        "speed": 3, "acceleration": [2, -1, 9.8],
    }
    for raw, index in COMMAND_MAP.items():
        result = convert_pose(dict(annotation, command_near=raw), "synthetic", 15)
        np.testing.assert_allclose(result["ego_pose_matrix"], right_pose, atol=1e-12)
        assert result["vehicle_state"]["driving_command"] == [int(i == index) for i in range(7)]
        assert result["vehicle_state"]["ego_dynamic_state"] == [3, 0, 2, 1]
    try:
        convert_pose(dict(annotation, command_near=99), "synthetic", 15)
    except ValueError:
        pass
    else:
        raise AssertionError("Unexpected commands must fail")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    self_check()
    from starVLA.dataloader import vjepa_datasets as module

    summary = json.loads((args.output / "preprocess_summary.json").read_text())
    assert not summary["failures"]
    clips = {}
    report = {"self_check": "passed", "splits": {}}
    for split in ("train", "val"):
        rows = [json.loads(line) for line in (args.output / f"{split}_manifest.jsonl").read_text().splitlines()]
        clips[split] = {row["clip"] for row in rows}
        if not rows:
            continue
        dataset = module.VJepaProcessedSingleDataset(
            args.output, f"bench2drive_{split}", 12, sample_fps=2,
            dataset_type="b2d", image_size=(320, 240), use_index_cache=False,
            ego_state_coordinate_mode="current_frame", ego_state_reference_frame_index=3,
        )
        assert len(dataset) == len(rows) == summary[split]["windows"]
        by_id = {row["sample_id"]: row for row in rows}
        selected = {}
        for path in dataset.samples:
            row = by_id[path.name]
            selected.setdefault(row["clip"], path)
        checked = 0
        for path in selected.values():
            row = by_id[path.name]
            sample = dataset._load_sample_record(path)
            assert sample.usable_frame_count == 12 and sample.stride == 1
            assert dataset._max_start(sample) == 1
            poses = [dataset._load_pose(path / "pose" / f"frame_{i:06d}.json") for i in range(12)]
            assert [p["source_frame_index"] for p in poses] == row["source_indices"]
            assert {p["source_clip"] for p in poses} == {row["clip"]}
            matrices = np.asarray([p["ego_pose_matrix"] for p in poses])
            vectors = np.asarray([module._ego_pose_vector(p) for p in poses])
            _, relative = module._normalize_ego_poses_to_first_frame(vectors, matrices)
            current_relative = np.linalg.inv(relative[3]) @ relative
            expected = np.linalg.inv(matrices[3]) @ matrices
            np.testing.assert_allclose(current_relative, expected, atol=1e-5)
            for p in poses:
                state = p["vehicle_state"]
                command = state["driving_command"]
                assert len(command) == 7 and sum(command) == 1
                assert command[COMMAND_MAP[state["command_near_raw"]]] == 1
                assert np.isfinite(state["ego_dynamic_state"]).all()
            if checked < 3:
                for i in range(12):
                    image = dataset._load_image(dataset._frame_path(sample, i))
                    assert image.size == (320, 240)
            checked += 1
        assert dataset.get_item(0, mode="val")["driving_command"].shape == (12, 7)
        report["splits"][split] = {"windows": len(rows), "clips_checked": checked}
    assert clips["train"].isdisjoint(clips["val"])
    report["split_overlap"] = 0
    write_json(args.output / "verification.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
