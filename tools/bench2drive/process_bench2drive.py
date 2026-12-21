"""Convert B2D into JEWAM's processed directory schema; no model/loader edits."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

COMMAND_NAMES = [
    "left", "straight", "right", "unknown", "change_lane_left",
    "change_lane_right", "lane_follow",
]
COMMAND_MAP = {1: 0, 3: 1, 2: 2, -1: 3, 5: 4, 6: 5, 4: 6}
VERSION = "b2d_12f_2hz_stride5_command7_v1"
REFLECTION = np.diag([1.0, -1.0, 1.0, 1.0])


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def convert_pose(annotation, clip, frame):
    raw_command = annotation["command_near"]
    if raw_command not in COMMAND_MAP:
        raise ValueError(f"{clip}/{frame}: unknown command_near={raw_command!r}")
    command = [0] * 7
    command[COMMAND_MAP[raw_command]] = 1
    ego = [box for box in annotation["bounding_boxes"] if box["class"] == "ego_vehicle"]
    if len(ego) != 1:
        raise ValueError(f"{clip}/{frame}: expected one ego vehicle")
    # Same CARLA left-to-right handed conversion used by Bench2DriveZoo.
    world2ego = REFLECTION @ np.asarray(ego[0]["world2ego"], dtype=np.float64) @ REFLECTION
    matrix = np.linalg.inv(world2ego)
    if not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError(f"{clip}/{frame}: invalid ego pose")
    if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4):
        raise ValueError(f"{clip}/{frame}: non-rigid ego pose")
    quaternion = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    accel = annotation["acceleration"]
    state = [float(annotation["speed"]), 0.0, float(accel[0]), -float(accel[1])]
    if not np.isfinite(state).all():
        raise ValueError(f"{clip}/{frame}: non-finite vehicle state")
    return {
        "source_clip": clip,
        "source_frame_index": frame,
        "timestamp_sec": frame / 10.0,
        "ego_pose": dict(zip(["x", "y", "z", "qx", "qy", "qz", "qw"],
                             matrix[:3, 3].tolist() + quaternion.tolist())),
        "ego_pose_matrix": matrix.tolist(),
        "vehicle_state": {
            "ego_dynamic_state": state,
            "driving_command": command,
            "command_near_raw": raw_command,
        },
        "pose_source": "inverse(F @ ego_vehicle.world2ego @ F), F=diag(1,-1,1,1)",
        "dynamic_source": "[speed,0,acceleration[0],-acceleration[1]] (ego-local)",
    }


def process_clip(clip, output, split):
    frames = sorted(int(p.name.split(".")[0]) for p in (clip / "anno").glob("*.json.gz"))
    frame_set = set(frames)
    starts = [s for s in range(frames[0], frames[-1] - 54, 5)
              if all(s + d in frame_set for d in range(0, 56, 5))]
    used_frames = sorted({s + d for s in starts for d in range(0, 56, 5)})
    poses, images, sizes = {}, {}, {}
    commands = Counter()
    for frame in used_frames:
        with gzip.open(clip / "anno" / f"{frame:05d}.json.gz", "rt") as handle:
            poses[frame] = convert_pose(json.load(handle), clip.name, frame)
        image = clip / "camera" / "rgb_front" / f"{frame:05d}.jpg"
        # Decode every distinct source image used, not just its header.
        with Image.open(image) as source:
            source.load()
            sizes[frame] = source.size
        images[frame] = image
        commands[poses[frame]["vehicle_state"]["command_near_raw"]] += 1
    result = []
    for start in starts:
        indices = list(range(start, start + 56, 5))
        name = f"{clip.name}__{start + 15:05d}"
        sample = output / "samples" / f"bench2drive_{split}" / name
        meta_path = sample / "metadata.json"
        if meta_path.exists():
            old = json.loads(meta_path.read_text())
            if old.get("preprocess", {}).get("version") != VERSION:
                raise ValueError(f"Refusing to overwrite incompatible sample {sample}")
        else:
            (sample / "view").mkdir(parents=True, exist_ok=True)
            (sample / "pose").mkdir(exist_ok=True)
            for index, frame in enumerate(indices):
                destination = sample / "view" / f"frame_{index:06d}.jpg"
                if destination.is_symlink():
                    if destination.resolve() != images[frame]:
                        raise ValueError(f"Unexpected image link: {destination}")
                elif destination.exists():
                    raise ValueError(f"Refusing to replace {destination}")
                else:
                    destination.symlink_to(images[frame])
                pose = dict(poses[frame], view_frame_index=index, is_current_frame=index == 3)
                write_json(sample / "pose" / f"frame_{index:06d}.json", pose)
            width, height = sizes[indices[0]]
            if any(sizes[f] != (width, height) for f in indices):
                raise ValueError(f"Image size changes within {name}")
            write_json(meta_path, {
                "sample_id": name, "sample_name": name,
                "dataset_name": f"bench2drive_{split}",
                "source": {"dataset": "Bench2Drive-Base", "clip_name": clip.name,
                           "source_path": str(clip), "fps": 10,
                           "source_record_indices": indices, "current_source_record_index": indices[3]},
                "view": {"type": "frames", "path": "view", "num_frames": 12,
                         "frame_rate": 2.0, "frame_pattern": "frame_%06d.jpg",
                         "image_format": "jpg", "width": width, "height": height, "resize": None},
                "pose": {"path": "pose", "num_frames": 12},
                "preprocess": {"version": VERSION, "num_history_frames": 4, "num_future_frames": 8,
                               "current_frame_index": 3, "source_frame_stride": 5,
                               "window_start_stride": 5, "padding": False,
                               "frame_storage": "symlink", "driving_command_classes": COMMAND_NAMES},
            })
        result.append({"sample_id": name, "clip": clip.name, "split": split,
                       "source_indices": indices,
                       "current_command": poses[indices[3]]["vehicle_state"]["command_near_raw"]})
    return {"clip": clip.name, "split": split, "raw_frames": len(frames),
            "images_decoded": len(used_frames), "command_counts_unique_frames": dict(commands),
            "windows": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    clips = sorted(p for p in source.iterdir() if p.is_dir() and (p / "anno").is_dir())
    val = {Path(p).name for p in json.loads(args.split.read_text())["val"]}
    if len(clips) != 1000 or len(val) != 50 or not val.issubset({p.name for p in clips}):
        raise ValueError("Expected 1000 source clips and the existing 50-clip validation split")
    if args.limit:
        clips = clips[:args.limit]
    output.mkdir(parents=True, exist_ok=True)
    settings = {"version": VERSION, "source": str(source), "val_clips": sorted(val),
                "command_names": COMMAND_NAMES, "command_mapping": {str(k): v for k, v in COMMAND_MAP.items()}}
    settings_path = output / "preprocess_settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Output directory was created with different settings")
    write_json(settings_path, settings)
    results, failures = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = {executor.submit(process_clip, c, output, "val" if c.name in val else "train"): c.name
                for c in clips}
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                results.append(job.result())
            except Exception as error:
                failures.append({"clip": jobs[job], "error": repr(error)})
                print("ERROR", failures[-1], flush=True)
            if n % 10 == 0 or n == len(clips):
                print(f"clips={n}/{len(clips)} windows={sum(len(r['windows']) for r in results)} failures={len(failures)}", flush=True)
    results.sort(key=lambda x: x["clip"])
    summary = {"version": VERSION, "clips": len(results), "failures": failures,
               "raw_frames": sum(r["raw_frames"] for r in results),
               "images_decoded": sum(r["images_decoded"] for r in results)}
    for split in ("train", "val"):
        rows = [w for r in results if r["split"] == split for w in r["windows"]]
        path = output / f"{split}_manifest.jsonl"
        temporary = path.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
        temporary.replace(path)
        summary[split] = {"clips": sum(r["split"] == split for r in results), "windows": len(rows),
                          "current_command_counts": dict(Counter(w["current_command"] for w in rows))}
    write_json(output / "preprocess_summary.json", summary)
    print(json.dumps(summary), flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} clips failed; see preprocess_summary.json")
    if not args.limit:
        assert summary["train"]["windows"] == 36908, summary
        assert summary["val"]["windows"] == 2034, summary
        (output / "DONE").write_text(VERSION + "\n")


if __name__ == "__main__":
    main()
