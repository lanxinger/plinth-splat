"""Evaluation split for COLMAP views, including projected wide-lens photos."""
import json
import os
from pathlib import Path


def _rig_frames(root, sparse):
    # Look beside the scene, the sparse directory, and the selected model.
    for folder in dict.fromkeys((Path(root), Path(sparse).parent, Path(sparse))):
        try:
            with (folder / "rig_manifest.json").open(encoding="utf-8") as file:
                manifest = json.load(file)
        except (OSError, ValueError):
            continue
        frames = manifest.get("frames") if isinstance(manifest, dict) else None
        if not isinstance(frames, list) or not frames:
            continue
        by_name = {}
        for frame in frames:
            if not isinstance(frame, dict) or not isinstance(frame.get("views"), list):
                continue
            index = frame.get("frame_idx")
            if not isinstance(index, int) or index < 0:
                continue
            for view in frame["views"]:
                if isinstance(view, dict) and isinstance(view.get("name"), str):
                    by_name[view["name"]] = index
        return by_name
    return {}


def split_colmap_rows(root, sparse, info, eval_split):
    rows = sorted(range(len(info)), key=lambda i: info[i].image_name)
    if not eval_split:
        return rows, []
    frames = _rig_frames(root, sparse)
    if not frames:
        return [row for i, row in enumerate(rows) if i % 8], rows[::8]

    # Count registered photos in order of first appearance, as on Metal.
    # Integer frame IDs group faces and standalone filenames remain distinct.
    held_out = {}
    train, test = [], []
    for row in rows:
        name = os.path.basename(info[row].image_path)
        photo = frames.get(name, name)
        is_test = held_out.setdefault(photo, len(held_out) % 8 == 0)
        (test if is_test else train).append(row)
    return train, test
