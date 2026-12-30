"""Verify the reference loader's split without a CUDA runtime."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from utils.holdout import split_colmap_rows


class HoldoutTest(unittest.TestCase):
    def test_interleaved_projections_and_ordinary_photos(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            sparse = root / "sparse" / "0"
            sparse.mkdir(parents=True)
            photos = "abcdefghijkl"
            info = [SimpleNamespace(image_name=name, image_path=root / "images" / (name + ".png"))
                    for name in reversed(photos)]

            def split(enabled=True):
                return tuple("".join(info[i].image_name for i in rows)
                             for rows in split_colmap_rows(root, sparse, info, enabled))

            self.assertEqual(split(), ("bcdefghjkl", "ai"))
            frames = [
                {"frame_idx": 8, "views": [{"name": "b.png"}, {"name": "f.png"}]},
                {"frame_idx": 11, "views": [{"name": "a.png"}, {"name": "c.png"}, {"name": "missing.png"}]},
                {"frame_idx": 30, "views": [{"name": "k.png"}, {"name": "l.png"}]},
            ]
            for directory in (root, sparse.parent, sparse):
                manifest = directory / "rig_manifest.json"
                manifest.write_text(json.dumps({"kind": "equirectangular", "frames": frames}))
                self.assertEqual(split(), ("bdefghij", "ackl"))
                self.assertEqual(split(False), (photos, ""))
                manifest.unlink()
