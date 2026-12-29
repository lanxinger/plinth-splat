"""Path handling in the reference renderer without requiring a CUDA device."""
import importlib
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


class ReferenceRenderTest(unittest.TestCase):
    def test_prefetch_preserves_subdirectories_for_matching_basenames(self):
        names = ["capture/images/left/001.png", "capture/images/right/001.png"]
        paths = []

        def split(path):
            def load(prefetch, *args):
                self.assertIn(path, paths)
            return SimpleNamespace(metadata=lambda: [SimpleNamespace(image_path=path)], load=load)

        info = SimpleNamespace(train_cameras=split(names[0]), test_cameras=split(names[1]), radius=1)
        args = SimpleNamespace(model_path="model", render_train=True, skip_test=False,
                               source_path="capture", images="images", eval=True, white_background=False)
        prefetch = Mock()
        prefetch.decode.side_effect = lambda folder, files: paths.extend(os.path.join(folder, f) for f in files)
        with patch.dict(sys.modules, {
            "scene.dataset_readers": SimpleNamespace(read_colmap_scene_info=lambda *a, **k: info),
            "scene.gaussian_model": SimpleNamespace(GaussianModel=Mock),
            "torch": Mock(),
        }):
            sys.modules.pop("scene", None)
            scene = importlib.import_module("scene")
            scene.Scene(args, Mock(), load_iteration=1, prefetch=prefetch)
        self.assertEqual(paths, names)
