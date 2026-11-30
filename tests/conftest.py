import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from glb_to_ps2memoryicon.core.glb_importer import load_glb  # noqa: E402
from glb_to_ps2memoryicon.core.scene_evaluator import SceneEvaluator  # noqa: E402
from glb_to_ps2memoryicon.sample_models import SAMPLES, write_sample  # noqa: E402


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("samples")
    for name in SAMPLES:
        write_sample(name, str(d / f"{name}.glb"))
    return d


@pytest.fixture(scope="session")
def loaded(sample_dir):
    """name -> (model, evaluator)"""
    out = {}
    for name in SAMPLES:
        m = load_glb(str(sample_dir / f"{name}.glb"))
        out[name] = (m, SceneEvaluator(m))
    return out
