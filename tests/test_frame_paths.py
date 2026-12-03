import importlib.util
from pathlib import Path

from PIL import Image


def _load():
    spec = importlib.util.spec_from_file_location("extract_features", Path(__file__).parents[1] / "scripts" / "extract_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_frame_paths_flat_layout(tmp_path):
    for name in ["7-2.jpg", "7-1.jpg", "8-1.jpg", "70-1.jpg"]:
        Image.new("RGB", (2, 2)).save(tmp_path / name)
    out = _load().frame_paths(tmp_path, [7, 8, 9])
    assert [p.name for p in out[7]] == ["7-1.jpg", "7-2.jpg"]
    assert [p.name for p in out[8]] == ["8-1.jpg"]
    assert out[9] == []
