import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import eval_transform  # noqa: E402
from src.inference import classify, explain, load_bundle  # noqa: E402


@pytest.fixture(scope="module")
def bundle():
    return load_bundle(ROOT / "models" / "recycling_sorter.pt")


def test_splits_are_fixed_balanced_and_disjoint():
    s = pd.read_csv(ROOT / "data" / "splits.csv")
    assert s["split"].value_counts().to_dict() == {"train": 240, "val": 80, "test": 80}
    assert (pd.crosstab(s["label"], s["split"])[["train", "val", "test"]].values == [[48, 16, 16]] * 5).all()
    assert s["path"].is_unique


def test_preprocessing_handles_any_photo():
    for img in [Image.new("RGB", (640, 480)), Image.new("L", (300, 900)), Image.new("RGBA", (50, 50))]:
        x = eval_transform()(img.convert("RGB"))
        assert tuple(x.shape) == (3, 224, 224)


def test_probabilities_sum_to_one_and_are_sorted(bundle):
    model, b = bundle
    probs = classify(model, Image.new("RGB", (400, 300), "white"), b["classes"])
    values = list(probs.values())
    assert set(probs) == set(b["classes"])
    assert abs(sum(values) - 1) < 1e-5
    assert values == sorted(values, reverse=True)


def test_examples_mostly_correct(bundle):
    model, b = bundle
    files = sorted((ROOT / "examples").glob("*.jpg"))
    assert len(files) == 10
    correct = sum(next(iter(classify(model, Image.open(f), b["classes"]))) == f.stem.split("_")[0] for f in files)
    assert correct >= 9


def test_gradcam_overlay_shape(bundle):
    model, _ = bundle
    img = Image.open(sorted((ROOT / "examples").glob("*.jpg"))[0])
    out = explain(model, img)
    assert out.shape == (224, 224, 3)
    assert 0 <= out.min() and out.max() <= 1


def test_app_function_runs():
    import app

    probs, cam, note = app.sort_item(Image.open(app.EXAMPLES[0]))
    assert len(probs) == 5 and cam.shape == (224, 224, 3)
    assert "confident" in note or "Not sure" in note
    assert app.sort_item(None)[0] is None


def test_streamlit_app_classifies_an_example():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    at.selectbox[0].select("cardboard_1").run()
    assert not at.exception
    assert "Cardboard" in at.success[0].value


def test_app_code_needs_only_requirements_txt():
    """The deployed app must not import packages that requirements.txt does not install."""
    import subprocess

    code = ("import sys; sys.modules['matplotlib'] = None; sys.modules['sklearn'] = None\n"
            "from PIL import Image; from src.inference import load_bundle, classify, explain\n"
            "m, b = load_bundle('models/recycling_sorter.pt'); img = Image.open('examples/glass_1.jpg')\n"
            "classify(m, img, b['classes']); explain(m, img)")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
