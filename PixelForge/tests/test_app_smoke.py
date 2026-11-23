"""Drives the real Streamlit script headlessly and checks nothing raises."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core import utils
from core.registry import OPS, ops_in

TIMEOUT = 90
APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _loaded_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["orig"] = utils.demo_image(480, 320)
    at.session_state["preview"] = utils.make_preview(at.session_state["orig"])
    at.session_state["name"] = "demo.png"
    return at.run()


def test_landing_page_without_image():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception


@pytest.mark.parametrize("mode", ["Lab", "Forge Chain", "Arena", "From Scratch", "Codex"])
def test_every_mode_renders(mode):
    at = _loaded_app()
    at.radio(key="mode").set_value(mode).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("category", ["Basic", "Enhance", "Filters", "Edges", "Segment", "Morphology", "Effects"])
def test_every_lab_category_and_algorithm(category):
    at = _loaded_app()
    at.radio(key="lab_cat").set_value(category).run()
    for op in ops_in(category):
        at.selectbox(key=f"lab_op_{category}").set_value(op.name).run()
        assert not at.exception, (op.name, [e.value for e in at.exception])


def test_chain_preset_and_edit():
    at = _loaded_app()
    at.radio(key="mode").set_value("Forge Chain").run()
    at.selectbox(key="chain_preset").set_value("Edge hunter").run()
    next(b for b in at.button if b.label == "Load preset").click().run()
    assert not at.exception and len(at.session_state["chain"]) == 3
    next(b for b in at.button if b.label == "Clear").click().run()
    assert at.session_state["chain"] == [] and not at.exception


@pytest.mark.parametrize("kind", ["Filters", "Edges", "Thresholds", "Morphology"])
def test_arena_shootouts(kind):
    at = _loaded_app()
    at.radio(key="mode").set_value("Arena").run()
    at.radio(key="arena_kind").set_value(kind).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("kind", ["Convolution", "Histogram equalization", "Otsu threshold"])
def test_scratch_experiments(kind):
    at = _loaded_app()
    at.radio(key="mode").set_value("From Scratch").run()
    at.radio(key="scratch_kind").set_value(kind).run()
    assert not at.exception, [e.value for e in at.exception]
