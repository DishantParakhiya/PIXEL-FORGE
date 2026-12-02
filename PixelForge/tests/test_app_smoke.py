"""Drives the real Streamlit script headlessly and checks nothing raises."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core import samples, share, utils
from core.registry import CATEGORIES, OPS, PRESETS, ops_in

TIMEOUT = 120
APP = str(Path(__file__).resolve().parents[1] / "app.py")
MODES = ["Lab", "Forge Chain", "Arena", "Fourier", "From Scratch", "Codex"]


def _loaded_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["orig"] = utils.demo_image(480, 320)
    at.session_state["preview"] = utils.make_preview(at.session_state["orig"])
    at.session_state["name"] = "demo.png"
    return at.run()


def test_landing_page_without_image():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not at.exception


def test_landing_offers_every_sample():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    keys = {b.key for b in at.button}
    for name in samples.SAMPLE_NAMES:
        assert f"samp_{samples.key(name)}" in keys, name


def test_landing_sample_button_loads_an_image():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    next(b for b in at.button if b.key == "samp_coins").click().run()
    assert not at.exception
    assert at.session_state["orig"] is not None


def test_open_sample_call_to_action_loads_an_image():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    next(b for b in at.button if b.key == "cta_open").click().run()
    assert not at.exception and at.session_state["orig"] is not None


def test_fourier_demo_lands_on_a_working_band_stop():
    """One click from the landing page should show the ripple being removed."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    next(b for b in at.button if b.key == "cta_fourier").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["mode"] == "Fourier"
    assert at.selectbox(key="fq_band").value == "Band-stop"
    assert at.selectbox(key="fq_profile").value == "Ideal"
    assert not at.warning, [w.value for w in at.warning]     # no default-vs-state clash


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_renders(mode):
    at = _loaded_app()
    at.radio(key="mode").set_value(mode).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("category", [c for c, _ in CATEGORIES])
def test_every_lab_category_and_algorithm(category):
    at = _loaded_app()
    at.radio(key="lab_cat").set_value(category).run()
    for op in ops_in(category):
        at.selectbox(key=f"lab_op_{category}").set_value(op.name).run()
        assert not at.exception, (op.name, [e.value for e in at.exception])


def test_lab_histograms_and_scorecard_toggle():
    at = _loaded_app()
    at.toggle(key="lab_hist").set_value(True).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_preset_loads_and_runs(preset):
    at = _loaded_app()
    at.radio(key="mode").set_value("Forge Chain").run()
    at.selectbox(key="chain_preset").set_value(preset).run()
    next(b for b in at.button if b.label == "Load preset").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.session_state["chain"]) == len(PRESETS[preset])


def test_chain_preset_and_edit():
    at = _loaded_app()
    at.radio(key="mode").set_value("Forge Chain").run()
    at.selectbox(key="chain_preset").set_value("Edge hunter").run()
    next(b for b in at.button if b.label == "Load preset").click().run()
    assert not at.exception and len(at.session_state["chain"]) == 3
    next(b for b in at.button if b.label == "Clear").click().run()
    assert at.session_state["chain"] == [] and not at.exception


def test_chain_publishes_a_share_token_to_the_url():
    at = _loaded_app()
    at.radio(key="mode").set_value("Forge Chain").run()
    at.selectbox(key="chain_preset").set_value("Edge hunter").run()
    next(b for b in at.button if b.label == "Load preset").click().run()
    token = at.query_params.get("chain", "")
    assert token and [name for name, _ in share.decode(token)] == \
        [name for name, _ in PRESETS["Edge hunter"]]


def test_shared_link_rebuilds_the_chain():
    token = share.encode([(OPS[n], p) for n, p in PRESETS["Document scanner"]])
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.query_params["chain"] = token
    at.session_state["orig"] = utils.demo_image(320, 220)
    at.session_state["preview"] = utils.make_preview(at.session_state["orig"])
    at.run()
    assert not at.exception
    assert [s["op"] for s in at.session_state["chain"]] == [n for n, _ in PRESETS["Document scanner"]]


def test_a_hostile_share_link_is_ignored():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.query_params["chain"] = "../../etc/passwd"
    at.run()
    assert not at.exception and at.session_state["chain"] == []


@pytest.mark.parametrize("kind", ["Filters", "Edges", "Thresholds", "Morphology", "Enhancement"])
def test_arena_shootouts(kind):
    at = _loaded_app()
    at.radio(key="mode").set_value("Arena").run()
    at.radio(key="arena_kind").set_value(kind).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("band", ["Low-pass", "High-pass", "Band-pass", "Band-stop"])
def test_fourier_bands(band):
    at = _loaded_app()
    at.radio(key="mode").set_value("Fourier").run()
    at.selectbox(key="fq_band").set_value(band).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("profile", ["Ideal", "Gaussian", "Butterworth"])
def test_fourier_profiles(profile):
    at = _loaded_app()
    at.radio(key="mode").set_value("Fourier").run()
    at.selectbox(key="fq_profile").set_value(profile).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("kind", ["Convolution", "Histogram equalization", "Otsu threshold"])
def test_scratch_experiments(kind):
    at = _loaded_app()
    at.radio(key="mode").set_value("From Scratch").run()
    at.radio(key="scratch_kind").set_value(kind).run()
    assert not at.exception, [e.value for e in at.exception]


def test_codex_search_filters():
    at = _loaded_app()
    at.radio(key="mode").set_value("Codex").run()
    at.text_input(key="codex_q").set_value("eigenvalue").run()
    assert not at.exception, [e.value for e in at.exception]
