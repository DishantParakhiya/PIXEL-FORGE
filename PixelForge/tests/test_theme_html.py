"""The UI injects raw HTML with unsafe_allow_html, so every builder has to
escape the values it is handed and emit well-formed markup."""
from html.parser import HTMLParser

import pytest

from core import samples, utils
from ui import theme

HOSTILE = "<script>alert('x')</script>\" onload='evil()'"


class _WellFormed(HTMLParser):
    """Checks that tags nest and close properly."""

    VOID = {"img", "br", "hr", "input", "meta", "link"}

    def __init__(self):
        super().__init__()
        self.stack = []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack and self.stack[-1] == tag, f"</{tag}> closes {self.stack[-1:]}"
        self.stack.pop()


def assert_well_formed(markup: str) -> None:
    parser = _WellFormed()
    parser.feed(markup)
    assert not parser.stack, f"unclosed: {parser.stack}"


def test_props_escapes_a_hostile_filename():
    out = theme.props_html(utils.image_info(utils.demo_image(40, 30), HOSTILE))
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert_well_formed(out)


def test_edge_readout_escapes_both_keys_and_values():
    out = theme.edge_html(HOSTILE, [(HOSTILE, HOSTILE)])
    assert "<script>" not in out
    assert_well_formed(out)


def test_frame_labels_are_escaped():
    out = theme.frames_html([(HOSTILE, "data:image/jpeg;base64,AA", HOSTILE)])
    assert "<script>" not in out
    assert_well_formed(out)


def test_cards_and_thumbs_are_escaped_and_well_formed():
    assert_well_formed(theme.cards_html([(HOSTILE, HOSTILE, HOSTILE)]))
    out = theme.thumb_html("data:image/jpeg;base64,AA", HOSTILE, HOSTILE, HOSTILE)
    assert "<script>" not in out
    assert_well_formed(out)


def test_chips_and_ribbon_are_well_formed():
    assert_well_formed(theme.chips_html([("psnr", "31.2 dB", "vs original", "good")]))
    assert_well_formed(theme.ribbon_html([("operations", 55)]))


def test_header_and_footer_are_well_formed():
    assert_well_formed(theme.header_html())
    assert_well_formed(theme.header_html(HOSTILE))
    assert_well_formed(theme.footer_html(55))
    assert_well_formed(theme.logo_html())


def test_footer_links_to_the_project_and_opens_safely():
    out = theme.footer_html(55)
    assert theme.GITHUB_URL in out
    assert 'rel="noopener noreferrer"' in out or "rel='noopener noreferrer'" in out


def test_contact_sheet_marks_the_winner():
    frames = [("a", "data:,", "x"), ("b", "data:,", "y")]
    assert "fr best" in theme.frames_html(frames, "sheet", best=1)
    assert "fr best" not in theme.frames_html(frames, "sheet")


def test_hero_is_well_formed():
    assert_well_formed(theme.hero_html(55, 6))
    assert "55 operations" in theme.hero_html(55, 6)


def test_css_is_injected_as_one_block():
    assert theme.CSS.strip().startswith("<style>") and theme.CSS.strip().endswith("</style>")
    assert "@media (max-width:860px)" in theme.CSS           # phone layout
    assert "prefers-reduced-motion:reduce" in theme.CSS      # honours the OS setting
    assert "focus-visible" in theme.CSS                      # keyboard users


def test_css_braces_are_balanced():
    """The stylesheet is built with an f-string, so a missed brace is easy to make."""
    assert theme.CSS.count("{") == theme.CSS.count("}")


def test_fonts_load_from_google_with_a_system_fallback():
    """Online we get real type; offline the app must still be readable."""
    assert theme.FONTS in theme.CSS and "display=swap" in theme.FONTS
    for family, fallback in (("Fraunces", "Georgia,serif"), ("Inter", "system-ui"),
                             ("JetBrains Mono", "ui-monospace")):
        assert family in theme.CSS and fallback in theme.CSS


def test_streamlit_widgets_are_restyled():
    """Unstyled BaseWeb widgets are what make an app look like stock Streamlit."""
    for hook in ('[data-baseweb="select"]', "stFileUploaderDropzone", "stExpander",
                 "stThumbValue", "::-webkit-scrollbar"):
        assert hook in theme.CSS, hook


def test_every_animation_is_disabled_for_reduced_motion():
    tail = theme.CSS[theme.CSS.index("prefers-reduced-motion:reduce"):]
    assert "animation:none!important" in tail and "transition:none!important" in tail


@pytest.mark.parametrize("name", samples.SAMPLE_NAMES)
def test_sample_thumbnails_embed_as_data_uris(name):
    uri = utils.to_data_uri(utils.make_preview(samples.load(name), 120), 70)
    assert uri.startswith("data:image/jpeg;base64,")
    assert_well_formed(theme.thumb_html(uri, name, "hint", "try"))
