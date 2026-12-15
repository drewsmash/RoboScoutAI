"""scripts/cd_graphics: the stdlib copy of Discourse's SVG cleaner, CD sizing, keyframes, the checked
writer and the example template. No network, no Chrome."""
import json

import pytest

from scripts.cd_graphics import anim, discourse, example, svg

NS = 'xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'


# ------------------------------------------------------------------ the cleaner
def test_cleaner_removes_smil():
    s = f'<svg {NS}><rect width="5" height="5"><animate attributeName="opacity" values="0;1" dur="1s"/></rect></svg>'
    out = discourse.clean(s)
    assert "<animate" not in out and "<rect" in out
    c = discourse.check(s)
    assert not c.keeps_all and c.lost_elements == {"animate": 1}


def test_cleaner_removes_a_with_its_children():
    s = (f'<svg {NS}><g><a href="#x"><rect id="inside"/><text>link</text></a><circle r="2"/></g></svg>')
    out = discourse.clean(s)
    assert "<a " not in out and 'id="inside"' not in out and ">link<" not in out and "<circle" in out
    assert discourse.check(s).lost_elements == {"a": 1, "rect": 1, "text": 1}


def test_cleaner_keeps_text_after_a_removed_element():
    # Nokogiri keeps sibling text nodes when it unlinks an element
    out = discourse.clean(f'<svg {NS}><text>Score <a href="#">10</a> pts</text></svg>')
    assert "<text>Score  pts</text>" in out


def test_cleaner_removes_on_attributes():
    s = f'<svg {NS} onload="a()"><rect onclick="b()" onmouseover="c" opacity="0.5" width="1"/></svg>'
    out = discourse.clean(s)
    assert "onload" not in out and "onclick" not in out and "onmouseover" not in out
    assert 'opacity="0.5"' in out


def test_cleaner_removes_external_use_href():
    s = (f'<svg {NS}><defs><g id="a"/></defs><use href="#a"/><use href="https://example.com/s.svg#a"/>'
         f'<use xlink:href="data:image/svg+xml,x"/><use xlink:href="#a"/></svg>')
    uses = list(discourse.parse(discourse.clean(s)).iter("use"))
    assert len(uses) == 4                                       # the elements stay, the outside links go
    assert [u.get("href") for u in uses] == ["#a", None, None, None]
    assert [u.get("xlink:href") for u in uses] == [None, None, None, "#a"]


def test_cleaner_keeps_style_and_keyframes_byte_for_byte():
    css = (".a{animation:k 7s linear infinite both;transform-box:fill-box}"
           "@keyframes k{0%{opacity:0}42.5%{opacity:1;transform:translate(3px,-2px) scale(1.2)}100%{opacity:0}}"
           "@media (prefers-color-scheme: dark){.a{fill:#efefef}}"
           "@media (prefers-reduced-motion: reduce){*{animation:none!important}}")
    s = f'<svg {NS}><style>{css}</style><rect class="a" width="4" height="4"/></svg>'
    assert f"<style>{css}</style>" in discourse.clean(s)
    c = discourse.check(s)
    assert c.keeps_all and c.style_same and c.summary() == "keeps everything"


def test_cleaner_is_case_sensitive_and_uses_written_names():
    s = f'<svg {NS} xmlns:s="http://www.w3.org/2000/svg"><clippath id="a"/><clipPath id="b"/><s:rect/><rect/></svg>'
    assert discourse.census(discourse.clean(s)).elements == {"svg": 1, "clipPath": 1, "rect": 1}


# ------------------------------------------------------------------ CD sizing
@pytest.mark.parametrize("w,h,want", [(800, 1123, (356, 500)), (800, 579, (690, 500)), (800, 475, (690, 410)),
                                      (690, 250, (690, 250)), (400, 300, (400, 300))])
def test_cd_display_size(w, h, want):
    got = discourse.cd_display_size(w, h)
    assert abs(got[0] - want[0]) <= 1 and abs(got[1] - want[1]) <= 1


def test_full_width_max_height():
    assert discourse.full_width_max_height(800) == 579 == anim.HMAX
    assert discourse.full_width_max_height(690) == 500


# ------------------------------------------------------------------ keyframes
def test_kf_and_anim():
    assert anim.kf("k", [(0, "opacity:0"), (1.75, "opacity:1"), (7, "opacity:0")], 7) == \
        "@keyframes k{0%{opacity:0}25%{opacity:1}100%{opacity:0}}"
    assert anim.pct(1, 3) == "33.333%"
    assert anim.anim("x", "k", 7) == ".x{animation:k 7s linear infinite both;}"


def test_opacity_kf_fades_and_wraps():
    assert anim.opacity_kf("o", [(1, 2)], 4, fade=0.5) == \
        "@keyframes o{0%{opacity:0}12.5%{opacity:0}25%{opacity:1}50%{opacity:1}62.5%{opacity:0}100%{opacity:0}}"
    wrapped = anim.opacity_kf("o", [(3.5, 4.5)], 4, fade=0.25, low=0.35)     # visible across the loop end
    assert wrapped.startswith("@keyframes o{0%{opacity:1}") and wrapped.endswith("100%{opacity:1}}")
    assert "opacity:0.35" in wrapped


def test_move_kf_is_relative_to_the_rest_pose():
    css = anim.move_kf("m", [(1, 10, 20), (2, 30, 20, "ease-out")], 4, origin=(30, 20))
    assert css == ("@keyframes m{0%{transform:translate(-20.00px,0.00px)}25%{transform:translate(-20.00px,0.00px)}"
                   "50%{transform:translate(0.00px,0.00px);animation-timing-function:ease-out}"
                   "100%{transform:translate(0.00px,0.00px)}}")
    assert anim.at([(0, 0, 0), (2, 10, 0)], 1) == (5, 0)


def test_simplify_keeps_corners_only():
    line = [(i, i * 10.0, 0.0) for i in range(11)] + [(10 + i, 100.0, i * 10.0) for i in range(1, 11)]
    assert [p[0] for p in anim.simplify(line, 0.5)] == [0, 10, 20]
    paused = line[:11] + [(10 + i, 100.0, 0.0) for i in range(1, 4)]     # a stop is a change of speed: kept
    assert [p[0] for p in anim.simplify(paused, 0.5)] == [0, 10, 13]


def test_cached_json_round_trips_once(tmp_path):
    calls = []

    def slow():
        calls.append(1)
        return {3: (1, 2)}
    a = anim.cached_json(tmp_path / "c.json", slow)
    b = anim.cached_json(tmp_path / "c.json", slow)
    assert a == b == {"3": [1, 2]} and len(calls) == 1


# ------------------------------------------------------------------ house style + checked writer
def test_theme_css():
    assert svg.theme_css({"cx": ("fill:#f47230", "fill:#e76624"), "k": "stroke:#000"}) == \
        ".cx{fill:#f47230}.k{stroke:#000}@media (prefers-color-scheme: dark){.cx{fill:#e76624}}"
    assert ".ink{fill:#191919}" in svg.BASE_CSS and ".ink{fill:#efefef}" in svg.BASE_CSS


def test_validate_flags_em_dash_and_external_refs():
    with pytest.raises(ValueError, match="em dash"):
        svg.validate(svg.svg_doc(800, 100, svg.t(20, 30, "a \u2014 b"), "x"))
    with pytest.raises(ValueError, match="external"):
        svg.validate(svg.svg_doc(800, 100, '<rect style="fill:url(http://e.com/p.png)"/>', "x"))
    svg.validate(svg.svg_doc(800, 100, '<rect clip-path="url(#c)"/>', "x"))


def test_write_refuses_a_too_tall_figure(tmp_path):
    body = svg.t(20, 30, "hello")
    with pytest.raises(ValueError, match="height 580 > 579"):
        anim.write(tmp_path / "tall.svg", 800, 580, body, "tall")
    assert not (tmp_path / "tall.svg").exists()
    anim.write(tmp_path / "tall.svg", 800, 580, body, "tall", allow_tall=True)
    anim.write(tmp_path / "ok.svg", 800, 579, body, "ok")


def test_write_refuses_smil_and_other_motion_cd_drops(tmp_path):
    with pytest.raises(ValueError, match="SMIL"):
        anim.write(tmp_path / "s.svg", 800, 300, '<rect width="9" height="9"><animate attributeName="x" '
                   'values="0;9" dur="1s" repeatCount="indefinite"/></rect>', "smil")
    with pytest.raises(ValueError, match="event handler"):
        anim.write(tmp_path / "o.svg", 800, 300, '<rect width="9" height="9" onclick="x()"/>', "on")
    with pytest.raises(ValueError, match="offset-path"):
        anim.write(tmp_path / "p.svg", 800, 300, '<rect class="m" width="9" height="9"/>', "p",
                   ".m{offset-path:path('M0 0 H9')}")
    assert not list(tmp_path.iterdir())


def test_write_adds_reduced_motion_and_the_json(tmp_path, capsys):
    css = anim.kf("k", [(0, "opacity:1"), (1, "opacity:0"), (2, "opacity:1")], 2) + anim.anim("r", "k", 2)
    body = (svg.robot(40, 40, 20) + svg.robot(80, 40, 20, "muted", "D") + svg.hatched(120, 30, 60, 20, "muted", "mutedl")
            + svg.rbar(200, 30, 80, 20, 4, "ink") + svg.arrow(300, 40, 360, 40) + svg.legend(400, 45, [("ink", "a")])[0]
            + '<rect class="ink r" width="9" height="9"/>')
    p = anim.write(tmp_path / "a.svg", 800, 300, body, "a", css, data={1: "x"})
    text = p.read_text()
    assert anim.REDUCED in text and discourse.check(text).keeps_all
    assert json.loads(p.with_suffix(".json").read_text()) == {"1": "x"}
    assert "CD draws it 690x259" in capsys.readouterr().out
    static = anim.write(tmp_path / "s.svg", 800, 300, body, "s")
    assert anim.REDUCED not in static.read_text()


def test_example_builds_valid_cleaner_proof_figures(tmp_path):
    paths = example.build(tmp_path)
    assert [p.name for p in paths] == ["example_chart.svg", "example_robot_path.svg"]
    for p in paths:
        text = p.read_text()
        svg.validate(text)
        assert discourse.check(text).keeps_all
        w, h = discourse.svg_size(text)
        assert w == 800 and h <= 579
        assert "made-up" in json.loads(p.with_suffix(".json").read_text())["note"]
    moving = paths[1].read_text()
    assert moving.count("@keyframes") >= 5 and anim.REDUCED in moving
    assert "@keyframes" not in paths[0].read_text()
