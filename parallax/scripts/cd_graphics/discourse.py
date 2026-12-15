"""What Chief Delphi (Discourse) does to an uploaded SVG, reimplemented with the standard library.

Discourse runs ``UploadCreator#clean_svg!`` on every SVG upload (Nokogiri):

    doc.xpath("//*[name()!='circle' and ... and name()!='use']").remove     # allowlist, case-sensitive
    doc.xpath("//@*[starts-with(name(), 'on')]").remove                      # event handlers
    <use> href / xlink:href that does not start with '#'  -> attribute removed

and then serves the file unchanged inside an ``<img>``. ``clean()`` does the same with expat and
``xml.etree`` (the project .venv has no lxml). Names are compared as written in the file (XPath
``name()``), so ``<svg:rect>`` is removed like Discourse removes it. A removed element takes its
children with it; text that followed it stays (Nokogiri keeps sibling text nodes).

It was checked against the lxml copy in data/cd_capability_test/make_kit.py (``discourse_clean``) on
every test-kit SVG and every posted defense figure: identical element census, attribute count, style
text and canonical XML (see README.md).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from xml.parsers import expat

# Discourse lib/upload_creator.rb ALLOWED_SVG_ELEMENTS (main, Dec 2026)
ALLOWED_SVG_ELEMENTS = (
    "circle", "clipPath", "defs", "ellipse", "feGaussianBlur", "filter", "g", "line",
    "linearGradient", "marker", "path", "polygon", "polyline", "radialGradient", "rect",
    "stop", "style", "svg", "text", "textPath", "tref", "tspan", "use",
)
ALLOWED = frozenset(ALLOWED_SVG_ELEMENTS)
XLINK_NS = "http://www.w3.org/1999/xlink"
POST_W, POST_H = 690, 500          # posts fit images into this box, scaled down only


# ------------------------------------------------------------------ parse / serialize
def parse(svg_text):
    """Parse without namespace processing: tags and attribute names stay exactly as written
    ('rect', 'svg:rect', 'xlink:href', 'xmlns:xlink'), comments and processing instructions kept."""
    tb = ET.TreeBuilder(insert_comments=True, insert_pis=True)
    p = expat.ParserCreate()
    p.buffer_text = True
    p.ordered_attributes = True
    p.StartElementHandler = lambda name, attrs: tb.start(name, dict(zip(attrs[::2], attrs[1::2])))
    p.EndElementHandler = tb.end
    p.CharacterDataHandler = tb.data
    p.CommentHandler = tb.comment
    p.ProcessingInstructionHandler = tb.pi
    p.Parse(svg_text, True)
    return tb.close()


def serialize(root):
    return ET.tostring(root, encoding="unicode")


def local(name):
    return name.rsplit(":", 1)[-1]


def _is_el(e):
    return isinstance(e.tag, str)


def _scope(el, ns):
    decl = {k[6:]: v for k, v in el.attrib.items() if k.startswith("xmlns:")}
    return {**ns, **decl} if decl else ns


# ------------------------------------------------------------------ the cleaner
def _clean(root):
    """Clean the tree in place. Returns (root or None, removed descriptions)."""
    removed = []
    if root.tag not in ALLOWED:          # Discourse removes the root too: an empty document
        return None, [f"<{root.tag}> (the root)"]

    def drop(parent, i):
        child = parent[i]
        n = sum(1 for e in child.iter() if _is_el(e)) - 1
        removed.append(f"<{child.tag}>" + (f" (+{n} inside)" if n else ""))
        tail = child.tail
        del parent[i]
        if tail:                         # the text after it is a separate node in Nokogiri: it stays
            if i > 0:
                parent[i - 1].tail = (parent[i - 1].tail or "") + tail
            else:
                parent.text = (parent.text or "") + tail

    def walk(el, ns):
        ns = _scope(el, ns)
        for k in [k for k in el.attrib if k.startswith("on")]:
            removed.append(f"<{el.tag}> {k}")
            del el.attrib[k]
        if el.tag == "use":
            for k in list(el.attrib):
                is_href = k == "href" or (k.endswith(":href") and ns.get(k[:-5]) == XLINK_NS)
                if is_href and not el.attrib[k].startswith("#"):
                    removed.append(f'<use> {k}="{el.attrib[k][:60]}"')
                    del el.attrib[k]
        i = 0
        while i < len(el):
            child = el[i]
            if _is_el(child) and child.tag not in ALLOWED:
                drop(el, i)
                continue
            if _is_el(child):
                walk(child, ns)
            i += 1

    walk(root, {"xml": "http://www.w3.org/XML/1998/namespace"})
    return root, removed


def clean(svg_text):
    """The SVG as Chief Delphi stores it after upload (XML declaration and DOCTYPE dropped)."""
    root, _ = _clean(parse(svg_text))
    return "" if root is None else serialize(root)


# ------------------------------------------------------------------ reports
@dataclass
class Census:
    elements: Counter            # local element name -> count
    attributes: int              # attributes, namespace declarations not counted
    style: str                   # text of every <style>, concatenated


def census(svg_text):
    """Element counts, attribute count and <style> text of an SVG (empty Census for '')."""
    if not svg_text.strip():
        return Census(Counter(), 0, "")
    root = parse(svg_text)
    els = [e for e in root.iter() if _is_el(e)]
    return Census(
        Counter(local(e.tag) for e in els),
        sum(1 for e in els for k in e.attrib if k != "xmlns" and not k.startswith("xmlns:")),
        "".join(e.text or "" for e in els if local(e.tag) == "style"),
    )


@dataclass
class Check:
    keeps_all: bool              # the cleaner keeps every element, attribute and the style text
    lost_elements: dict          # local name -> how many the cleaner deletes
    attributes: tuple            # (before, after)
    style_same: bool
    removed: list = field(default_factory=list)   # what goes, one line each
    cleaned: str = ""

    def summary(self):
        if self.keeps_all:
            return "keeps everything"
        return ("CHANGES IT: " + "; ".join(self.removed[:12]) + (" ..." if len(self.removed) > 12 else "")
                + f" | attributes {self.attributes[0]} -> {self.attributes[1]}"
                + ("" if self.style_same else " | <style> text changes"))


def check(svg_text):
    """Whether Discourse's cleaner keeps the whole file, and if not, what it loses."""
    root, removed = _clean(parse(svg_text))
    cleaned = "" if root is None else serialize(root)
    a, b = census(svg_text), census(cleaned)
    lost = {k: a.elements[k] - b.elements[k] for k in a.elements if a.elements[k] != b.elements[k]}
    same = not lost and a.attributes == b.attributes and a.style == b.style
    return Check(same, lost, (a.attributes, b.attributes), a.style == b.style, removed, cleaned)


# ------------------------------------------------------------------ size in a post
def cd_display_size(w, h):
    """Size a post draws a w x h image at: fit into 690 x 500, never scaled up."""
    s = min(POST_W / w, POST_H / h, 1.0)
    return round(w * s), round(h * s)


def full_width_max_height(w):
    """Tallest height that still draws at the full post width (min(w, 690)): 579 for 800 wide."""
    return int(POST_H * max(w, POST_W) / POST_W + 1e-9)


def svg_size(svg_text):
    """(w, h) of the root <svg>: viewBox if present, else width/height."""
    root = parse(svg_text)
    vb = root.get("viewBox")
    if vb:
        v = [float(x) for x in re.split(r"[\s,]+", vb.strip())]
        return v[2], v[3]
    num = lambda s: float(re.match(r"[\d.]+", s).group())  # noqa: E731
    return num(root.get("width")), num(root.get("height"))
