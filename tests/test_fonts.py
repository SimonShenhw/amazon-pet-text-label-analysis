"""Exercise both generators without depending on the host's installed fonts.

Run in the Paddle environment, with pytest added: python -m pytest tests
"""
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import ImageDraw, ImageFont

from src.stage2_donut import make_finetune_data as donut
from tools import gen_synthetic_labels as labels


def simulate_fonts(monkeypatch, platform, available):
    original = ImageFont.truetype

    def truetype(file, size, *args, **kwargs):
        if not isinstance(file, (str, Path)):  # Pillow's embedded default font
            return original(file, size, *args, **kwargs)
        path = Path(file).as_posix()
        if path not in available:
            raise OSError("font unavailable")
        return SimpleNamespace(path=path, size=size)

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(ImageFont, "truetype", truetype)


def test_mac_fonts(monkeypatch):
    directory = "/System/Library/Fonts/Supplemental/"
    available = {directory + name + ".ttf" for name in (
        "Arial", "Arial Bold", "Georgia", "Verdana", "Trebuchet MS",
        "Trebuchet MS Bold", "Tahoma",
    )}
    simulate_fonts(monkeypatch, "darwin", available)
    loaded = [donut.font(name, 64) for name in donut.FONTS]
    assert {f.size for f in loaded} == {64}
    assert len({f.path for f in loaded}) == 6
    assert labels.font("arialbd.ttf", 54).path == directory + "Arial Bold.ttf"
    assert labels.font("arial.ttf", 16).size == 16


@pytest.mark.parametrize("filename", ["LiberationSans-Regular.ttf", "DejaVuSans.ttf"])
def test_linux_fonts(monkeypatch, filename):
    simulate_fonts(monkeypatch, "linux", {filename})
    for generator in (labels, donut):
        font = generator.font("arial.ttf", 40)
        assert font.size == 40
        assert font.path == filename


def test_missing_fonts(monkeypatch, capsys):
    simulate_fonts(monkeypatch, "linux", set())
    assert labels.font("arial.ttf", 64).size == 64
    assert donut.font("arial.ttf", 24).size == 24
    assert donut.font("georgia.ttf", 32).size == 32
    warnings = capsys.readouterr().err.splitlines()
    assert len(warnings) == 2
    for name in ("arial.ttf", "georgia.ttf"):
        assert sum(name in line and "warning" in line.lower() for line in warnings) == 1


def test_label_text_stays_on_the_canvas(monkeypatch):
    original = ImageFont.truetype

    def wide_font(file, size, *args, **kwargs):  # a substitute wider than Arial
        if not isinstance(file, (str, Path)):
            return original(file, size, *args, **kwargs)
        return ImageFont.load_default(size=size * 1.75)

    boxes = []
    draw_text = ImageDraw.ImageDraw.text

    def record(draw, xy, text, **kwargs):
        boxes.append(draw.textbbox(xy, text, font=kwargs["font"], anchor=kwargs["anchor"]))
        return draw_text(draw, xy, text, **kwargs)

    monkeypatch.setattr(ImageFont, "truetype", wide_font)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    for seed in range(40):
        image, _ = donut.render_label(random.Random(seed))
    assert min(box[0] for box in boxes) >= 0
    assert max(box[2] for box in boxes) <= image.width


def test_legacy_pillow(monkeypatch, capsys):
    simulate_fonts(monkeypatch, "darwin", set())
    bitmap = object()
    monkeypatch.setattr(ImageFont, "load_default", lambda: bitmap)
    assert donut.font("calibri.ttf", 64) is bitmap
    assert "calibri.ttf" in capsys.readouterr().err
