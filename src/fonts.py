"""System fonts for both synthetic label generators, keyed by Windows filename."""
import sys
from pathlib import Path

from PIL import ImageFont

_MAC = {
    "arialbd.ttf": "Arial Bold.ttf",
    "arial.ttf": "Arial.ttf",
    "georgia.ttf": "Georgia.ttf",
    "verdana.ttf": "Verdana.ttf",
    "seguisb.ttf": "Trebuchet MS Bold.ttf",
    "calibri.ttf": "Tahoma.ttf",
}

# Pillow looks up bare filenames in the Linux system font directories.
_LINUX = {
    "arialbd.ttf": ("LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
    "arial.ttf": ("LiberationSans-Regular.ttf", "DejaVuSans.ttf"),
    "georgia.ttf": ("LiberationSerif-Regular.ttf", "DejaVuSerif.ttf"),
    "verdana.ttf": ("DejaVuSans.ttf", "LiberationSans-Regular.ttf"),
    "seguisb.ttf": ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"),
    "calibri.ttf": ("DejaVuSansCondensed.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"),
}
_warned = set()


def font(name: str, size: int):
    """Keep the requested size whenever Pillow supports a scalable default."""
    if sys.platform == "win32":
        candidates = (str(Path(r"C:\Windows\Fonts") / name),)
    elif sys.platform == "darwin":
        candidates = ("/System/Library/Fonts/Supplemental/" + _MAC.get(name, name),)
    else:
        candidates = _LINUX.get(name, (name,))

    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue

    try:
        fallback = ImageFont.load_default(size=size)
        description = "Pillow's default font"
    except TypeError:  # Pillow < 10.1
        fallback = ImageFont.load_default()
        description = "Pillow's fixed-size default font (size ignored)"
    if name not in _warned:
        print(f"Warning: {name} unavailable, using {description}.", file=sys.stderr)
        _warned.add(name)
    return fallback


def fit(draw, text: str, name: str, size: int, width: int):
    """Font at `size`, or the largest smaller size at which text fits in width."""
    while size > 8 and draw.textlength(text, font=font(name, size)) > width:
        size -= 1
    return font(name, size)
