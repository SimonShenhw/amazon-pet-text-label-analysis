from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path):
    try:
        data = np.fromfile(path, np.uint8)
        if data.size:
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None
    return None


def write_jpeg(path: Path, image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise OSError(f"Could not encode {path} as JPEG.")
    data.tofile(path)
