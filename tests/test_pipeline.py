import json
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import config
from src.augment import run_augment
from src.eval import run_eval
from src.stage1_paddle import run_ocr
from src.stage2_donut import make_finetune_data
from src.stage3_thumbnail import readability


@pytest.fixture
def images(tmp_path, monkeypatch):
    folder = tmp_path / "商品图"
    folder.mkdir()
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(config, "PROCESSED_DIR", folder)
    for name in ("MANIFEST_CSV", "STAGE1_CSV", "STAGE1_AGG_CSV", "STAGE3_CSV"):
        monkeypatch.setattr(config, name, tmp_path / (name + ".csv"))
    monkeypatch.setattr(run_augment, "ROBUSTNESS_CSV", tmp_path / "robust.csv")
    monkeypatch.setattr(run_augment, "AUG_MANIFEST_CSV", tmp_path / "aug.csv")
    monkeypatch.setattr(run_augment, "AUGMENTED_DIR", folder / "增广")
    monkeypatch.setattr(sys, "argv", ["augment", "--save"])
    seen = []
    for stage in (run_ocr, readability, run_augment):
        monkeypatch.setattr(stage, "get_ocr", lambda lang: object())
        monkeypatch.setattr(stage, "run_ocr", lambda ocr, img: seen.append(img) or [])
    config.MANIFEST_CSV.write_text(
        "image_id,processed_name\n1,missing.png\n2,empty.png\n3,bad.png\n4,标签.png\n",
        encoding="utf-8")
    (folder / "empty.png").touch()
    (folder / "bad.png").write_bytes(b"invalid")
    return seen


@pytest.mark.parametrize("stage", [run_ocr, readability, run_augment])
def test_no_readable_images(stage, images):
    with pytest.raises(SystemExit) as exc:
        stage.main()
    assert str(config.MANIFEST_CSV) in str(exc.value)
    assert str(config.PROCESSED_DIR) in str(exc.value)
    assert not images
    for path in (config.STAGE1_CSV, config.STAGE1_AGG_CSV, config.STAGE3_CSV,
                 run_augment.ROBUSTNESS_CSV, run_augment.AUG_MANIFEST_CSV):
        assert not path.exists()


@pytest.mark.parametrize("stage", [run_ocr, readability, run_augment])
def test_unicode_images(stage, images, monkeypatch, capsys):
    pixels = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    (config.PROCESSED_DIR / "标签.png").write_bytes(cv2.imencode(".png", pixels)[1].tobytes())
    monkeypatch.setattr(cv2, "imread", lambda *args: None)
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    stage.main()
    np.testing.assert_array_equal(images[0], pixels)
    log = capsys.readouterr().out
    for name in ("missing.png", "empty.png", "bad.png"):
        assert name in log
    if stage is run_augment:
        saved = pd.read_csv(stage.AUG_MANIFEST_CSV)
        assert len(saved) == len(stage.TRANSFORMS)
        for row in saved.itertuples():
            variant = stage.TRANSFORMS[row.transform](pixels)
            expected = cv2.imencode(".jpg", variant, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
            assert (stage.AUGMENTED_DIR / row.file).read_bytes() == expected.tobytes()


def test_failed_write_stops_augmentation(images, monkeypatch):
    pixels = np.zeros((8, 8, 3), dtype=np.uint8)
    (config.PROCESSED_DIR / "标签.png").write_bytes(cv2.imencode(".png", pixels)[1].tobytes())
    monkeypatch.setattr(cv2, "imread", lambda *args: pixels)
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    (run_augment.AUGMENTED_DIR / "4__rot_plus6.jpg").mkdir(parents=True)
    with pytest.raises(OSError):
        run_augment.main()
    assert not run_augment.AUG_MANIFEST_CSV.exists()


def test_unicode_training_images(tmp_path, monkeypatch):
    folder = tmp_path / "训练"
    monkeypatch.setattr(make_finetune_data, "OUT_DIR", folder)
    monkeypatch.setattr(sys, "argv", ["generate", "--n", "1"])
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    img = Image.new("RGB", (16, 16), "orange")
    monkeypatch.setattr(make_finetune_data, "render_label", lambda rng: (img, {}))
    make_finetune_data.main()
    val = folder / "validation"
    rows = (val / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 4
    for row in rows:
        assert (val / json.loads(row)["file_name"]).is_file()


def test_unfilled_annotations(tmp_path, monkeypatch):
    path = tmp_path / "annotations.csv"
    path.write_text("image_id,ground_truth_text\n1,\n2,\n", encoding="utf-8")
    monkeypatch.setattr(config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(run_eval, "ANNOTATIONS_CSV", path)
    with pytest.raises(SystemExit, match="no filled ground_truth_text rows yet"):
        run_eval.main()
