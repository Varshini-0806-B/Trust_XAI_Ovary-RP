"""Unit tests for MMOTU dataset inspection utilities."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from preprocessing.inspect_dataset import (
    MMOTU_CLASS_NAMES,
    compute_dhash,
    hamming_distance,
    parse_cls_file,
)


def test_mmotu_class_mapping_has_eight_classes() -> None:
    """Verify official 8 MMOTU classes are mapped from 0 to 7."""
    assert len(MMOTU_CLASS_NAMES) == 8
    assert set(MMOTU_CLASS_NAMES.keys()) == set(range(8))


def test_parse_cls_file() -> None:
    """Verify *_cls.txt parser handles whitespace-separated filename/label pairs."""
    with tempfile.TemporaryDirectory() as tmp:
        cls_path = Path(tmp) / "train_cls.txt"
        cls_path.write_text("12.JPG  3\n45.JPG 0\n\n", encoding="utf-8")
        parsed = parse_cls_file(cls_path)
        assert parsed == {"12.JPG": 3, "45.JPG": 0}


def test_dhash_identical_images_zero_distance() -> None:
    """Verify dHash produces 0 Hamming distance for identical images."""
    arr = np.tile(np.arange(0, 64, dtype=np.uint8), (64, 1))
    img1 = Image.fromarray(arr, mode="L")
    img2 = Image.fromarray(arr.copy(), mode="L")
    h1 = compute_dhash(img1)
    h2 = compute_dhash(img2)
    assert hamming_distance(h1, h2) == 0
