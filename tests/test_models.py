import hashlib

import numpy as np
import pytest

from twinshield.core.weights import Weights, get_weights
from twinshield.core.yolox import decode, nms
from twinshield.utility.detection import average_precision

BOXES = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 70]], dtype=float)


def test_nms_keeps_best_of_each_group():
    assert nms(BOXES, np.array([0.6, 0.9, 0.3]), 0.5).tolist() == [1, 2]


def test_average_precision():
    truth = [BOXES[[0, 2]]]
    perfect = [(BOXES[[0, 2]], np.array([0.9, 0.8]))]
    half = [(BOXES[[0]], np.array([0.9]))]
    wrong_first = [(np.array([[90, 90, 99, 99], BOXES[0]]), np.array([0.9, 0.8]))]
    nothing = [(np.zeros((0, 4)), np.zeros(0))]
    assert average_precision(perfect, truth) == 1.0
    assert average_precision(half, truth) == 0.5
    assert average_precision(wrong_first, truth) == 0.25
    assert average_precision(nothing, truth) == 0.0


def test_one_person_is_counted_once():
    double = [(BOXES[[0, 0, 2]], np.array([0.9, 0.8, 0.7]))]
    assert average_precision(double, [BOXES[[0, 2]]]) == pytest.approx((1 + 2 / 3) / 2)


def test_frame_without_people():
    found = [(BOXES[[0]], np.array([0.5])), (BOXES[[0]], np.array([0.9]))]
    assert average_precision(found, [np.zeros((0, 4)), BOXES[[0]]]) == 1.0


def test_decode_puts_box_on_its_grid_cell():
    # size 32 gives 16 + 4 + 1 cells, cell 5 is column 1 and row 1 at stride 8
    output = np.zeros((21, 85))
    output[5, 4:6] = (0.5, 0.8)
    boxes, scores = decode(output, 32)
    assert boxes[5].tolist() == [4, 4, 12, 12]
    assert scores[5] == pytest.approx(0.4)


def test_weights_with_wrong_hash_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("TWINSHIELD_WEIGHTS", str(tmp_path / "cache"))
    remote = tmp_path / "model.bin"
    remote.write_bytes(b"model")
    digest = hashlib.sha256(b"model").hexdigest()
    good = Weights("model.bin", remote.as_uri(), digest)
    assert get_weights(good).read_bytes() == b"model"
    with pytest.raises(ValueError, match="hash"):
        get_weights(Weights("model.bin", remote.as_uri(), "0" * 64))
