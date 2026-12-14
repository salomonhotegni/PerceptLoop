from dataclasses import replace

import numpy as np

from perceptloop.core import Detection
from perceptloop.pipeline import class_color, draw
from perceptloop.tracking import Track


def test_class_palette_uses_detector_names():
    colors = [class_color(label) for label in ("tv", "cup", "keyboard", "cell phone")]
    assert colors == [(128, 222, 74), (250, 165, 96), (36, 191, 251), (252, 132, 192)]
    assert class_color("Monitor") == colors[0]
    assert class_color("phone") == colors[3]
    assert class_color("custom item") == class_color("  CUSTOM  Item ")


def test_overlay_preserves_color_across_track_states():
    box = (50, 80, 240, 150)
    det = Detection(box, "cup", 0.94)
    track = Track(1, "cup", box, 0.94, True, True, 0, 0, 0)
    for item in (det, track, replace(track, id=2, observed=False)):
        image = np.zeros((200, 360, 3), np.uint8)
        draw(image, [item], "", {2: 87})
        assert tuple(image[110, 50]) == class_color("cup")
        assert tuple(image[75, 52]) == class_color("cup")
        assert not image[110, 100].any()


def test_label_moves_inside_frame_near_top_right():
    image = np.zeros((120, 220, 3), np.uint8)
    draw(image, [Detection((190, 2, 219, 90), "keyboard", 0.95)], "status")
    assert tuple(image[27, 216]) == class_color("keyboard")
    assert image[27:50, 100:190].any()
