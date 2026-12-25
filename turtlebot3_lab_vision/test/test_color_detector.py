import numpy as np

from turtlebot3_lab_vision.color_detector import detect_colors


def test_finds_green_square():
    img = np.zeros((200, 200, 3), np.uint8)
    img[50:150, 50:150] = (0, 255, 0)  # BGR grün
    result = detect_colors(img)
    assert len(result) == 1
    assert result[0].name == 'green'