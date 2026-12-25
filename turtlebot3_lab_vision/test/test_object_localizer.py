from types import SimpleNamespace

from builtin_interfaces.msg import Time

from turtlebot3_lab_vision.object_localizer_node import ObjectLocalizerNode


class RecordingPublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def _test_node(landmarks):
    return SimpleNamespace(
        _p=lambda _name: 'map',
        _confirmed=lambda: landmarks,
        _marker=ObjectLocalizerNode._marker,
        _as_dict=lambda _landmarks: {'frame': 'map', 'landmarks': []},
        _pub_markers=RecordingPublisher(),
        _pub_json=RecordingPublisher(),
        _pub_green=RecordingPublisher(),
        get_clock=lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(to_msg=lambda: Time(sec=1))),
    )


def test_publishes_confirmed_green_landmark_as_green_point():
    green = SimpleNamespace(
        id=1, kind='color', label='green', x=1.25, y=-0.5, count=5)
    red = SimpleNamespace(
        id=2, kind='color', label='red', x=2.0, y=3.0, count=5)
    text = SimpleNamespace(
        id=3, kind='text', label='What is this?', x=4.0, y=5.0, count=3)
    node = _test_node([green, red, text])

    ObjectLocalizerNode._publish(node)
    ObjectLocalizerNode._publish(node)

    assert len(node._pub_green.messages) == 2
    point = node._pub_green.messages[-1]
    assert point.header.frame_id == 'map'
    assert point.header.stamp.sec == 1
    assert point.point.x == 1.25
    assert point.point.y == -0.5


def test_does_not_publish_when_no_confirmed_green_landmark_exists():
    red = SimpleNamespace(
        id=1, kind='color', label='red', x=2.0, y=3.0, count=5)
    node = _test_node([red])

    ObjectLocalizerNode._publish(node)

    assert node._pub_green.messages == []


def test_color_detection_is_sent_to_landmark_localization():
    data = {
        'image_width': 640,
        'frame_id': 'camera',
        'stamp': {'sec': 1, 'nanosec': 0},
        'detections': [{
            'name': 'green', 'x': 100, 'y': 100, 'w': 40, 'h': 40,
            'area': 1600,
        }],
    }
    handled = []
    node = SimpleNamespace(
        _parse=lambda _msg, _key: data,
        _p=lambda name: {
            'min_aspect': 0.5,
            'min_fill': 0.6,
            'edge_margin_px': 5,
        }[name],
        _handle=lambda *args: handled.append(args),
    )

    ObjectLocalizerNode._on_colors(node, object())

    assert len(handled) == 1
    assert handled[0][:3] == ('color', 'green', 120.0)


def test_active_map_frame_replaces_non_map_target_frame():
    parameter_updates = []
    cleared = []
    node = SimpleNamespace(
        _p=lambda _name: 'odom',
        _map=SimpleNamespace(clear=lambda: cleared.append(True)),
        _dirty=True,
        set_parameters=parameter_updates.append,
        get_logger=lambda: SimpleNamespace(info=lambda _message: None),
    )

    ObjectLocalizerNode._on_map(
        node, SimpleNamespace(header=SimpleNamespace(frame_id='map')))

    assert parameter_updates[0][0].value == 'map'
    assert cleared == [True]
    assert node._dirty is False
