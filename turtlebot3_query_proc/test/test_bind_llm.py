from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from turtlebot3_query_proc import question_answer_node
from turtlebot3_query_proc.bind_llm import load_api_key


def test_load_api_key_strips_whitespace(tmp_path: Path):
    key_file = tmp_path / 'api_key'
    key_file.write_text('  test-key\n', encoding='utf-8')

    assert load_api_key(key_file) == 'test-key'


def test_load_api_key_rejects_empty_file(tmp_path: Path):
    key_file = tmp_path / 'api_key'
    key_file.write_text(' \n', encoding='utf-8')

    with pytest.raises(ValueError, match='is empty'):
        load_api_key(key_file)


def test_repeated_landmark_does_not_start_duplicate_worker(monkeypatch):
    workers = []

    class FakeThread:
        def __init__(self, **kwargs):
            workers.append(kwargs)

        def start(self):
            pass

    class FakeNode:
        _accept_document = (
            question_answer_node.QuestionAnswerNode._accept_document)
        _question_key = staticmethod(
            question_answer_node.QuestionAnswerNode._question_key)

        def __init__(self):
            self._lock = threading.Lock()
            self._cache = {}
            self._pending = set()
            self._sources = {}
            self._publish_answers = lambda: None

        def _answer_question(self, *args):
            pass

        @staticmethod
        def get_parameter(name):
            value = 'test' if name == 'model' else 'key-file'
            return SimpleNamespace(value=value)

    monkeypatch.setattr(
        question_answer_node.threading, 'Thread', FakeThread)
    node = FakeNode()
    first = {
        'frame': 'map',
        'landmarks': [{
            'id': 1, 'kind': 'text', 'label': 'What is this?',
            'x': 1.0, 'y': 2.0,
        }],
    }
    repeated = {
        'frame': 'map',
        'landmarks': [{
            'id': 2, 'kind': 'text', 'label': '  WHAT  is this? ',
            'x': 3.0, 'y': 4.0,
        }],
    }

    node._accept_document(first, 'topic')
    node._accept_document(repeated, 'topic')

    assert len(workers) == 1
    assert workers[0]['args'][0] == 'what is this?'
