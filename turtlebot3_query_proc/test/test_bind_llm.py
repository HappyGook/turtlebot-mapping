from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from turtlebot3_query_proc import bind_llm, question_answer_node
from turtlebot3_query_proc.bind_llm import (
    NO_QUESTION, is_no_question, load_api_key)


def test_load_api_key_strips_whitespace(tmp_path: Path):
    key_file = tmp_path / 'api_key'
    key_file.write_text('  test-key\n', encoding='utf-8')

    assert load_api_key(key_file) == 'test-key'


def test_load_api_key_rejects_empty_file(tmp_path: Path):
    key_file = tmp_path / 'api_key'
    key_file.write_text(' \n', encoding='utf-8')

    with pytest.raises(ValueError, match='is empty'):
        load_api_key(key_file)


def test_system_prompt_contains_expanded_no_question_marker():
    assert NO_QUESTION in bind_llm.SYSTEM
    assert '{NO_QUESTION}' not in bind_llm.SYSTEM


def test_ollama_backend_receives_configured_options(monkeypatch):
    calls = {}

    class FakeClient:
        def __init__(self, host, timeout):
            calls['host'] = host
            calls['timeout'] = timeout

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def chat(self, **kwargs):
            calls['chat'] = kwargs
            return SimpleNamespace(
                message=SimpleNamespace(content='Ja.'))

    monkeypatch.setattr(bind_llm.ollama, 'Client', FakeClient)

    answer = bind_llm.ask_llm(
        'Kannst du Deutsch?',
        model='qwen3.5:4b',
        api_key_file='/missing/key/file',
        backend='ollama',
        ollama_host='http://ollama-host:11434',
        think=False,
        num_predict=256,
        num_ctx=4096,
        temperature=0.1,
        request_timeout_s=90.0)

    assert answer == 'Ja.'
    assert calls['host'] == 'http://ollama-host:11434'
    assert calls['timeout'] == 90.0
    assert calls['chat']['think'] is False
    assert calls['chat']['options'] == {
        'num_predict': 256,
        'num_ctx': 4096,
        'temperature': 0.1,
    }


def test_openai_backend_uses_key_and_common_generation_options(
        monkeypatch, tmp_path: Path):
    calls = {}
    key_file = tmp_path / 'api_key'
    key_file.write_text('test-key', encoding='utf-8')

    class FakeClient:
        def __init__(self, **kwargs):
            calls['client'] = kwargs
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self.create))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        @staticmethod
        def create(**kwargs):
            calls['request'] = kwargs
            return SimpleNamespace(choices=[
                SimpleNamespace(message=SimpleNamespace(content='Ja.')),
            ])

    monkeypatch.setattr(bind_llm, 'OpenAI', FakeClient)

    answer = bind_llm.ask_llm(
        'Kannst du Deutsch?',
        model='test-model',
        api_key_file=key_file,
        backend='openai',
        openai_base_url='https://example.test/v1',
        num_predict=123,
        temperature=0.2,
        request_timeout_s=45.0)

    assert answer == 'Ja.'
    assert calls['client']['api_key'] == 'test-key'
    assert calls['client']['base_url'] == 'https://example.test/v1'
    assert calls['client']['timeout'] == 45.0
    assert calls['request']['max_tokens'] == 123
    assert calls['request']['temperature'] == 0.2


@pytest.mark.parametrize(
    'answer',
    [NO_QUESTION, f'This is a statement. {NO_QUESTION}.'],
)
def test_non_question_response_is_not_published_as_an_answer(
        monkeypatch, answer):
    published = []
    events = []

    class FakeNode:
        _answer_question = (
            question_answer_node.QuestionAnswerNode._answer_question)

        def __init__(self):
            self._lock = threading.Lock()
            self._stopping = threading.Event()
            self._cache = {}
            self._pending = {'this is a statement.'}

        def get_logger(self):
            return SimpleNamespace(
                error=lambda *_args: None,
                info=lambda message: events.append(('log', message)))

        def _publish_answers(self):
            published.append(True)

    def fake_ask_llm(*_args, **_kwargs):
        events.append(('request', None))
        return answer

    monkeypatch.setattr(question_answer_node, 'ask_llm', fake_ask_llm)
    node = FakeNode()

    node._answer_question(
        'this is a statement.', 'This is a statement.', 'model', 'key-file')

    assert node._cache == {'this is a statement.': None}
    assert node._pending == set()
    assert published == [True]
    assert events[0] == (
        'log', 'Starting LLM processing for question: This is a statement.')
    assert events[1] == ('request', None)


def test_question_marker_detection_keeps_normal_answers():
    assert is_no_question(NO_QUESTION)
    assert is_no_question(f'This is a statement. {NO_QUESTION}.')
    assert not is_no_question('The answer is 42.')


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
            values = {
                'model': 'qwen3.5:4b',
                'api_key_file': 'key-file',
                'llm_backend': 'ollama',
                'ollama_host': 'http://localhost:11434',
                'openai_base_url': 'http://localhost:11434/v1',
                'think': False,
                'num_predict': 256,
                'num_ctx': 4096,
                'temperature': 0.1,
                'request_timeout_s': 120.0,
            }
            return SimpleNamespace(value=values[name])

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
    assert workers[0]['args'][4] == {
        'backend': 'ollama',
        'ollama_host': 'http://localhost:11434',
        'openai_base_url': 'http://localhost:11434/v1',
        'think': False,
        'num_predict': 256,
        'num_ctx': 4096,
        'temperature': 0.1,
        'request_timeout_s': 120.0,
    }
