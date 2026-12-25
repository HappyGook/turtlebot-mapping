"""Clients for Ollama chat and OpenAI-compatible chat-completions APIs."""

import math
from pathlib import Path

import httpx
import ollama
from openai import APITimeoutError, OpenAI, OpenAIError


# Create this file only for the OpenAI-compatible backend; never commit it.
DEFAULT_API_KEY_FILE = '~/.config/turtlebot3_query_proc/api_key'
DEFAULT_MODEL = 'qwen3.5:4b'
DEFAULT_OLLAMA_HOST = 'http://localhost:11434'
DEFAULT_OPENAI_BASE_URL = 'http://localhost:11434/v1'
DEFAULT_NUM_PREDICT = 96
DEFAULT_NUM_CTX = 2048
DEFAULT_REQUEST_TIMEOUT_S = 20.0
NO_QUESTION = '__NO_QUESTION__'

SYSTEM = (
    'Prüfe, ob der deutsche Satz eine Frage ist.'
    'Der Text kann fehlerhafte Zeichen und Wörter aufweisen, versuche diesen zu rekonstruieren.'
    'Fragezeichen können fehlen oder werden als 2 dargestellt. '
    'Fragen beginnen oft durch wieso, weshalb, warum, wer, wie, was eingeleitet.'
    
    f'Wenn keine Frage: antworte exakt mit "Das ist keine Frage." '
    
    'Wenn Frage: antworte direkt auf Deutsch in höchstens einem kurzen Satz.'
    'Wiederhole nicht die Frage alleine als Antwort. Nutze den Text als Kontext.'
    'Keine Einleitung, Erklärung, Denk-Schritte oder Wiederholung der Eingabe.'
    'Antworte schnell und immer mit Bezug auf die Frage.'
    'Beispiele: '
    '\n'
    'Text: "Das ist eine Frage." Antwort: "Das ist keine Frage."'
    '\n'
    'Text: "Was ist eine Frage?" Antwort: "Eine Frage ist eine mündliche oder schriftliche Äußerung, mit der man eine Antwort oder Information anfordert."'
)


def is_no_question(answer):
    """Recognize the no-question marker, optionally after OCR text."""
    normalized = ' '.join(answer.split()).casefold().rstrip(' .!?')
    marker = NO_QUESTION.casefold()
    return normalized == marker or normalized.endswith(f' {marker}')


def load_api_key(path=DEFAULT_API_KEY_FILE):
    """Read the API key from a local, untracked file."""
    api_key = Path(path).expanduser().read_text(encoding='utf-8').strip()
    if not api_key:
        raise ValueError(f'API key file {path} is empty')
    return api_key


class LLMRequestError(RuntimeError):
    """Raised when an LLM provider cannot complete a request."""


class LLMTimeoutError(LLMRequestError):
    """Raised when an LLM provider exceeds the configured request timeout."""


def ask_llm(
        text,
        model=DEFAULT_MODEL,
        api_key_file=DEFAULT_API_KEY_FILE,
        *,
        backend='ollama',
        ollama_host=DEFAULT_OLLAMA_HOST,
        openai_base_url=DEFAULT_OPENAI_BASE_URL,
        think=False,
        num_predict=DEFAULT_NUM_PREDICT,
        num_ctx=DEFAULT_NUM_CTX,
        temperature=0.1,
        request_timeout_s=DEFAULT_REQUEST_TIMEOUT_S):
    """Send OCR text to Ollama or an OpenAI-compatible chat API."""
    if backend not in ('ollama', 'openai'):
        raise ValueError("backend must be either 'ollama' or 'openai'")
    if (not isinstance(num_predict, int) or isinstance(num_predict, bool)
            or num_predict <= 0):
        raise ValueError('num_predict must be a positive integer')
    if (not isinstance(num_ctx, int) or isinstance(num_ctx, bool)
            or num_ctx <= 0):
        raise ValueError('num_ctx must be a positive integer')
    if (not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not math.isfinite(temperature)):
        raise ValueError('temperature must be a finite number')
    if (not isinstance(request_timeout_s, (int, float))
            or isinstance(request_timeout_s, bool)
            or not math.isfinite(request_timeout_s)
            or request_timeout_s <= 0):
        raise ValueError('request_timeout_s must be a positive finite number')

    messages = [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user', 'content': text},
    ]

    if backend == 'ollama':
        try:
            with ollama.Client(
                    host=ollama_host, timeout=request_timeout_s) as client:
                response = client.chat(
                    model=model,
                    messages=messages,
                    think=think,
                    options={
                        'num_predict': num_predict,
                        'num_ctx': num_ctx,
                        'temperature': temperature,
                    })
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f'Ollama request exceeded {request_timeout_s:g}s') from exc
        except (ollama.RequestError, ollama.ResponseError,
                ConnectionError) as exc:
            raise LLMRequestError(f'Ollama request failed: {exc}') from exc
        answer = response.message.content
    else:
        try:
            with OpenAI(
                    api_key=load_api_key(api_key_file),
                    base_url=openai_base_url,
                    timeout=request_timeout_s,
                    max_retries=0) as client:
                response = client.chat.completions.create(
                    model=model,
                    temperature=temperature,
                    max_tokens=num_predict,
                    messages=messages)
        except (APITimeoutError, httpx.TimeoutException) as exc:
            raise LLMTimeoutError(
                f'OpenAI-compatible request exceeded '
                f'{request_timeout_s:g}s') from exc
        except OpenAIError as exc:
            raise LLMRequestError(
                f'OpenAI-compatible request failed: {exc}') from exc
        answer = response.choices[0].message.content

    if not answer or not answer.strip():
        raise ValueError('LLM returned an empty answer')
    return answer.strip()
