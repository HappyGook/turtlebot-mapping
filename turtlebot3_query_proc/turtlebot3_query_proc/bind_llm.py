"""Clients for Ollama chat and OpenAI-compatible chat-completions APIs."""

import math
from pathlib import Path

import httpx
import ollama
from openai import OpenAI, OpenAIError


# Create this file only for the OpenAI-compatible backend; never commit it.
DEFAULT_API_KEY_FILE = '~/.config/turtlebot3_query_proc/api_key'
DEFAULT_MODEL = 'qwen3.5:4b'
DEFAULT_OLLAMA_HOST = 'http://localhost:11434'
DEFAULT_OPENAI_BASE_URL = 'http://localhost:11434/v1'
NO_QUESTION = '__NO_QUESTION__'

SYSTEM = (
    "Du bist ein Text-Verarbeitungssystem. "
    "Du erhältst per OCR erkannten Text.\n"
    "\n"
    "Aufgabe:\n"
    "1. Beseitige OCR-Fehler (Fehlzeichen, Trennungen, "
    "Groß-/Kleinschreibung).\n"
    "2. Entscheide, ob der Text eine Frage enthält.\n"
    "3. Falls Frage → antworte kurz und präzise.\n"
    "   Nutze den gegebenen Text als Kontext, falls relevant.\n"
    "4. Falls keine Frage → gib exakt {NO_QUESTION} aus.\n"
    "\n"
    "Hinweise zur Frage-Erkennung:\n"
    "- Fragezeichen am Ende (kann durch OCR fehlen)\n"
    "- W-Wörter: wer, was, wie, wo, wann, warum, welche, wie viel\n"
    "- Satzumsetzung (Verb vor Subjekt), z. B. 'Kannst du ...?'\n"
    "- Diese Hinweise sind Anhaltspunkte, keine starren Regeln.\n"
    "\n"
    "Regeln:\n"
    "- Gib NUR die Antwort oder {NO_QUESTION} aus, ohne Einleitungen.\n"
    "- Antworte auf Deutsch.\n"
    "- Wiederhole die Frage nicht.\n"
    "- Gib {NO_QUESTION} exakt so aus, ohne Anführungszeichen.\n"
    "\n"
    "Beispiele:\n"
    "\n"
    "Eingabe: Das ist eine Frage.\n"
    "Ausgabe: {NO_QUESTION}\n"
    "\n"
    "Eingabe: Was ist eine Frage?\n"
    "Ausgabe: Eine mündliche oder schriftliche Äußerung, mit der man "
    "eine Antwort oder Information anfordert.\n"
    "\n"
    "Eingabe: Die Rechnung beträgt 50 Euro. Wie viel kostet sie?\n"
    "Ausgabe: 50 Euro.\n"
    "\n"
    "Eingabe: Wer war Napoleon?\n"
    "Ausgabe: Napoleon Bonaparte war ein französischer General und Kaiser, "
    "der Frankreich von 1804 bis 1814 regierte.\n"
    "\n"
    "Eingabe: Was ist eine Frage\n"
    "Ausgabe: Eine mündliche oder schriftliche Äußerung, mit der man "
    "eine Antwort oder Information anfordert.\n"
).format(NO_QUESTION=NO_QUESTION)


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


def ask_llm(
        text,
        model=DEFAULT_MODEL,
        api_key_file=DEFAULT_API_KEY_FILE,
        *,
        backend='ollama',
        ollama_host=DEFAULT_OLLAMA_HOST,
        openai_base_url=DEFAULT_OPENAI_BASE_URL,
        think=False,
        num_predict=256,
        num_ctx=4096,
        temperature=0.1,
        request_timeout_s=120.0):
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
        except (ollama.RequestError, ollama.ResponseError,
                ConnectionError, httpx.TimeoutException) as exc:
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
        except OpenAIError as exc:
            raise LLMRequestError(
                f'OpenAI-compatible request failed: {exc}') from exc
        answer = response.choices[0].message.content

    if not answer or not answer.strip():
        raise ValueError('LLM returned an empty answer')
    return answer.strip()
