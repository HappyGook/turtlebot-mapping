"""Client for the AcademicCloud chat-completions API."""

from pathlib import Path

from openai import OpenAI


DEFAULT_API_KEY_FILE = '~/.config/turtlebot3_query_proc/api_key'
NO_QUESTION = '__NO_QUESTION__'

# Create this file locally with one API key; never commit the file.
SYSTEM = (
    'Du beantwortest Fragen, die per OCR von Schildern '
    'in einem Labor gelesen wurden. '
    'Der Text kann Erkennungsfehler enthalten; korrigiere sie sinngemäß. '
    'Wenn der Text keine Frage enthält, antworte ausschließlich mit '
    f'{NO_QUESTION}. '
    'Beantworte erkannte Fragen so kurz wie möglich (ein Wort, eine Zahl '
    'oder ein kurzer Satz).'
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


def ask_llm(text, model='qwen3:0.6b',
            api_key_file=DEFAULT_API_KEY_FILE):
    """Send one OCR text to the configured LLM and return its answer."""
    client = OpenAI(
        api_key=load_api_key(api_key_file),
        base_url='http://localhost:11434/v1',
        timeout=30.0,
        max_retries=0)
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=512,
        messages=[
            {'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': text},
        ])
    answer = response.choices[0].message.content
    if not answer or not answer.strip():
        raise ValueError('LLM returned an empty answer')
    return answer.strip()

'''
Test / View local LLMs:
- http://127.0.0.1:11434/api/tags
- http://127.0.0.1:11434/v1/models
'''