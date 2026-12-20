"""Client for the AcademicCloud chat-completions API."""

from pathlib import Path

from openai import OpenAI


DEFAULT_API_KEY_FILE = '~/.config/turtlebot3_query_proc/api_key'
NO_QUESTION = 'ist keine Farge'

# Create this file locally with one API key; never commit the file.
SYSTEM = (
    'Du beantwortest Fragen, die per OCR von Schildern '
    'in einem Labor gelesen wurden. '
    'Der Text kann Erkennungsfehler enthalten; korrigiere sie sinngemäß. '
    'Antworte so kurz wie möglich (ein Wort, eine Zahl oder ein kurzer Satz). '
    f'Wenn der Text keine Frage ist, antworte exakt mit dem Text + {NO_QUESTION}.'
)


def load_api_key(path=DEFAULT_API_KEY_FILE):
    """Read the API key from a local, untracked file."""
    api_key = Path(path).expanduser().read_text(encoding='utf-8').strip()
    if not api_key:
        raise ValueError(f'API key file {path} is empty')
    return api_key


def ask_llm(text, model='meta-llama-3.1-8b-instruct',
            api_key_file=DEFAULT_API_KEY_FILE):
    """Send one OCR text to the configured LLM and return its answer."""
    client = OpenAI(
        api_key=load_api_key(api_key_file),
        base_url='https://chat-ai.academiccloud.de/v1',
        timeout=30.0,
        max_retries=0)
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=100,
        messages=[
            {'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': text},
        ])
    answer = response.choices[0].message.content
    if not answer or not answer.strip():
        raise ValueError('LLM returned an empty answer')
    return answer.strip()
