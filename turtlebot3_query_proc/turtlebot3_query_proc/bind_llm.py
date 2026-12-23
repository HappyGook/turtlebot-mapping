"""Client for the AcademicCloud chat-completions API."""

from pathlib import Path

from openai import OpenAI


DEFAULT_API_KEY_FILE = '~/.config/turtlebot3_query_proc/api_key'
NO_QUESTION = '__NO_QUESTION__'

# Create this file locally with one API key; never commit the file.
SYSTEM = (
    "Du bist ein Text-Verarbeitungssystem. Du erhältst per OCR erkannten Text.\n"
    "\n"
    "Aufgabe:\n"
    "1. Beseitige OCR-Fehler (Fehlzeichen, Trennungen, Groß-/Kleinschreibung).\n"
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
    "Ausgabe: Eine mündliche oder schriftliche Äußerung, mit der man eine Antwort oder Information anfordert.\n"
    "\n"
    "Eingabe: Die Rechnung beträgt 50 Euro. Wie viel kostet sie?\n"
    "Ausgabe: 50 Euro.\n"
    "\n"
    "Eingabe: Wer war Napoleon?\n"
    "Ausgabe: Napoleon Bonaparte war ein französischer General und Kaiser, der Frankreich von 1804 bis 1814 regierte.\n"
    "\n"
    "Eingabe: Was ist eine Frage\n"
    "Ausgabe: Eine mündliche oder schriftliche Äußerung, mit der man eine Antwort oder Information anfordert."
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


def ask_llm(text, model='qwen3.5:4b',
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