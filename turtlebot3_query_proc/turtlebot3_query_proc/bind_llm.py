import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["SAIA_API_KEY"],          # TODO: CHANGE TO API KEY LOCALLY
    base_url="https://chat-ai.academiccloud.de/v1",
)

SYSTEM = (
    "Du beantwortest Fragen, die per OCR von Schildern in einem Labor gelesen wurden. "
    "Der Text kann Erkennungsfehler enthalten; korrigiere sie sinngemäß. "
    "Antworte so kurz wie möglich (ein Wort, eine Zahl oder ein kurzer Satz). "
    "Wenn der Text keine Frage ist, antworte mit: '[Vermuteter Text] ist keine Frage'."
)

def ask_llm(text: str, model: str = "meta-llama-3.1-8b-instruct") -> str:
    r = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=100,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text},
        ],
    )
    return r.choices[0].message.content.strip()