"""09 - NLP clasico (pipeline) vs LLM (tokens de subpalabra y prompting).

Docs oficiales:
- spaCy, rasgos linguisticos: https://spacy.io/usage/linguistic-features
- spaCy, modelos en espanol: https://spacy.io/models/es
- NLTK SnowballStemmer: https://www.nltk.org/api/nltk.stem.snowball.html
- tiktoken (tokenizador BPE de OpenAI): https://github.com/openai/tiktoken
- Tokenizacion de subpalabras (Hugging Face): https://huggingface.co/docs/transformers/tokenizer_summary
- JsonOutputParser: https://docs.langchain.com/oss/python/langchain/structured-output
- IBM, que es NLP: https://www.ibm.com/think/topics/natural-language-processing

Tres partes:
  A) Pipeline clasico con spaCy: tokens, lemma, POS y NER; y stemming (NLTK) vs lemma.
  B) Como parte el MISMO texto un tokenizador de LLM (BPE por subpalabras).
  C) NER por prompting (LangChain + JsonOutputParser) en lugar de un pipeline entrenado.
Con MODEL=fake la parte C devuelve una respuesta guionada: muestra la mecanica, no la calidad.

Requiere: pip install spacy nltk tiktoken
          python -m spacy download es_core_news_sm
"""
import sys

import spacy
import tiktoken
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from nltk.stem.snowball import SnowballStemmer

from modelo import obtener_modelo

try:
    nlp = spacy.load("es_core_news_sm")
except OSError:
    sys.exit("Falta el modelo: .venv/bin/python -m spacy download es_core_news_sm")

FRASES = [
    "guarda las llaves y el paraguas en mi mochila de viaje",
    "Lucía trabaja en IBM en Buenos Aires",
    "Ayer vino mi tía",  # "vino" = verbo (venir)
    "El vino llegó tarde",  # "vino" = sustantivo
]

# ---------------------------------------------------------------- A) spaCy
print("=== A) Pipeline clasico (spaCy es_core_news_sm) ===")
for frase in FRASES:
    doc = nlp(frase)
    print(f"\nFrase: {frase!r}")
    print(f"{'token':<12}{'lemma':<12}{'POS':<7}{'stop'}")
    for t in doc:
        print(f"{t.text:<12}{t.lemma_:<12}{t.pos_:<7}{t.is_stop}")
    print("Entidades:", [(e.text, e.label_) for e in doc.ents] or "ninguna")

print("\n--- Stemming (NLTK Snowball spanish) vs lemma (spaCy) ---")
stemmer = SnowballStemmer("spanish")
print(f"{'palabra':<12}{'stem':<12}{'lemma'}")
for palabra in ["corriendo", "corrieron", "niños", "universidad", "universo", "mejor"]:
    lemma = nlp(palabra)[0].lemma_
    print(f"{palabra:<12}{stemmer.stem(palabra):<12}{lemma}")

# ------------------------------------------------- B) tokens de un LLM (BPE)
print("\n=== B) Tokens de un LLM (tiktoken, BPE por subpalabras) ===")
texto = FRASES[0]
print(f"Texto: {texto!r}  ({len(texto.split())} palabras)")
for nombre in ["gpt2", "cl100k_base", "o200k_base"]:
    enc = tiktoken.get_encoding(nombre)
    ids = enc.encode(texto)
    print(f"{nombre:<12} {len(ids):>2} tokens: {[enc.decode([i]) for i in ids]}")
print("Mas tokens = mas costo y mas ventana de contexto consumida.")

# ------------------------------------------------------ C) NER por prompting
print("\n=== C) NER por prompting (LangChain + JsonOutputParser) ===")
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Extrae las entidades nombradas del texto. Responde solo un JSON con "
            'la forma {{"entidades": [{{"texto": "...", "tipo": "PER|ORG|LOC"}}]}}.',
        ),
        ("human", "{texto}"),
    ]
)
llm = obtener_modelo(
    respuestas_fake=[
        '{"entidades": [{"texto": "Lucía", "tipo": "PER"}, '
        '{"texto": "IBM", "tipo": "ORG"}, {"texto": "Buenos Aires", "tipo": "LOC"}]}'
    ]
)
cadena = prompt | llm | JsonOutputParser()
resultado = cadena.invoke({"texto": FRASES[1]})
print(f"Texto: {FRASES[1]!r}")
print("Entidades (LLM):", resultado["entidades"])
