"""01 - PromptTemplate y ChatPromptTemplate (solo formateo, corre OFFLINE).

Docs oficiales:
- https://docs.langchain.com/oss/python/langchain/models  (mensajes y prompts)
- https://reference.langchain.com/python/langchain-core/prompts/prompt/PromptTemplate
- https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate

Un prompt template es una plantilla con variables {entre_llaves} que se
rellenan en tiempo de ejecucion. No llama a ningun modelo.
"""
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

# --- PromptTemplate: una sola cadena de texto ---
plantilla = PromptTemplate.from_template(
    "Explica el concepto de {concepto} en {n} frases para un {publico}."
)
print("Variables:", plantilla.input_variables)
print(plantilla.format(concepto="RAG", n=2, publico="principiante"))

# invoke devuelve un StringPromptValue (lo que luego recibe el LLM)
valor = plantilla.invoke({"concepto": "embeddings", "n": 3, "publico": "estudiante"})
print(type(valor).__name__, "->", valor.to_string())

# partial: fijar variables de antemano
parcial = plantilla.partial(publico="programador junior")
print(parcial.format(concepto="LCEL", n=1))

# --- ChatPromptTemplate: lista de mensajes con roles ---
chat = ChatPromptTemplate.from_messages(
    [
        ("system", "Eres un asistente experto en {tema}. Responde en espanol."),
        ("human", "{pregunta}"),
    ]
)
mensajes = chat.invoke({"tema": "LangChain", "pregunta": "Que es una chain?"})
for m in mensajes.to_messages():
    print(f"[{m.type}] {m.content}")
