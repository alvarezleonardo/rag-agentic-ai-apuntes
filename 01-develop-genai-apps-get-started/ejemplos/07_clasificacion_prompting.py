"""07 - Clasificacion de sentimiento: zero-shot vs few-shot.

Docs oficiales:
- https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate
- https://reference.langchain.com/python/langchain-core/prompts/few_shot/FewShotChatMessagePromptTemplate
- https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence
- https://docs.langchain.com/oss/python/langchain/models

Prompting = usar el modelo sin entrenarlo: la tarea se describe en el prompt.
- Zero-shot: solo la instruccion.
- Few-shot: instruccion + ejemplos entrada/salida dentro del prompt.
En ambos casos no se actualiza ningun peso (a diferencia del fine-tuning).
Con MODEL=fake las respuestas estan guionadas: muestra la mecanica, no la calidad.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)

from modelo import obtener_modelo

INSTRUCCION = (
    "Clasifica el sentimiento de la resena como positivo, negativo o neutro. "
    "Responde solo con una palabra."
)
resenas = [
    "El servicio fue lento y la comida llego fria.",
    "Me encanto la pelicula, actuaciones geniales.",
    "El paquete llego el martes.",
]

# --- Zero-shot: solo instruccion ---
prompt_zero = ChatPromptTemplate.from_messages(
    [("system", INSTRUCCION), ("human", "{resena}")]
)

# --- Few-shot: instruccion + ejemplos como pares human/ai ---
ejemplos = [
    {"resena": "Entrega rapida y todo funciona perfecto", "sentimiento": "positivo"},
    {"resena": "Producto defectuoso, no funciona", "sentimiento": "negativo"},
    {"resena": "La reunion es a las tres", "sentimiento": "neutro"},
]
ejemplo_chat = ChatPromptTemplate.from_messages(
    [("human", "{resena}"), ("ai", "{sentimiento}")]
)
prompt_few = ChatPromptTemplate.from_messages(
    [
        ("system", INSTRUCCION),
        FewShotChatMessagePromptTemplate(examples=ejemplos, example_prompt=ejemplo_chat),
        ("human", "{resena}"),
    ]
)

# Modelo falso: devuelve en ciclo estas respuestas (3 zero-shot, luego 3 few-shot)
llm = obtener_modelo(
    respuestas_fake=["negativo", "positivo", "neutro", "negativo", "positivo", "neutro"]
)

for nombre, prompt in [("zero-shot", prompt_zero), ("few-shot", prompt_few)]:
    print(f"=== {nombre} (mensajes enviados para la 1a resena) ===")
    for m in prompt.invoke({"resena": resenas[0]}).to_messages():
        print(f"[{m.type}] {m.content}")
    cadena = prompt | llm | StrOutputParser()  # LCEL
    print(f"--- resultados {nombre} ---")
    for r in resenas:
        print(f"{r!r} -> {cadena.invoke({'resena': r}).strip()}")
    print()
