"""02 - Few-shot prompting con ejemplos dentro del prompt.

Docs oficiales:
- https://reference.langchain.com/python/langchain-core/prompts/few_shot/FewShotPromptTemplate
- https://reference.langchain.com/python/langchain-core/prompts/few_shot/FewShotChatMessagePromptTemplate
- https://docs.langchain.com/oss/python/langchain/models

Few-shot: se le muestran al modelo pares entrada/salida de ejemplo para que
imite el formato y el criterio. El formateo corre offline; la parte final
invoca al modelo (MODEL=fake para usar uno simulado).
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    FewShotPromptTemplate,
    PromptTemplate,
)

from modelo import obtener_modelo

ejemplos = [
    {"texto": "Me encanto la pelicula, actuaciones geniales", "sentimiento": "positivo"},
    {"texto": "El servicio fue lento y la comida fria", "sentimiento": "negativo"},
    {"texto": "El paquete llego el martes", "sentimiento": "neutro"},
]

# --- Version 1: FewShotPromptTemplate (prompt de texto plano) ---
formato_ejemplo = PromptTemplate.from_template("Texto: {texto}\nSentimiento: {sentimiento}")
few_shot = FewShotPromptTemplate(
    examples=ejemplos,
    example_prompt=formato_ejemplo,
    prefix="Clasifica el sentimiento del texto como positivo, negativo o neutro.",
    suffix="Texto: {entrada}\nSentimiento:",
    input_variables=["entrada"],
)
print("=== FewShotPromptTemplate ===")
print(few_shot.format(entrada="Odio esperar tanto en la fila"))

# --- Version 2: FewShotChatMessagePromptTemplate (ejemplos como mensajes) ---
ejemplo_chat = ChatPromptTemplate.from_messages(
    [("human", "{texto}"), ("ai", "{sentimiento}")]
)
bloque_ejemplos = FewShotChatMessagePromptTemplate(
    examples=ejemplos, example_prompt=ejemplo_chat
)
prompt_chat = ChatPromptTemplate.from_messages(
    [
        ("system", "Clasifica el sentimiento: positivo, negativo o neutro."),
        bloque_ejemplos,
        ("human", "{entrada}"),
    ]
)
print("\n=== FewShotChatMessagePromptTemplate ===")
for m in prompt_chat.invoke({"entrada": "Odio esperar tanto en la fila"}).to_messages():
    print(f"[{m.type}] {m.content}")

# --- Uso con el modelo ---
llm = obtener_modelo(respuestas_fake=["negativo"])
cadena = prompt_chat | llm | StrOutputParser()
print("\nRespuesta del modelo:", cadena.invoke({"entrada": "Odio esperar tanto en la fila"}))
