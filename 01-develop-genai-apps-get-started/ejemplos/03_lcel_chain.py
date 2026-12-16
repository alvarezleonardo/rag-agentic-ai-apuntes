"""03 - LCEL: cadenas con el operador | y composicion paralela.

Docs oficiales:
- https://docs.langchain.com/oss/python/langchain/models
- https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence
- https://reference.langchain.com/python/langchain-core/runnables/base/RunnableParallel
- https://reference.langchain.com/python/langchain-core/runnables/passthrough/RunnablePassthrough

LCEL (LangChain Expression Language): cada pieza es un Runnable con
invoke/stream/batch, y se encadenan con |.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

from modelo import obtener_modelo

llm = obtener_modelo(
    respuestas_fake=[
        "Un embedding es un vector numerico que representa el significado de un texto.",
        "Los embeddings permiten buscar por similitud semantica.",
        "Embedding: vector de numeros que captura significado.",
    ]
)

# --- 1. Cadena basica: prompt | llm | parser ---
prompt = ChatPromptTemplate.from_template("Explica en una frase que es {concepto}.")
cadena = prompt | llm | StrOutputParser()
print("invoke :", cadena.invoke({"concepto": "un embedding"}))

# batch: varias entradas a la vez
print("batch  :", cadena.batch([{"concepto": "un token"}, {"concepto": "un vector"}]))

# stream: la salida llega en fragmentos
print("stream : ", end="")
for trozo in cadena.stream({"concepto": "un embedding"}):
    print(trozo, end="", flush=True)
print()

# --- 2. RunnableParallel: varias ramas con la misma entrada ---
resumen = ChatPromptTemplate.from_template("Resume: {concepto}") | llm | StrOutputParser()
ejemplo = ChatPromptTemplate.from_template("Da un ejemplo de: {concepto}") | llm | StrOutputParser()
paralela = RunnableParallel(resumen=resumen, ejemplo=ejemplo)
print("parallel:", paralela.invoke({"concepto": "un embedding"}))

# --- 3. RunnablePassthrough: pasar la entrada sin tocar junto a otros calculos ---
# Un dict dentro de una cadena se convierte en RunnableParallel automaticamente.
cadena_con_entrada = {
    "concepto": RunnablePassthrough(),
    "largo": lambda texto: len(texto),
} | prompt | llm | StrOutputParser()
print("passthrough:", cadena_con_entrada.invoke("un embedding"))

# assign: agrega una clave calculada conservando el resto del dict
con_assign = RunnablePassthrough.assign(mayus=lambda d: d["concepto"].upper())
print("assign :", con_assign.invoke({"concepto": "rag"}))
