"""13 - LCEL en detalle (Runnable, secuencia, paralelo, fallbacks) y LCEL dentro de LangGraph.

Docs oficiales:
- Runnable: https://reference.langchain.com/python/langchain-core/runnables/base/Runnable
- RunnableSequence: https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence
- RunnableParallel: https://reference.langchain.com/python/langchain-core/runnables/base/RunnableParallel
- RunnableLambda: https://reference.langchain.com/python/langchain-core/runnables/base/RunnableLambda
- RunnablePassthrough / assign: https://reference.langchain.com/python/langchain-core/runnables/passthrough/RunnablePassthrough
- with_fallbacks: https://reference.langchain.com/python/langchain-core/runnables/base/Runnable/with_fallbacks
- with_retry: https://reference.langchain.com/python/langchain-core/runnables/base/Runnable/with_retry
- LangGraph (grafo de estados): https://docs.langchain.com/oss/python/langgraph/graph-api
- LangGraph overview: https://docs.langchain.com/oss/python/langgraph/overview

Cinco partes:
  A) La misma cadena con RunnableSequence y con |, y el tipo que fluye en cada paso.
  B) RunnableParallel: el error de un dict pelado (no tiene .invoke), la forma correcta,
     la trampa de `{...} | {...}` y el tiempo paralelo vs secuencial.
  C) RunnablePassthrough.assign + itemgetter (patron tipico de RAG).
  D) with_fallbacks (y with_retry): un paso que falla cae a otro.
  E) LangGraph minimo: dos nodos (clasificar -> responder) con arista condicional; cada
     nodo ejecuta una cadena LCEL por dentro.
Con MODEL=fake todo corre sin red; la latencia de la parte B se simula con time.sleep.
"""
import time
from operator import itemgetter
from typing import Literal, TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSequence,
)
from langgraph.graph import END, START, StateGraph

from modelo import obtener_modelo

parser = StrOutputParser()


def titulo(texto):
    print(f"\n=== {texto} ===")


# ---------------------------------------------------------------------------
# A) RunnableSequence vs operador |, y tipos en cada paso
# ---------------------------------------------------------------------------
titulo("A) RunnableSequence vs |")
llm_a = obtener_modelo(["Un embedding es un vector que representa significado."])
prompt_a = ChatPromptTemplate.from_template("Explica en una frase que es {concepto}.")

con_pipe = prompt_a | llm_a | parser
con_clase = RunnableSequence(prompt_a, llm_a, parser)
print("clase con |     :", type(con_pipe).__name__, "con", len(con_pipe.steps), "pasos")
print("clase explicita :", type(con_clase).__name__, "con", len(con_clase.steps), "pasos")
print("son equivalentes:", con_pipe == con_clase)

# Tipo que sale de cada paso (la salida de uno es la entrada del siguiente)
entrada = {"concepto": "un embedding"}
valor = prompt_a.invoke(entrada)
print("prompt  ->", type(valor).__name__)
mensaje = llm_a.invoke(valor)
print("llm     ->", type(mensaje).__name__)
texto = parser.invoke(mensaje)
# En langchain-core 1.x el parser devuelve un TextAccessor, una subclase de str
print("parser  ->", type(texto).__name__, "| es str:", isinstance(texto, str), "|", texto)
print("cadena completa:", con_pipe.invoke(entrada) == con_clase.invoke(entrada))

# ---------------------------------------------------------------------------
# B) RunnableParallel y coercion de dicts
# ---------------------------------------------------------------------------
titulo("B) RunnableParallel")


def simular_latencia(x):
    """Pausa de 0.3 s para que se note la diferencia paralelo vs secuencial."""
    time.sleep(0.3)
    return x


latencia = RunnableLambda(simular_latencia)


def rama(instruccion, respuesta):
    # Un modelo fake por rama: con uno compartido el orden de las respuestas dependeria
    # de que hilo llega primero.
    p = ChatPromptTemplate.from_template(instruccion + ": {texto}")
    return p | latencia | obtener_modelo([respuesta]) | parser


resumen = rama("Resume", "Resumen: el envio demoro pero el equipo anda bien.")
traduccion = rama("Traduce al ingles", "The product arrived late but it works.")
sentimiento = rama("Clasifica el sentimiento", "mixto")

# El ejemplo de la clase asigna un dict pelado a `chain` y llama .invoke: un dict de
# Python no tiene .invoke.
chain_mal = {"summary": resumen, "translation": traduccion, "sentiment": sentimiento}
try:
    chain_mal.invoke({"texto": "El envio demoro pero el equipo anda bien."})
except AttributeError as e:
    print("dict pelado ->", type(e).__name__ + ":", e)

# Forma 1: envolverlo explicitamente
chain = RunnableParallel(chain_mal)
print("explicito  :", type(chain).__name__)

# Forma 2: el dict se convierte solo al componerlo con | junto a un Runnable
chain_coercion = RunnableLambda(lambda x: x) | chain_mal
print("con |      :", type(chain_coercion).__name__, "-> ultimo paso:", type(chain_coercion.last).__name__)

# Trampa: dict | dict es la union de diccionarios de Python, no una cadena
unido = {"a": 1} | {"b": 2}
print("dict | dict:", type(unido).__name__, unido)

entrada_b = {"texto": "El envio demoro pero el equipo anda bien."}
t0 = time.perf_counter()
resultado = chain.invoke(entrada_b)
t_par = time.perf_counter() - t0
print("resultado  :", resultado)

t0 = time.perf_counter()
for r in (resumen, traduccion, sentimiento):
    r.invoke(entrada_b)
t_sec = time.perf_counter() - t0
print(f"3 ramas en paralelo: {t_par:.2f} s | una tras otra: {t_sec:.2f} s")

# batch: tambien corre las entradas en paralelo (hilos); max_concurrency lo limita
entradas = [{"texto": f"opinion {i}"} for i in range(4)]
t0 = time.perf_counter()
rama("Clasifica", "ok").batch(entradas)
t_batch = time.perf_counter() - t0
t0 = time.perf_counter()
rama("Clasifica", "ok").batch(entradas, config={"max_concurrency": 1})
t_batch1 = time.perf_counter() - t0
print(f"batch de 4: {t_batch:.2f} s | con max_concurrency=1: {t_batch1:.2f} s")

# ---------------------------------------------------------------------------
# C) RunnablePassthrough.assign + itemgetter (patron de RAG)
# ---------------------------------------------------------------------------
titulo("C) assign + itemgetter")
BASE = {
    "envio": "El envio demora 3 a 5 dias habiles.",
    "devolucion": "Se acepta devolucion dentro de 30 dias.",
}


def buscar(pregunta):
    """Retriever de juguete: devuelve los textos cuya clave aparece en la pregunta."""
    return [txt for clave, txt in BASE.items() if clave in pregunta.lower()]


retriever = RunnableLambda(buscar)
llm_c = obtener_modelo(["Demora de 3 a 5 dias habiles."])
prompt_c = ChatPromptTemplate.from_template("Contexto:\n{contexto}\n\nPregunta: {pregunta}\nRespuesta:")

# El dict arma las variables del prompt: itemgetter saca la pregunta del dict de entrada y
# la manda al retriever; la otra rama la deja pasar. Es un RunnableParallel por coercion.
rag = (
    {
        "contexto": itemgetter("pregunta") | retriever | (lambda docs: "\n".join(docs)),
        "pregunta": itemgetter("pregunta"),
    }
    | prompt_c
    | llm_c
    | parser
)
print("rag      :", rag.invoke({"pregunta": "Cuanto demora el envio?"}))

# assign conserva las claves de entrada y agrega las calculadas
con_assign = RunnablePassthrough.assign(
    n_docs=lambda d: len(buscar(d["pregunta"])),
    pregunta_mayus=itemgetter("pregunta") | RunnableLambda(str.upper),
)
print("assign   :", con_assign.invoke({"pregunta": "devolucion y envio"}))
# Un RunnablePassthrough() solo copia la entrada
print("passthru :", RunnablePassthrough().invoke("tal cual"))

# ---------------------------------------------------------------------------
# D) with_fallbacks y with_retry
# ---------------------------------------------------------------------------
titulo("D) with_fallbacks / with_retry")


def modelo_caido(_):
    raise ConnectionError("el modelo principal no responde")


principal = RunnableLambda(modelo_caido)
respaldo = RunnableLambda(lambda x: f"[respaldo] respuesta para: {x}")
robusta = principal.with_fallbacks([respaldo])
print("tipo     :", type(robusta).__name__)
print("fallback :", robusta.invoke("hola"))

intentos = {"n": 0}


def inestable(x):
    intentos["n"] += 1
    if intentos["n"] < 3:
        raise TimeoutError("timeout simulado")
    return f"ok en el intento {intentos['n']}: {x}"


# wait_exponential_jitter=False: sin espera entre reintentos, para que el ejemplo sea rapido
con_retry = RunnableLambda(inestable).with_retry(stop_after_attempt=3, wait_exponential_jitter=False)
print("retry    :", con_retry.invoke("datos"), "| tipo:", type(con_retry).__name__)

# ---------------------------------------------------------------------------
# E) LangGraph: nodos que ejecutan cadenas LCEL
# ---------------------------------------------------------------------------
titulo("E) LangGraph con LCEL dentro de los nodos")


class Estado(TypedDict, total=False):
    texto: str
    categoria: str
    respuesta: str


# Cadenas LCEL: cada una es un Runnable que vive dentro de un nodo.
# Con MODEL=fake el clasificador responde en ciclo: queja, consulta, queja, ...
clasificador = (
    ChatPromptTemplate.from_template(
        "Clasifica el mensaje como 'queja' o 'consulta'. Responde solo la palabra.\nMensaje: {texto}"
    )
    | obtener_modelo(["queja", "consulta"])
    | parser
    | RunnableLambda(lambda s: s.strip().lower())
)
redactor = (
    ChatPromptTemplate.from_template("Responde con amabilidad a esta {categoria}: {texto}")
    | obtener_modelo(["Gracias por escribirnos, te respondemos hoy mismo."])
    | parser
)


# Un nodo es una funcion estado -> actualizacion parcial del estado
def nodo_clasificar(estado: Estado) -> dict:
    return {"categoria": clasificador.invoke({"texto": estado["texto"]})}


def nodo_responder(estado: Estado) -> dict:
    return {"respuesta": redactor.invoke(estado)}  # el estado ya tiene texto y categoria


def nodo_escalar(estado: Estado) -> dict:
    return {"respuesta": "Derivado a un agente humano."}


def elegir_ruta(estado: Estado) -> Literal["escalar", "responder"]:
    return "escalar" if estado["categoria"] == "queja" else "responder"


grafo = StateGraph(Estado)
grafo.add_node("clasificar", nodo_clasificar)
grafo.add_node("responder", nodo_responder)
grafo.add_node("escalar", nodo_escalar)
grafo.add_edge(START, "clasificar")
grafo.add_conditional_edges("clasificar", elegir_ruta, ["responder", "escalar"])
grafo.add_edge("responder", END)
grafo.add_edge("escalar", END)
app = grafo.compile()
print("tipo del grafo compilado:", type(app).__name__, "(tambien es un Runnable: invoke/stream/batch)")

for mensaje_usuario in ["Mi pedido llego roto y nadie me contesta", "Cuanto cuesta el envio?"]:
    print(" ", mensaje_usuario, "->", app.invoke({"texto": mensaje_usuario}))

print("pasos del primer mensaje (stream_mode='updates'):")
for paso in app.stream({"texto": "Esto esta mal"}, stream_mode="updates"):
    print("  ", paso)
