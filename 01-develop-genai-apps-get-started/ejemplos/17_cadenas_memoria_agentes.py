"""17 - Cadenas con salidas intermedias, memoria y agente de datos seguro.

Docs oficiales:
- Agentes (bucle, recursion_limit, middleware): https://docs.langchain.com/oss/python/langchain/agents
- Memoria de corto plazo (checkpointer, thread_id, recortar, resumir):
  https://docs.langchain.com/oss/python/langchain/short-term-memory
- Tools: https://docs.langchain.com/oss/python/langchain/tools
- Guia de migracion a v1 (chains viejas -> langchain-classic):
  https://docs.langchain.com/oss/python/migrate/langchain-v1
- RunnablePassthrough.assign: https://reference.langchain.com/python/langchain-core/runnables/passthrough/RunnablePassthrough
- RunnableWithMessageHistory: https://reference.langchain.com/python/langchain-core/runnables/history/RunnableWithMessageHistory
- trim_messages: https://reference.langchain.com/python/langchain-core/messages/utils/trim_messages
- ModelCallLimitMiddleware: https://reference.langchain.com/python/langchain/agents/middleware/model_call_limit/ModelCallLimitMiddleware
- create_pandas_dataframe_agent (langchain-experimental, archivado; no se usa aqui):
  https://reference.langchain.com/python/langchain-experimental/agents/agent_toolkits/pandas/base/create_pandas_dataframe_agent

Tres partes, todas con MODEL=fake (sin red ni claves, sin paquetes fuera de requirements.txt):
  A) Cadena de 3 pasos (ubicacion -> plato -> receta -> tiempo). Con `|` simple solo queda la
     ultima salida; con RunnablePassthrough.assign se conservan las cuatro. Si esta instalado
     langchain-classic (llega como dependencia de langchain-community) se corre ademas la version
     vieja (LLMChain + SequentialChain) para comparar.
  B) Memoria. B1: a mano, con InMemoryChatMessageHistory (leer antes, escribir despues) y recorte
     con trim_messages; se imprime lo que recibe el modelo en el turno 2. B2: la via actual,
     create_agent + InMemorySaver con dos thread_id distintos (conversaciones aisladas).
  C) Agente de datos SEGURO sobre una tabla chica (lista de dicts, sin pandas): tools de solo
     lectura con operaciones y columnas en lista blanca, en vez de ejecutar codigo que escribe el
     modelo (como hace create_pandas_dataframe_agent). Un pedido invalido es rechazado por la tool
     y el error vuelve al modelo como ToolMessage.

Con MODEL=fake las respuestas estan guionadas y el modelo no mira los mensajes: se ve la mecanica,
no la calidad. Con un modelo real (p. ej. MODEL=ollama:llama3.2) la parte C necesita tool calling.
"""
import warnings

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage, trim_messages
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from modelo import obtener_modelo

PASOS = [
    ("meal", "Dime el plato tipico de {location}. Responde solo con el nombre del plato.", "Pizza napolitana"),
    ("recipe", "Escribe una receta breve para preparar: {meal}.", "Masa, salsa de tomate y mozzarella."),
    ("time", "Segun esta receta, cuantos minutos de coccion lleva?\n{recipe}", "12 minutos"),
]


def paso(plantilla, respuesta, vistos, nombre):
    """prompt -> (espia) -> modelo -> texto. El espia guarda el prompt que recibe el modelo."""
    def espiar(valor):
        vistos[nombre] = valor.to_string()
        return valor

    return (ChatPromptTemplate.from_template(plantilla) | RunnableLambda(espiar)
            | obtener_modelo(respuestas_fake=[respuesta]) | StrOutputParser())


# ---------------------------------------------------------------------------
print("=== A) Cadena de 3 pasos: `|` simple vs assign ===")
vistos = {}
p1, p2, p3 = (paso(pl, r, vistos, n) for n, pl, r in PASOS)

# `|` simple: la salida de cada paso REEMPLAZA a la entrada; solo llega la ultima.
simple = RunnableParallel(meal=p1) | RunnableParallel(recipe=p2) | p3
print("`|` simple     ->", repr(simple.invoke({"location": "Napoles"})))

# assign: conserva las claves de entrada y suma la nueva en cada paso.
vistos.clear()
con_assign = (RunnablePassthrough.assign(meal=p1)
              | RunnablePassthrough.assign(recipe=p2)
              | RunnablePassthrough.assign(time=p3))
print("assign         ->", con_assign.invoke({"location": "Napoles"}))
print("prompt que llego al paso 3:", repr(vistos["time"]))

try:
    from langchain_classic.chains import LLMChain, SequentialChain, SimpleSequentialChain
    from langchain_core.language_models.fake import FakeListLLM
    from langchain_core.prompts import PromptTemplate

    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        llm_viejo = FakeListLLM(responses=[r for _, _, r in PASOS])
        cadenas = [LLMChain(llm=llm_viejo, prompt=PromptTemplate.from_template(pl), output_key=n) for n, pl, _ in PASOS]
        completa = SequentialChain(chains=cadenas, input_variables=["location"],
                                   output_variables=["meal", "recipe", "time"])
        print("SequentialChain->", completa.invoke({"location": "Napoles"}))
        llm_viejo.i = 0
        print("SimpleSequential->", SimpleSequentialChain(chains=cadenas).invoke({"input": "Napoles"}))
    for a in {(w.category.__name__, str(w.message)) for w in avisos}:
        print("aviso:", a[0], "-", a[1][:110])
except ImportError:
    print("(langchain-classic no esta instalado: se omite la version vieja)")

# ---------------------------------------------------------------------------
print("\n=== B1) Memoria manual: leer antes, escribir despues ===")
with warnings.catch_warnings(record=True) as avisos:
    warnings.simplefilter("always")
    historia = InMemoryChatMessageHistory()   # solo ALMACENA mensajes; no los agrega al prompt
for a in {str(w.message)[:75] for w in avisos}:
    print("aviso:", a)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente breve."),
    MessagesPlaceholder("historial"),
    ("human", "{pregunta}"),
])
llm = obtener_modelo(respuestas_fake=["Hola Ana.", "Te llamas Ana."])


def turno(pregunta):
    mensajes = prompt.invoke({"historial": historia.messages, "pregunta": pregunta}).to_messages()  # 1) leer
    print(f"  el modelo recibe {len(mensajes)} mensajes:", [f"{m.type}:{m.content}" for m in mensajes])
    respuesta = llm.invoke(mensajes)
    historia.add_messages([HumanMessage(pregunta), respuesta])                                       # 2) escribir
    return respuesta.content


print("turno 1:", turno("Me llamo Ana."))
print("turno 2:", turno("Como me llamo?"))

# El historial crece en cada llamada y consume ventana de contexto. Una forma de acotarlo.
recortado = trim_messages(historia.messages, max_tokens=2, token_counter=len, strategy="last", start_on="human")
print("recortado a los ultimos 2:", [f"{m.type}:{m.content}" for m in recortado])

print("\n=== B2) Via actual: create_agent + InMemorySaver + thread_id ===")
agente = create_agent(obtener_modelo(respuestas_fake=["Hola Ana.", "Te llamas Ana.", "Hola Beto."]),
                      tools=[], checkpointer=InMemorySaver())
hilo_a = {"configurable": {"thread_id": "ana"}}
hilo_b = {"configurable": {"thread_id": "beto"}}
agente.invoke({"messages": [{"role": "user", "content": "Me llamo Ana."}]}, hilo_a)
agente.invoke({"messages": [{"role": "user", "content": "Como me llamo?"}]}, hilo_a)
agente.invoke({"messages": [{"role": "user", "content": "Me llamo Beto."}]}, hilo_b)
for nombre, hilo in (("ana", hilo_a), ("beto", hilo_b)):
    msgs = agente.get_state(hilo).values["messages"]
    print(f"hilo {nombre}: {len(msgs)} mensajes ->", [f"{m.type}:{m.content}" for m in msgs])

# ---------------------------------------------------------------------------
print("\n=== C) Agente de datos seguro (tools acotadas, solo lectura) ===")
TABLA = [
    {"ciudad": "Rosario", "producto": "yerba", "unidades": 120, "precio": 3500.0},
    {"ciudad": "Rosario", "producto": "mate", "unidades": 40, "precio": 8200.0},
    {"ciudad": "Cordoba", "producto": "yerba", "unidades": 90, "precio": 3600.0},
    {"ciudad": "Cordoba", "producto": "termo", "unidades": 25, "precio": 21000.0},
    {"ciudad": "Salta", "producto": "mate", "unidades": 60, "precio": 7900.0},
]
COLUMNAS_NUMERICAS = ("unidades", "precio")
COLUMNAS_FILTRO = ("ciudad", "producto")
OPERACIONES = {
    "suma": sum,
    "promedio": lambda xs: sum(xs) / len(xs),
    "maximo": max,
    "minimo": min,
    "cantidad": len,
}


@tool
def consultar_ventas(operacion: str, columna: str, filtro_columna: str = "", filtro_valor: str = "") -> str:
    """Calcula un valor sobre la tabla de ventas (solo lectura).

    La tabla tiene 4 columnas: ciudad (texto), producto (texto), unidades (numero) y precio (numero).
    Args:
        operacion: una de suma, promedio, maximo, minimo, cantidad.
        columna: columna numerica a operar: unidades o precio.
        filtro_columna: opcional; ciudad o producto. Dejar vacio para usar todas las filas.
        filtro_valor: valor a igualar en filtro_columna (sin distinguir mayusculas), p. ej. Rosario.
    Si el pedido no es valido la herramienta devuelve un texto que empieza con ERROR y explica que corregir.
    """
    if operacion not in OPERACIONES:
        return f"ERROR: operacion '{operacion}' no permitida. Opciones: {', '.join(OPERACIONES)}."
    if columna not in COLUMNAS_NUMERICAS:
        return f"ERROR: columna '{columna}' no permitida. Opciones: {', '.join(COLUMNAS_NUMERICAS)}."
    filas = TABLA
    if filtro_columna:
        if filtro_columna not in COLUMNAS_FILTRO:
            return f"ERROR: no se puede filtrar por '{filtro_columna}'. Opciones: {', '.join(COLUMNAS_FILTRO)}."
        filas = [f for f in TABLA if str(f[filtro_columna]).lower() == filtro_valor.lower()]
    if not filas:
        return f"ERROR: ninguna fila cumple {filtro_columna}={filtro_valor}."
    return str(OPERACIONES[operacion]([f[columna] for f in filas]))


def llamada(args, id_):
    return AIMessage("", tool_calls=[{"name": "consultar_ventas", "args": args, "id": id_}])


guion = [
    llamada({"operacion": "ejecutar", "columna": "salario"}, "c1"),                       # pedido invalido
    llamada({"operacion": "suma", "columna": "unidades", "filtro_columna": "ciudad",
             "filtro_valor": "Rosario"}, "c2"),                                         # pedido corregido
    AIMessage("En Rosario se vendieron 160 unidades."),
]
agente_datos = create_agent(
    obtener_modelo(respuestas_fake=guion),
    tools=[consultar_ventas],
    system_prompt=("Respondes preguntas sobre una tabla de ventas con columnas ciudad, producto, unidades y precio. "
                   "Usa solo la herramienta consultar_ventas; no inventes valores. "
                   "Si la herramienta devuelve ERROR, corrige el pedido segun el mensaje."),
    middleware=[ModelCallLimitMiddleware(run_limit=6)],   # tope de vueltas del bucle
)
r = agente_datos.invoke({"messages": [{"role": "user", "content": "Cuantas unidades se vendieron en Rosario?"}]})
for m in r["messages"]:
    extra = f" tool_calls={[(c['name'], c['args']) for c in m.tool_calls]}" if getattr(m, "tool_calls", None) else ""
    print(f"[{m.type}] {m.content}{extra}")
