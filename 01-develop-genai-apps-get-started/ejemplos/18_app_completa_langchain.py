"""18 - Mini aplicacion completa: asistente de atencion al cliente de una tienda.

Integra en un solo caso las piezas de los ejemplos anteriores:
  1. Plantillas (ChatPromptTemplate) para cada pedido al modelo.
  2. Ramas en paralelo (RunnableParallel): tono, resumen y ticket del mismo mensaje, a la vez.
  3. Salida estructurada VALIDADA con reintento: el ticket se parsea con PydanticOutputParser y, si el
     modelo devuelve algo invalido, se le devuelve el error para que corrija.
  4. Memoria por conversacion: create_agent + InMemorySaver, un thread_id por cliente.
  5. Una tool ACOTADA: estado_pedido, de solo lectura, sobre una tabla en memoria.
  6. Streaming: la respuesta final se imprime a medida que llega.

Docs oficiales:
- Modelos e init_chat_model: https://docs.langchain.com/oss/python/langchain/models
- Agentes: https://docs.langchain.com/oss/python/langchain/agents
- Tools y manejo de errores (wrap_tool_call): https://docs.langchain.com/oss/python/langchain/tools
- Memoria de corto plazo (checkpointer, thread_id): https://docs.langchain.com/oss/python/langchain/short-term-memory
- Streaming: https://docs.langchain.com/oss/python/langchain/streaming
- Salida estructurada: https://docs.langchain.com/oss/python/langchain/structured-output
- RunnableParallel: https://reference.langchain.com/python/langchain-core/runnables/base/RunnableParallel
- PydanticOutputParser: https://reference.langchain.com/python/langchain-core/output_parsers/pydantic/PydanticOutputParser

Correr desde la raiz del repo, sin red ni claves:
    MODEL=fake .venv/bin/python 01-develop-genai-apps-get-started/ejemplos/18_app_completa_langchain.py

Con MODEL=fake las respuestas de cada modelo estan GUIONADAS (ver GUION): el modelo no lee los mensajes y se
ve la mecanica, no la calidad. Con un modelo real (MODEL=ollama:llama3.2, MODEL=openai:gpt-4o-mini...) el
guion se ignora y el codigo es el mismo; hace falta un modelo con tool calling para la tool. Esa parte NO se
pudo probar con un modelo real al escribir el ejemplo (no habia uno disponible).
"""
from collections.abc import Callable
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, wrap_tool_call
from langchain.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from modelo import obtener_modelo

# ---------------------------------------------------------------------------
# GUION: lo que devuelve cada modelo cuando MODEL=fake, en el orden en que se usan.
# Hay 3 mensajes de clientes (ana, ana de nuevo, beto). Con un modelo real no se usa.
# ---------------------------------------------------------------------------
GUION = {
    "tono": ["molesto", "tranquilo", "neutro"],
    "resumen": [
        "La clienta reclama que su pedido 5521 no llega.",
        "La clienta agradece y pregunta si puede devolver el pedido.",
        "El cliente pide una factura A.",
    ],
    "ticket": [
        # mensaje 1, intento 1: el modelo agrega texto antes del JSON (invalido para el parser)
        'Claro! Aqui esta el ticket: {"categoria": "envio", "urgencia": 3, "numero_pedido": "5521"}',
        # mensaje 1, intento 2: ya corregido
        '{"categoria": "envio", "urgencia": 3, "numero_pedido": "5521"}',
        '{"categoria": "devolucion", "urgencia": 1, "numero_pedido": ""}',      # mensaje 2
        '{"categoria": "facturacion", "urgencia": 1, "numero_pedido": ""}',     # mensaje 3
    ],
    "agente": [
        # mensaje 1: el agente pide la tool, ve el resultado y responde
        AIMessage("", tool_calls=[{"name": "estado_pedido", "args": {"numero": "5521"}, "id": "call_1"}]),
        "Lamento la demora, Ana. Tu pedido 5521 esta en camino y llega el 18/12/2026.",
        "Si no llegara, podes pedir la devolucion y te reintegramos el dinero.",   # mensaje 2: sin tool
        "Con gusto. Me pasas el numero de pedido de esa compra?",                    # mensaje 3: otra conversacion (sin prometer lo que no puede hacer)
    ],
}


def modelo(clave):
    """Un modelo por tarea. Con MODEL=fake devuelve las respuestas guionadas de esa tarea."""
    return obtener_modelo(respuestas_fake=GUION[clave])


# ---------------------------------------------------------------------------
# 1) Salida estructurada: el ticket
# ---------------------------------------------------------------------------
class Ticket(BaseModel):
    categoria: Literal["envio", "devolucion", "facturacion", "otro"] = Field(description="Tipo de consulta")
    urgencia: int = Field(ge=1, le=3, description="1 = baja, 2 = media, 3 = alta")
    numero_pedido: str = Field(default="", description="Numero de pedido si el cliente lo menciona; si no, cadena vacia")


parser_ticket = PydanticOutputParser(pydantic_object=Ticket)

# Las instrucciones de formato salen del esquema y se fijan con partial: la plantilla solo pide {mensaje}.
prompt_ticket = ChatPromptTemplate.from_messages([
    ("system", "Extrae un ticket del mensaje de un cliente de una tienda.\n{formato}\n"
               "Responde solo con el JSON, sin texto antes ni despues."),
    ("human", "{mensaje}"),
]).partial(formato=parser_ticket.get_format_instructions())

llm_ticket = modelo("ticket")


def extraer_ticket(entrada, max_intentos=3):
    """Pide el ticket; si no parsea o no valida, le devuelve el error al modelo. Nunca deja caer la app."""
    mensajes = prompt_ticket.invoke({"mensaje": entrada["mensaje"]}).to_messages()
    for intento in range(1, max_intentos + 1):
        respuesta = llm_ticket.invoke(mensajes)
        try:
            return parser_ticket.invoke(respuesta)            # parsea Y valida contra Ticket
        except OutputParserException as e:
            motivo = " ".join(str(e).split())[:230]
            print(f"   [ticket] intento {intento} invalido: {motivo}")
            mensajes += [respuesta, HumanMessage(f"Tu respuesta no es valida: {motivo}\nDevuelve solo el JSON corregido.")]
    print("   [ticket] sin ticket valido: se usa uno generico")
    return Ticket(categoria="otro", urgencia=1)


# ---------------------------------------------------------------------------
# 2) Ramas en paralelo: tono, resumen y ticket del MISMO mensaje, a la vez
# ---------------------------------------------------------------------------
def rama_texto(clave, instruccion):
    """plantilla -> modelo -> texto. Cada rama recibe el mismo dict {'mensaje': ...}."""
    return (ChatPromptTemplate.from_template(instruccion + "\n\nMensaje del cliente: {mensaje}")
            | modelo(clave) | StrOutputParser())


analisis = RunnableParallel(
    tono=rama_texto("tono", "Describe el tono del cliente con UNA palabra: tranquilo, neutro o molesto. Responde solo la palabra."),
    resumen=rama_texto("resumen", "Resume el mensaje en una oracion."),
    ticket=RunnableLambda(extraer_ticket),
)

# ---------------------------------------------------------------------------
# 3) Tool acotada: solo lectura, un dato, entrada validada
# ---------------------------------------------------------------------------
PEDIDOS = {
    "5521": {"estado": "en camino", "entrega": "18/12/2026"},
    "5530": {"estado": "entregado", "entrega": "10/12/2026"},
}


@tool
def estado_pedido(numero: str) -> str:
    """Devuelve el estado y la fecha de entrega de un pedido a partir de su numero (solo digitos, por ejemplo 5521).

    Usala solo cuando el cliente pregunte por un pedido concreto. No modifica nada.
    Si el numero no existe devuelve un texto que empieza con ERROR.
    """
    if not numero.isdigit():
        return "ERROR: el numero de pedido debe tener solo digitos."
    pedido = PEDIDOS.get(numero)
    if pedido is None:
        return f"ERROR: no existe el pedido {numero}."
    return f"Pedido {numero}: {pedido['estado']}, entrega {pedido['entrega']}."


@wrap_tool_call
def errores_como_mensaje(request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage]) -> ToolMessage:
    """Si una tool lanza una excepcion, el modelo recibe el error como mensaje y puede corregirse."""
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(content=f"ERROR al ejecutar la herramienta: {e}", tool_call_id=request.tool_call["id"])


# ---------------------------------------------------------------------------
# 4) Agente con memoria por conversacion (checkpointer + thread_id)
# ---------------------------------------------------------------------------
agente = create_agent(
    modelo("agente"),                       # create_agent le informa al modelo que tools existen (bind_tools)
    tools=[estado_pedido],
    system_prompt=("Eres el asistente de atencion al cliente de una tienda. Solo respondes sobre pedidos, envios, "
                   "devoluciones y facturas. Responde en maximo 2 oraciones y en el tono del cliente. "
                   "Para el estado de un pedido usa la herramienta estado_pedido; no inventes fechas ni estados. "
                   "Si la herramienta devuelve ERROR, pide el dato correcto al cliente."),
    middleware=[errores_como_mensaje, ModelCallLimitMiddleware(run_limit=6)],   # tope de vueltas del bucle
    checkpointer=InMemorySaver(),           # memoria en proceso; en produccion, un checkpointer persistente
)

# El analisis se le entrega al agente como parte del mensaje, armado con una plantilla.
prompt_turno = ChatPromptTemplate.from_template(
    "[Analisis automatico, puede tener errores] tono={tono}; categoria={categoria}; urgencia={urgencia}; "
    "pedido={pedido}; resumen={resumen}\nMensaje del cliente: {mensaje}")


def atender(conversacion, mensaje):
    """Un turno completo: analisis en paralelo -> prompt -> agente con memoria -> respuesta en streaming."""
    print(f"\n[{conversacion}] cliente: {mensaje}")

    datos = analisis.invoke({"mensaje": mensaje})
    ticket = datos["ticket"]
    tono = datos["tono"].strip().strip(".").lower()               # normaliza: un modelo real puede agregar punto o mayuscula
    print(f"   analisis: tono={tono} | categoria={ticket.categoria} urgencia={ticket.urgencia} "
          f"pedido={ticket.numero_pedido or '-'} | resumen={datos['resumen']}")

    mensajes_turno = prompt_turno.invoke({
        "tono": tono, "categoria": ticket.categoria, "urgencia": ticket.urgencia,
        "pedido": ticket.numero_pedido or "no indicado", "resumen": datos["resumen"], "mensaje": mensaje,
    }).to_messages()                                              # la plantilla produce el HumanMessage de este turno

    config = {"configurable": {"thread_id": conversacion}}       # un hilo = una conversacion con su propia memoria
    print("   asistente: ", end="", flush=True)
    for trozo, meta in agente.stream({"messages": mensajes_turno}, config, stream_mode="messages"):
        # stream_mode="messages" emite trozos de TODOS los mensajes del modelo; solo se imprime el texto.
        if meta.get("langgraph_node") == "model" and trozo.text:
            print(trozo.text, end="", flush=True)
    print()


if __name__ == "__main__":
    atender("ana", "Hola, soy Ana. Mi pedido 5521 no llega y ya es la tercera vez que pregunto!")
    atender("ana", "Gracias. Y si no llega, puedo devolverlo?")      # misma conversacion: el agente ve el turno anterior
    atender("beto", "Necesito la factura A de mi ultima compra.")     # otra conversacion: memoria separada

    print("\n--- Memoria por conversacion ---")
    for hilo in ("ana", "beto"):
        mensajes = agente.get_state({"configurable": {"thread_id": hilo}}).values["messages"]
        print(f"hilo {hilo}: {len(mensajes)} mensajes -> {[m.type for m in mensajes]}")
