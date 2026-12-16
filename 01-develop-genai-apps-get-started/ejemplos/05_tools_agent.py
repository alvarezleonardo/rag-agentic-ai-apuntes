"""05 - Tools con @tool y un agente simple con create_agent.

Docs oficiales:
- https://docs.langchain.com/oss/python/langchain/tools
- https://docs.langchain.com/oss/python/langchain/agents
- https://reference.langchain.com/python/langchain/agents/factory/create_agent

Una tool es una funcion Python con docstring y type hints; el modelo decide
cuando llamarla. create_agent arma el ciclo: modelo -> tool -> modelo -> respuesta.
Con un modelo real (Ollama) hace falta uno que soporte tool calling (llama3.2 si).
"""
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from modelo import obtener_modelo


@tool
def sumar(a: float, b: float) -> float:
    """Suma dos numeros."""
    return a + b


@tool
def contar_palabras(texto: str) -> int:
    """Cuenta las palabras de un texto."""
    return len(texto.split())


# Una tool se puede invocar directamente, sin modelo
print("sumar.invoke:", sumar.invoke({"a": 2, "b": 3}))
print("nombre:", sumar.name, "| descripcion:", sumar.description)
print("esquema de args:", sumar.args)

# Guion del modelo falso: primero pide llamar a la tool, luego responde
llm = obtener_modelo(
    respuestas_fake=[
        AIMessage(content="", tool_calls=[{"name": "sumar", "args": {"a": 17, "b": 25}, "id": "call_1"}]),
        AIMessage(content="17 + 25 = 42"),
    ]
)

agente = create_agent(
    llm,
    tools=[sumar, contar_palabras],
    system_prompt="Eres un asistente. Usa las herramientas cuando haga falta.",
)

resultado = agente.invoke({"messages": [{"role": "user", "content": "Cuanto es 17 + 25?"}]})
print("\n=== Mensajes del agente ===")
for m in resultado["messages"]:
    extra = f" tool_calls={m.tool_calls}" if getattr(m, "tool_calls", None) else ""
    print(f"[{m.type}] {m.content}{extra}")
