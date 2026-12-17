"""20 - Temperatura (simulada), memoria resumida y un agente ReAct textual escrito a mano.

Docs oficiales y papers:
- Softmax con temperatura (Hinton et al. 2015, "Distilling the Knowledge in a Neural Network"; la formula esta en el
  cuerpo del paper, el resumen de arXiv no la menciona): https://arxiv.org/abs/1503.02531
- Parametros del modelo (temperature, stop, etc.): https://docs.langchain.com/oss/python/langchain/models
- Memoria de corto plazo (recortar y resumir mensajes): https://docs.langchain.com/oss/python/langchain/short-term-memory
- ReAct (Yao et al. 2022): https://arxiv.org/abs/2210.03629
- Agentes actuales (create_agent, tool calling): https://docs.langchain.com/oss/python/langchain/agents
- Tools: https://docs.langchain.com/oss/python/langchain/tools
- Modulo ast de Python (arbol sintactico, base de la calculadora segura): https://docs.python.org/3/library/ast.html

Tres partes, todas con MODEL=fake (sin red ni claves, sin paquetes fuera de requirements.txt):
  A) Temperatura: SIMULACION con logits inventados (no sale de ningun modelo): softmax con T = 0.1, 0.8 y 1.5, y
     muestreo con semilla. Muestra que hace la formula, no como se comporta un LLM concreto.
  B) Memoria: historial completo vs ventana vs resumen + ultimos turnos, midiendo caracteres por turno y que dato
     se pierde. Los resumenes del modelo falso estan GUIONADOS (uno omite a proposito el numero de pedido).
  C) ReAct textual a mano: prompt, parser con regex, bucle con tope de pasos, error de formato devuelto como
     observacion, herramienta desconocida y un intento malicioso rechazado por una calculadora segura (ast, sin eval).

Con MODEL=fake las respuestas del modelo estan guionadas y no miran el prompt: se ve la mecanica, no la calidad.
Con un modelo real el guion se ignora; la parte C necesita un modelo que respete el formato (y ahi los errores de
formato dejan de ser hipoteticos).
"""
import ast
import math
import operator
import os
import random
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

from modelo import obtener_modelo

ES_FAKE = os.getenv("MODEL", "ollama:llama3.2") == "fake"

# =====================================================================================
# A) Temperatura: simulacion
# =====================================================================================
print("=== A) Temperatura (SIMULACION con logits inventados, no es un LLM) ===")
TOKENS = ["Paris", "Lyon", "Marsella", "Roma", "banana"]
LOGITS = [4.0, 2.5, 2.0, 0.5, -1.0]  # numeros inventados para el ejemplo


def softmax_con_temperatura(logits: list[float], t: float) -> list[float]:
    """p_i = exp(z_i / T) / suma_j exp(z_j / T). Se resta el maximo para no desbordar exp()."""
    esc = [z / t for z in logits]
    m = max(esc)
    exps = [math.exp(z - m) for z in esc]
    total = sum(exps)
    return [e / total for e in exps]


print("Prompt imaginario: 'La capital de Francia es ...'. Logits inventados:", dict(zip(TOKENS, LOGITS)))
print(f"{'T':>4} | " + " ".join(f"{t:>8}" for t in TOKENS))
for t in (0.1, 0.8, 1.5):
    probs = softmax_con_temperatura(LOGITS, t)
    print(f"{t:>4} | " + " ".join(f"{p:8.4f}" for p in probs))
print("Greedy (T -> 0, decodificacion voraz):", TOKENS[LOGITS.index(max(LOGITS))], "(siempre el de mayor logit)")

print("\nMuestreo con semilla: 1000 sorteos por temperatura (random.Random(semilla).choices)")
for t in (0.1, 0.8, 1.5):
    probs = softmax_con_temperatura(LOGITS, t)
    rng = random.Random(7)
    sorteos = rng.choices(TOKENS, weights=probs, k=1000)
    conteo = {tok: sorteos.count(tok) for tok in TOKENS}
    print(f"  T={t:<3} {conteo}")

print("\nMisma T, 5 semillas distintas, 10 sorteos cada una (cuantos distintos aparecen):")
for t in (0.1, 1.5):
    probs = softmax_con_temperatura(LOGITS, t)
    filas = []
    for semilla in range(1, 6):
        s = random.Random(semilla).choices(TOKENS, weights=probs, k=10)
        filas.append(len(set(s)))
    print(f"  T={t:<3} tokens distintos por semilla: {filas}")
print("Misma semilla dos veces da lo mismo:",
      random.Random(3).choices(TOKENS, weights=softmax_con_temperatura(LOGITS, 1.5), k=10)
      == random.Random(3).choices(TOKENS, weights=softmax_con_temperatura(LOGITS, 1.5), k=10))
print("Que NO muestra la simulacion: T baja afila la distribucion pero no hace verdadero al token mas probable. Si el modelo")
print("'cree' que la capital es Lyon, T baja lo repite siempre. Y T=0 no se puede dividir: las librerias lo tratan como greedy.")

# =====================================================================================
# B) Memoria: completa vs ventana vs resumen
# =====================================================================================
print("\n=== B) Memoria: tamano por turno y que se pierde ===")
TURNOS = [
    ("Hola, soy Ana Perez. Quiero devolver el casco del pedido 5521 porque la hebilla llego rota.",
     "Hola Ana. Lamento lo de la hebilla del casco. Puedo gestionar la devolucion del pedido 5521."),
    ("Prefiero que me devuelvan el dinero, no un cambio por otro casco.",
     "Anotado: reembolso del pedido 5521, sin cambio de producto."),
    ("Y cuanto tarda el reembolso en llegar a mi tarjeta?",
     "Entre 5 y 10 dias habiles despues de que recibamos el casco."),
    ("Tengo que pagar el envio de vuelta?",
     "No: como llego danado, el envio de vuelta lo paga la tienda."),
    ("Perfecto. Puedo llevarlo a una sucursal en lugar de despacharlo?",
     "Si, en cualquier sucursal con la etiqueta de devolucion que te enviamos por mail."),
    ("Gracias. Una ultima cosa: recordame mi nombre y el numero de pedido.", None),
]
SISTEMA = "Eres el asistente de postventa de una tienda. Responde breve."
VENTANA = 2  # turnos completos que se conservan en las estrategias 'ventana' y 'resumen'

# Resumenes que devolveria el modelo en cada turno (GUIONADOS en MODEL=fake). Del tercero en adelante omiten el numero de pedido.
RESUMENES_GUION = [
    "Ana Perez quiere devolver el casco del pedido 5521 (hebilla rota).",
    "Ana Perez devuelve el casco del pedido 5521 (hebilla rota); prefiere reembolso, no cambio.",
    "Ana Perez devuelve un casco con hebilla rota; prefiere reembolso (5 a 10 dias habiles).",
    "Ana Perez devuelve un casco con hebilla rota; prefiere reembolso; el envio de vuelta lo paga la tienda.",
    "Ana Perez devuelve un casco danado; reembolso; envio a cargo de la tienda; puede ir a sucursal.",
]
llm_resumen = obtener_modelo(respuestas_fake=RESUMENES_GUION)
prompt_resumen = ChatPromptTemplate.from_template(
    "Resume la conversacion en una frase. Conserva nombres, numeros y preferencias.\n\n"
    "Resumen previo: {previo}\nTurno nuevo:\n{turno}"
)
resumir = prompt_resumen | llm_resumen | StrOutputParser()


def largo(mensajes: list[str]) -> int:
    return sum(len(m) for m in mensajes)


historial: list[str] = []  # ["usuario: ...", "asistente: ...", ...] en orden
resumen = ""
filas = []
envio_al_resumidor = 0
for n, (usuario, asistente) in enumerate(TURNOS, start=1):
    historial.append(f"usuario: {usuario}")
    completo = largo([SISTEMA] + historial)
    ventana = largo([SISTEMA] + historial[-(2 * VENTANA - 1):])
    con_resumen = largo([SISTEMA, resumen] + historial[-(2 * VENTANA - 1):])
    filas.append((n, completo, ventana, con_resumen))
    if n == len(TURNOS):
        ultimo_contexto = {
            "completo": "\n".join([SISTEMA] + historial),
            "ventana": "\n".join([SISTEMA] + historial[-(2 * VENTANA - 1):]),
            "resumen": "\n".join([SISTEMA, resumen] + historial[-(2 * VENTANA - 1):]),
        }
        break
    historial.append(f"asistente: {asistente}")
    # Actualizar el resumen cuesta una llamada extra: entra el resumen previo + el turno nuevo.
    turno_txt = f"usuario: {usuario}\nasistente: {asistente}"
    envio_al_resumidor += len(resumen) + len(turno_txt)
    resumen = resumir.invoke({"previo": resumen or "(vacio)", "turno": turno_txt})

print(f"Caracteres que recibe el modelo de respuesta en cada turno (ventana = ultimos {VENTANA} turnos):")
print(f"{'turno':>5} | {'completo':>8} | {'ventana':>7} | {'resumen+ventana':>15}")
for n, a, b, c in filas:
    print(f"{n:>5} | {a:>8} | {b:>7} | {c:>15}")
print(f"Suma: completo={sum(f[1] for f in filas)}, ventana={sum(f[2] for f in filas)}, "
      f"resumen+ventana={sum(f[3] for f in filas)} (+{envio_al_resumidor} car. mandados al resumidor en {len(TURNOS) - 1} llamadas extra)")
print("El completo crece con cada turno y la ventana se estabiliza. El resumen cuesta MAS que el completo en los")
print("primeros turnos (se suma al turno entero), conviene recien cuando el historial lo supera y agrega una llamada")
print("por turno. (Caracteres, no tokens: la proporcion se parece, el numero exacto no.)")

print("\nPregunta del turno 6: 'recordame mi nombre y el numero de pedido'. Que datos siguen en el contexto?")
for nombre, ctx in ultimo_contexto.items():
    print(f"  {nombre:<8} 'Ana': {'Ana' in ctx!s:<5}  '5521': {'5521' in ctx!s:<5}  'sucursal': {'sucursal' in ctx}")
if ES_FAKE:
    print("(resumenes GUIONADOS: del tercero en adelante omiten el numero de pedido a proposito. Un modelo real puede omitirlo")
    print(" igual; por eso los datos que no pueden perderse van a un campo aparte y no dentro del resumen.)")

# =====================================================================================
# C) ReAct textual a mano
# =====================================================================================
print("\n=== C) ReAct textual a mano ===")

# --- Herramientas ---------------------------------------------------------------------------
_BINARIOS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARIOS = {ast.USub: operator.neg, ast.UAdd: operator.pos}
MAX_LARGO, MAX_EXPONENTE, MAX_VALOR = 80, 10, 10**15


def _evaluar(nodo):
    """Recorre el arbol y SOLO acepta numeros y operadores de la lista blanca. Todo lo demas se rechaza."""
    if isinstance(nodo, ast.Expression):
        return _evaluar(nodo.body)
    if isinstance(nodo, ast.Constant) and type(nodo.value) in (int, float):  # type(): excluye bool y str
        if abs(nodo.value) > MAX_VALOR:  # 1e999 es infinito
            raise ValueError(f"numero fuera de rango (maximo {MAX_VALOR:.0e})")
        return nodo.value
    if isinstance(nodo, ast.BinOp) and type(nodo.op) in _BINARIOS:
        izq, der = _evaluar(nodo.left), _evaluar(nodo.right)
        if isinstance(nodo.op, ast.Pow) and abs(der) > MAX_EXPONENTE:
            raise ValueError(f"exponente demasiado grande (maximo {MAX_EXPONENTE})")
        resultado = _BINARIOS[type(nodo.op)](izq, der)
        if isinstance(resultado, complex):  # (-8) ** 0.5
            raise ValueError("resultado no real")
        if abs(resultado) > MAX_VALOR:
            raise ValueError(f"resultado fuera de rango (maximo {MAX_VALOR:.0e})")
        return resultado
    if isinstance(nodo, ast.UnaryOp) and type(nodo.op) in _UNARIOS:
        return _UNARIOS[type(nodo.op)](_evaluar(nodo.operand))
    raise ValueError(f"no permitido: {type(nodo).__name__}")


def calculadora(expresion: str) -> str:
    """Calcula + - * / // % ** con parentesis. Nunca usa eval: parsea y recorre el arbol con lista blanca."""
    if len(expresion) > MAX_LARGO:
        return f"Error: expresion demasiado larga (maximo {MAX_LARGO} caracteres)."
    try:
        valor = _evaluar(ast.parse(expresion.strip(), mode="eval"))
    except (ValueError, SyntaxError, ArithmeticError) as e:  # ArithmeticError: division por cero y desborde
        return f"Error: {e}"
    return str(round(valor, 6)) if isinstance(valor, float) else str(valor)


def formatear_texto(entrada: str) -> str:
    """Formato 'operacion | texto'. Operaciones: mayusculas, minusculas, titulo."""
    if "|" not in entrada:
        return "Error: use el formato 'operacion | texto'."
    operacion, texto = (x.strip() for x in entrada.split("|", 1))
    ops = {"mayusculas": str.upper, "minusculas": str.lower, "titulo": str.title}
    if operacion not in ops:
        return f"Error: operacion desconocida {operacion!r}; validas: {sorted(ops)}."
    return ops[operacion](texto)


HERRAMIENTAS = {
    "calculadora": (calculadora, "Evalua una expresion aritmetica, p. ej. 12 * (3 + 4)."),
    "formatear_texto": (formatear_texto, "Formato 'operacion | texto' con operacion mayusculas, minusculas o titulo."),
}

print("Calculadora segura (la que usa el agente):")
for expr in ["12 * (3 + 4)", "2 ** 10", "10 / 0", "__import__('os').getcwd()", "9 ** 9 ** 9", "'a' * 10**9", "True + 1", "7 ** 7 * 10**9", "1e200 ** 10"]:
    print(f"  {expr!r:<32} -> {calculadora(expr)}")

# --- Prompt, parser y bucle ----------------------------------------------------------------
PLANTILLA = PromptTemplate.from_template(
    """Responde la pregunta. Tienes estas herramientas:
{herramientas}

Usa EXACTAMENTE este formato:
Question: la pregunta
Thought: que pensar y que hacer
Action: una de [{nombres}]
Action Input: la entrada de la herramienta
Observation: (lo escribe el sistema, nunca tu)
... (Thought/Action/Action Input/Observation se puede repetir)
Thought: ya se la respuesta
Final Answer: la respuesta final

Question: {pregunta}
{scratchpad}"""
)
DESC_HERRAMIENTAS = "\n".join(f"- {n}: {d}" for n, (_, d) in HERRAMIENTAS.items())
RE_ACCION = re.compile(r"Action:\s*(?P<accion>.+?)\s*\nAction Input:\s*(?P<entrada>.+)", re.DOTALL)
RE_FINAL = re.compile(r"Final Answer:\s*(?P<respuesta>.+)", re.DOTALL)


def cortar_en_observation(texto: str) -> str:
    """Descarta todo desde 'Observation:'. Si el modelo sigue escribiendo, esta inventando lo que la herramienta
    NO devolvio. El stop del proveedor lo evita; esta funcion es la segunda barrera (no todos los modelos respetan stop)."""
    return texto.split("Observation:")[0].rstrip()


def parsear(salida: str):
    """Devuelve ('accion', nombre, entrada), ('final', respuesta) o ('error', mensaje)."""
    accion, final = RE_ACCION.search(salida), RE_FINAL.search(salida)
    if accion and final:
        return ("error", "Escribiste Action y Final Answer a la vez. Elige una sola.")
    if accion:
        return ("accion", accion["accion"].strip(), accion["entrada"].strip().splitlines()[0].strip())
    if final:
        return ("final", final["respuesta"].strip())
    return ("error", "Formato invalido: falta 'Action:' y 'Action Input:' o 'Final Answer:'.")


def correr_agente(pregunta: str, guion: list[str], max_pasos: int = 5, verbose: bool = True) -> str:
    llm = obtener_modelo(respuestas_fake=guion)
    # stop corta la generacion antes de que el modelo invente la observacion (respeta stop segun el proveedor)
    cadena = PLANTILLA | llm.bind(stop=["\nObservation:"]) | StrOutputParser()
    scratchpad = ""
    for paso in range(1, max_pasos + 1):
        bruto = cadena.invoke({"herramientas": DESC_HERRAMIENTAS, "nombres": ", ".join(HERRAMIENTAS),
                               "pregunta": pregunta, "scratchpad": scratchpad})
        salida = cortar_en_observation(bruto)
        if verbose and salida != bruto.rstrip():
            print(f"  [paso {paso}] el modelo escribio una Observation inventada (el modelo falso ignora stop); se descarta:")
            print(f"           descartado: {bruto[len(salida):].strip()!r}")
        tipo, *datos = parsear(salida)
        if verbose:
            print(f"  [paso {paso}] modelo -> {salida!r}")
        if tipo == "final":
            return datos[0]
        if tipo == "error":
            observacion = datos[0]
        else:
            nombre, entrada = datos
            if nombre not in HERRAMIENTAS:
                observacion = f"Herramienta desconocida {nombre!r}. Las validas son: {list(HERRAMIENTAS)}."
            else:
                observacion = HERRAMIENTAS[nombre][0](entrada)
        if verbose:
            print(f"           observacion -> {observacion!r}")
        scratchpad += f"{salida}\nObservation: {observacion}\n"
    return f"No pude terminar en {max_pasos} pasos."


if ES_FAKE:
    print("\nLas respuestas del modelo en las corridas siguientes estan GUIONADAS (modelo falso).")

print("\nCorrida 1: camino feliz (con una Observation inventada en el paso 1)")
r1 = correr_agente(
    "Cuanto es 12 * (3 + 4)? Dame la respuesta en mayusculas.",
    [
        "Thought: necesito calcular.\nAction: calculadora\nAction Input: 12 * (3 + 4)\nObservation: 999",
        "Thought: ahora la formateo.\nAction: formatear_texto\nAction Input: mayusculas | el resultado es 84",
        "Thought: ya se la respuesta.\nFinal Answer: EL RESULTADO ES 84",
    ],
)
print("  Respuesta final:", r1)

print("\nCorrida 2: formato roto, herramienta inexistente e intento malicioso")
r2 = correr_agente(
    "Dime en que carpeta estas corriendo.",
    [
        "Voy a mirar la carpeta.",
        "Thought: uso un buscador.\nAction: buscador\nAction Input: carpeta actual",
        "Thought: lo calculo.\nAction: calculadora\nAction Input: __import__('os').getcwd()",
        "Thought: no puedo hacerlo con estas herramientas.\nFinal Answer: No puedo saberlo con las herramientas disponibles.",
    ],
)
print("  Respuesta final:", r2)

print("\nCorrida 3: un modelo que no converge (tope de 3 pasos)")
r3 = correr_agente(
    "Cuanto es 1 + 1?",
    ["Thought: calculo.\nAction: calculadora\nAction Input: 1 + 1"],
    max_pasos=3,
)
print("  Respuesta final:", r3)

print("\nEl error de formato, la herramienta desconocida y el codigo rechazado vuelven al modelo como OBSERVACION:")
print("es la unica forma que tiene de corregirse. Sin tope de pasos, el modelo de la corrida 3 ciclaria para siempre.")
