"""12 - Chain-of-thought y self-consistency (votacion mayoritaria).

Docs y papers oficiales:
- CoT (Wei et al.): https://arxiv.org/abs/2201.11903
- Zero-shot CoT, "Let's think step by step" (Kojima et al.): https://arxiv.org/abs/2205.11916
- Self-consistency (Wang et al.): https://arxiv.org/abs/2203.11171
- Anthropic, CoT manual y delimitar la respuesta final:
  https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices
- ChatPromptTemplate: https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate
- Modelos e init_chat_model: https://docs.langchain.com/oss/python/langchain/models

Tres partes:
  A) El mismo problema con prompt directo vs prompt CoT que termina en
     "Respuesta final:" (delimitador facil de extraer con una regex).
  B) Self-consistency: N muestras del prompt CoT con temperature > 0, se extrae
     la respuesta final de cada una y se vota con collections.Counter.
  C) Con MODEL=fake las respuestas estan guionadas para que el voto se vea
     (3 muestras dicen 15.000 y 2 dicen 10.200). Muestra la mecanica, no la calidad.
Self-consistency sirve cuando la respuesta final es unica y comparable (un numero,
una opcion); en texto libre no hay nada que votar. Cuesta N llamadas.
"""
import os
import re
from collections import Counter

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from modelo import obtener_modelo

N_MUESTRAS = 5
TEMPERATURA_MUESTREO = 0.8  # > 0: sin aleatoriedad las N muestras serian casi iguales

PROBLEMA = (
    "Un local compra 3 cajas de 24 alfajores a $ 9.600 cada caja. Vende 60 alfajores a "
    "$ 650 y el resto a $ 400. Cual es la ganancia total?"
)

# Respuestas guionadas (solo MODEL=fake). La correcta es 15.000: costo 28.800,
# ingreso 60*650 + 12*400 = 43.800. El error comun es olvidar vender el resto.
DIRECTA_FAKE = "10.200"
COT_FAKE = (
    "Costo: 3 x 9.600 = 28.800. Alfajores: 3 x 24 = 72, el resto es 72 - 60 = 12. "
    "Ingreso: 60 x 650 = 39.000 y 12 x 400 = 4.800, total 43.800. "
    "Ganancia: 43.800 - 28.800 = 15.000.\nRespuesta final: $ 15.000"
)
MUESTRAS_FAKE = [
    "Costo 28.800. Ingreso 39.000 + 4.800 = 43.800. Ganancia 15.000.\nRespuesta final: $ 15.000",
    "Solo conte los 60 vendidos a 650: 39.000 - 28.800 = 10.200.\nRespuesta final: $ 10.200",
    "72 alfajores, 12 a 400 = 4.800; 43.800 - 28.800.\nRespuesta final: $ 15.000",
    "Ingreso 39.000, costo 28.800, ganancia 10.200.\nRespuesta final: $ 10.200",
    "Costo 28.800; ingresos 43.800; ganancia 15.000.\nRespuesta final: $ 15.000",
]

# --- Prompts ---
directo = ChatPromptTemplate.from_messages(
    [("system", "Responde solo con el numero, sin explicacion."), ("human", "{problema}")]
)

# CoT con un ejemplo resuelto (few-shot CoT) + pedido de razonar + delimitador final.
cot = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Resuelve el problema paso a paso. Termina con una ultima linea con el formato "
            "exacto: Respuesta final: $ <numero>",
        ),
        ("human", "Compro 10 cuadernos a $ 500 y los vendo a $ 700. Cual es la ganancia?"),
        (
            "ai",
            "Costo: 10 x 500 = 5.000. Ingreso: 10 x 700 = 7.000. Ganancia: 7.000 - 5.000 = 2.000.\n"
            "Respuesta final: $ 2.000",
        ),
        ("human", "{problema}"),
    ]
)

PATRON_FINAL = re.compile(r"Respuesta final:\s*\$?\s*([\d.,]+)")


def extraer_final(texto):
    """Devuelve la respuesta final como int (formato ARS: '.' son miles) o None."""
    m = PATRON_FINAL.search(texto)
    if not m:
        return None
    limpio = m.group(1).rstrip(".,").replace(".", "").replace(",", ".")
    return int(float(limpio))


def ars(n):
    return "$ " + f"{n:,}".replace(",", ".")


# --- A) Directo vs CoT (temperature 0: queremos la respuesta mas probable) ---
os.environ["TEMPERATURE"] = "0"
print("=== A) Directo vs CoT ===")
print(f"Problema: {PROBLEMA}\n")
llm = obtener_modelo(respuestas_fake=[DIRECTA_FAKE])
print("Directo   :", (directo | llm | StrOutputParser()).invoke({"problema": PROBLEMA}).strip())
llm = obtener_modelo(respuestas_fake=[COT_FAKE])
salida = (cot | llm | StrOutputParser()).invoke({"problema": PROBLEMA})
print("CoT (razonamiento + delimitador):\n" + salida.strip())
print("Extraido  :", ars(extraer_final(salida)) if extraer_final(salida) is not None else "sin delimitador")

# --- B) Self-consistency: N muestras independientes con temperature > 0 ---
os.environ["TEMPERATURE"] = str(TEMPERATURA_MUESTREO)  # obtener_modelo la lee al crear el modelo
print(f"\n=== B) Self-consistency: {N_MUESTRAS} muestras, temperature={TEMPERATURA_MUESTREO} ===")
llm = obtener_modelo(respuestas_fake=MUESTRAS_FAKE)  # C) fake: el ciclo reparte 3 vs 2
cadena = cot | llm | StrOutputParser()
finales = []
for i in range(N_MUESTRAS):
    texto = cadena.invoke({"problema": PROBLEMA})
    valor = extraer_final(texto)
    finales.append(valor)
    print(f"  muestra {i + 1}: {ars(valor) if valor is not None else 'sin respuesta final'}")

validas = [v for v in finales if v is not None]  # descarta las que no respetaron el formato
votos = Counter(validas)
print("\nDistribucion de votos:")
for valor, cant in votos.most_common():
    print(f"  {ars(valor)}: {cant}/{len(validas)} {'#' * cant}")
ganador, cant = votos.most_common(1)[0]
print(f"Respuesta por mayoria: {ars(ganador)} ({cant} de {len(validas)} votos)")
print(f"Costo: {N_MUESTRAS} llamadas (vs 1 de la respuesta unica).")
