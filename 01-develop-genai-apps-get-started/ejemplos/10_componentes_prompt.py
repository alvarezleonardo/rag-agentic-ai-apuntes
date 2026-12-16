"""10 - Los 4 componentes de un prompt, zero vs few-shot y presupuesto de tokens.

Docs oficiales:
- ChatPromptTemplate: https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate
- FewShotChatMessagePromptTemplate: https://reference.langchain.com/python/langchain-core/prompts/few_shot/FewShotChatMessagePromptTemplate
- Modelos e init_chat_model: https://docs.langchain.com/oss/python/langchain/models
- IBM, prompt engineering: https://www.ibm.com/think/topics/prompt-engineering
- IBM, in-context learning: https://www.ibm.com/think/topics/in-context-learning
- GPT-3 (define in-context learning, zero/one/few-shot): https://arxiv.org/abs/2005.14165
- tiktoken: https://github.com/openai/tiktoken

Cuatro partes:
  A) Arma el prompt con los 4 componentes (instrucciones, contexto, datos de entrada,
     indicador de salida) en un ChatPromptTemplate: system = instrucciones + contexto,
     user = dato de entrada + indicador de salida.
  B) La misma resena en zero-shot (sin demostraciones) y few-shot (con demostraciones).
  C) Presupuesto de tokens: cuantos ejemplos entran en una ventana de contexto dada.
     Es una ESTIMACION: cada modelo tiene su propio tokenizador; tiktoken cuenta con
     los de OpenAI (cl100k_base y o200k_base) y sirve como orden de magnitud.
  D) Corre la cadena prompt | llm | parser. Con MODEL=fake la respuesta esta guionada:
     muestra la mecanica, no la calidad.
El "aprendizaje" de los ejemplos dura solo esa llamada: no se actualiza ningun peso.
"""
import tiktoken
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)

from modelo import obtener_modelo

# Parametros del presupuesto (parte C)
VENTANA_CONTEXTO = 8_000  # tokens de la ventana (entrada + salida) a simular
RESERVA_SALIDA = 500      # tokens que se dejan libres para la respuesta
TAMANOS = [0, 3, 10, 50]  # cantidad de ejemplos a medir

# --- Los 4 componentes ---
INSTRUCCIONES = "Clasifica la siguiente resena de producto como positiva, negativa o neutral."
CONTEXTO = (
    "Eres un analista de una tienda online. Si la resena mezcla aspectos buenos y malos, "
    "clasificala como neutral."
)
RESENA = "La mochila es comoda, aunque el cierre se traba a veces."  # dato de entrada
INDICADOR = "Sentimiento:"  # indicador de salida: donde debe empezar la respuesta

# Banco de demostraciones (10 reales; para 50 se recicla en ciclo: solo importa el tamano)
BANCO = [
    ("No funciono a la semana.", "negativa"),
    ("Cumple lo que promete, nada mas.", "neutral"),
    ("Lo recomiendo, llego perfecto.", "positiva"),
    ("Tardo un mes en llegar y vino roto.", "negativa"),
    ("Buena relacion precio calidad.", "positiva"),
    ("El color es distinto al de la foto, pero funciona bien.", "neutral"),
    ("Llego en dos dias y rinde muy bien.", "positiva"),
    ("La tela se rompio al segundo lavado.", "negativa"),
    ("Es lo que esperaba, ni mejor ni peor.", "neutral"),
    ("Increible, supero todo lo que esperaba.", "positiva"),
]


def demos(n):
    """Devuelve n demostraciones {resena, sentimiento} (reciclando el banco)."""
    return [
        {"resena": BANCO[i % len(BANCO)][0], "sentimiento": BANCO[i % len(BANCO)][1]}
        for i in range(n)
    ]


def armar_prompt(n_ejemplos):
    """system = instrucciones + contexto; [demos]; user = dato de entrada + indicador."""
    partes = [("system", f"{INSTRUCCIONES}\n{CONTEXTO}")]
    if n_ejemplos:
        ejemplo = ChatPromptTemplate.from_messages(
            [("human", "Resena: {resena}\n" + INDICADOR), ("ai", "{sentimiento}")]
        )
        partes.append(
            FewShotChatMessagePromptTemplate(examples=demos(n_ejemplos), example_prompt=ejemplo)
        )
    partes.append(("human", "Resena: {resena}\n" + INDICADOR))
    return ChatPromptTemplate.from_messages(partes)


def texto_plano(prompt, resena=RESENA):
    return "\n".join(f"[{m.type}] {m.content}" for m in prompt.invoke({"resena": resena}).to_messages())


# --- A) Los 4 componentes ---
print("=== A) Prompt con los 4 componentes ===")
print(f"1. Instrucciones : {INSTRUCCIONES}")
print(f"2. Contexto      : {CONTEXTO}")
print(f"3. Dato entrada  : Resena: {RESENA}")
print(f"4. Indicador sal.: {INDICADOR}")
print("--- mensajes resultantes (sin demostraciones) ---")
print(texto_plano(armar_prompt(0)))

# --- B) Zero-shot vs few-shot ---
print("\n=== B) Zero-shot vs few-shot de la MISMA resena ===")
print("Zero-shot: el prompt de A no trae demostraciones (algunos textos lo llaman ICL igual).")
print("--- few-shot (3 demostraciones) ---")
print(texto_plano(armar_prompt(3)))

# --- C) Presupuesto de tokens ---
print("\n=== C) Presupuesto de tokens (estimacion con tiktoken) ===")
print("Cada modelo tiene su tokenizador; estas cuentas son orden de magnitud, no exactas.")
for nombre_enc in ["cl100k_base", "o200k_base"]:
    enc = tiktoken.get_encoding(nombre_enc)

    def contar(n):
        return len(enc.encode(texto_plano(armar_prompt(n))))

    base = contar(0)
    por_ejemplo = (contar(50) - base) / 50
    disponibles = VENTANA_CONTEXTO - RESERVA_SALIDA - base
    caben = int(disponibles // por_ejemplo)
    print(f"[{nombre_enc}]")
    for n in TAMANOS:
        print(f"  {n:>2} ejemplos -> {contar(n):>5} tokens de prompt")
    print(
        f"  ~{por_ejemplo:.1f} tokens por ejemplo; con ventana de {VENTANA_CONTEXTO} y "
        f"{RESERVA_SALIDA} reservados para la salida caben ~{caben} ejemplos"
    )

# --- D) Ejecutar la cadena ---
print("\n=== D) prompt | llm | parser ===")
llm = obtener_modelo(respuestas_fake=["neutral", "neutral"])
for nombre, n in [("zero-shot", 0), ("few-shot (3)", 3)]:
    cadena = armar_prompt(n) | llm | StrOutputParser()
    print(f"{nombre}: {cadena.invoke({'resena': RESENA}).strip()}")
