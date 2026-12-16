"""08 - Tuning vs enviar contexto: llamadas de clientes con su resolucion.

Docs oficiales:
- Formato JSONL de fine-tuning (OpenAI, chat): https://developers.openai.com/api/docs/guides/supervised-fine-tuning
- Gemini en Vertex AI (otro formato): https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning-prepare
- RAG (paper): https://arxiv.org/abs/2005.11401
- https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate

Dos formas de usar los mismos casos pasados:
  A) Fine-tuning: se arma un dataset JSONL. Este script NO llama a ninguna API de
     tuning; solo escribe el archivo que se subiria (subir -> crear job -> modelo nuevo).
  B) Contexto: se eligen los casos mas parecidos y se mandan en el prompt. El modelo
     no cambia. La similitud por palabras en comun es un juguete que reemplaza a
     los embeddings + recuperacion de RAG (cursos 02-04).
Con MODEL=fake la respuesta esta guionada: muestra la mecanica, no la calidad.
"""
import json
import re
import tempfile
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from modelo import obtener_modelo

SISTEMA = "Sugiere una resolucion para la llamada de soporte."

# Casos ficticios: (transcripcion, resolucion)
casos = [
    ("Me cobraron dos veces la cuota de mayo.", "Reembolsar el cargo duplicado y avisar por mail."),
    ("No puedo entrar a la app, dice clave invalida.", "Enviar enlace de restablecimiento de clave."),
    ("Quiero dar de baja el servicio este mes.", "Gestionar la baja y confirmar la fecha por mail."),
    ("El paquete no llego y ya pasaron diez dias.", "Abrir reclamo con el correo y reenviar el pedido."),
    ("Veo un cargo repetido en mi tarjeta de abril.", "Reembolsar el cargo duplicado y avisar por mail."),
]
llamada_nueva = "Me aparece un cargo repetido en la tarjeta este mes."

# --- A) Dataset de fine-tuning (formato chat con "messages") ---
destino = Path(tempfile.gettempdir()) / "llamadas_finetuning.jsonl"
with destino.open("w", encoding="utf-8") as f:
    for llamada, resolucion in casos:
        linea = {
            "messages": [
                {"role": "system", "content": SISTEMA},
                {"role": "user", "content": llamada},
                {"role": "assistant", "content": resolucion},
            ]
        }
        f.write(json.dumps(linea, ensure_ascii=False) + "\n")
print(f"=== A) Dataset de fine-tuning escrito en {destino} ({len(casos)} lineas) ===")
print(destino.read_text(encoding="utf-8").splitlines()[0])
print("Siguiente paso real (no se ejecuta aca): subir el archivo, crear el job y llamar al modelo nuevo.\n")


# --- B) Contexto: casos mas parecidos por palabras en comun (juguete, no RAG real) ---
def palabras(texto):
    return set(re.findall(r"\w+", texto.lower()))


def similitud(a, b):
    pa, pb = palabras(a), palabras(b)
    return len(pa & pb) / len(pa | pb)  # Jaccard


def mas_parecidos(consulta, k=2):
    return sorted(casos, key=lambda c: similitud(consulta, c[0]), reverse=True)[:k]


elegidos = mas_parecidos(llamada_nueva)
contexto = "\n\n".join(f"Llamada: {l}\nResolucion: {r}" for l, r in elegidos)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SISTEMA + " Usa el criterio de estos casos anteriores:\n\n{contexto}"),
        ("human", "Llamada: {llamada}\nResolucion sugerida:"),
    ]
)
llm = obtener_modelo(respuestas_fake=["Reembolsar el cargo duplicado y avisar por mail."])
cadena = prompt | llm | StrOutputParser()

print("=== B) Contexto: mensajes enviados al modelo ===")
for m in prompt.invoke({"contexto": contexto, "llamada": llamada_nueva}).to_messages():
    print(f"[{m.type}] {m.content}")
print("--- resultado ---")
print(cadena.invoke({"contexto": contexto, "llamada": llamada_nueva}).strip())
