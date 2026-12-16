"""14 - Cuatro aplicaciones tipicas de LangChain (resumen, extraccion, QA, generacion) y CoT vs prompt chaining.

Docs oficiales:
- https://docs.langchain.com/oss/python/langchain/overview
- https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence
- https://reference.langchain.com/python/langchain-core/output_parsers/json/JsonOutputParser
- https://reference.langchain.com/python/langchain-core/output_parsers/string/StrOutputParser
- Prompt chaining: https://docs.langchain.com/oss/python/langgraph/workflows-agents
- Chain-of-thought (Wei et al. 2022): https://arxiv.org/abs/2201.11903

Parte A-D: resumen, extraccion de datos, preguntas y respuestas (QA = question answering,
no "control de calidad") y generacion de contenido. Todas son `prompt | llm | parser`.
Parte E: chain-of-thought (UN prompt que pide razonar) vs prompt chaining (DOS llamadas
encadenadas). La "chain" de LangChain es lo segundo: encadenar componentes, no razonar.

Con MODEL=fake las respuestas estan guionadas: se ve la mecanica, no la calidad.
"""
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from modelo import obtener_modelo

INFORME = (
    "Informe trimestral de Ferretera Sur S.A. En el tercer trimestre de 2026 las ventas fueron de "
    "$ 1.250.000.000, un 8 % mas que en el trimestre anterior. El resultado neto fue de $ 96.500.000. "
    "La empresa abrio dos sucursales nuevas en Cordoba y proyecta contratar 40 personas en 2027. "
    "Los costos logisticos subieron 12 % por el aumento del combustible."
)


def titulo(texto):
    print(f"\n=== {texto} ===")


# --- A. Resumen -------------------------------------------------------------
def resumen():
    titulo("A. Resumen de contenido")
    prompt = ChatPromptTemplate.from_template(
        "Resume el siguiente texto en 2 oraciones, en espanol.\n\nTexto: {texto}"
    )
    llm = obtener_modelo(
        respuestas_fake=[
            "Ferretera Sur vendio $ 1.250.000.000 en el tercer trimestre de 2026 (+8 %) con un "
            "resultado neto de $ 96.500.000. Abrio dos sucursales en Cordoba, pero los costos "
            "logisticos subieron 12 %."
        ]
    )
    cadena = prompt | llm | StrOutputParser()
    print(cadena.invoke({"texto": INFORME}))


# --- B. Extraccion de datos estructurados -----------------------------------
class DatosFinancieros(BaseModel):
    empresa: str = Field(description="Nombre de la empresa")
    ventas_ars: int = Field(description="Ventas del trimestre en pesos, solo numeros")
    resultado_neto_ars: int = Field(description="Resultado neto en pesos, solo numeros")
    variacion_ventas_pct: float = Field(description="Variacion de ventas contra el trimestre anterior, en %")


def extraccion():
    titulo("B. Extraccion de datos (JsonOutputParser + Pydantic)")
    parser = JsonOutputParser(pydantic_object=DatosFinancieros)
    prompt = ChatPromptTemplate.from_template(
        "Extrae los datos del texto. Si un dato no esta, no lo inventes.\n"
        "{formato}\n\nTexto: {texto}"
    ).partial(formato=parser.get_format_instructions())
    llm = obtener_modelo(
        respuestas_fake=[
            '{"empresa": "Ferretera Sur S.A.", "ventas_ars": 1250000000, '
            '"resultado_neto_ars": 96500000, "variacion_ventas_pct": 8.0}'
        ]
    )
    cadena = prompt | llm | parser
    datos = cadena.invoke({"texto": INFORME})
    print("Tipo devuelto por el parser:", type(datos).__name__)
    print(datos)
    # Validacion extra con Pydantic: falla si falta un campo o el tipo no coincide
    validado = DatosFinancieros(**datos)
    print(f"Ventas: $ {validado.ventas_ars:,}".replace(",", "."))


# --- C. QA (question answering) sobre un contexto dado -----------------------
def preguntas_y_respuestas():
    titulo("C. Preguntas y respuestas (QA) sobre un contexto")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Responde SOLO con el contexto. Si la respuesta no esta en el contexto, responde exactamente: No se."),
            ("human", "Contexto: {contexto}\n\nPregunta: {pregunta}"),
        ]
    )
    llm = obtener_modelo(respuestas_fake=["Dos sucursales, en Cordoba.", "No se."])
    cadena = prompt | llm | StrOutputParser()
    for pregunta in ["Cuantas sucursales abrio y donde?", "Quien es el gerente general?"]:
        print(f"P: {pregunta}\nR: {cadena.invoke({'contexto': INFORME, 'pregunta': pregunta})}")
    # Esto es QA sobre texto que le pasamos. Si el contexto sale de una busqueda en una
    # base vectorial, es RAG: ver 11_qa_rag_minimo.py.


# --- D. Generacion de contenido ---------------------------------------------
def generacion():
    titulo("D. Generacion de contenido (email)")
    prompt = ChatPromptTemplate.from_template(
        "Escribe un email breve y formal a {destinatario} para avisar que {motivo}. "
        "Incluye asunto. Firma como {remitente}."
    )
    llm = obtener_modelo(
        respuestas_fake=[
            "Asunto: Cambio de fecha de la reunion\n\nEstimada Marta:\n\nLe aviso que la reunion del "
            "martes se pasa al jueves a las 10:00. Disculpe las molestias.\n\nSaludos cordiales,\nJulia"
        ]
    )
    cadena = prompt | llm | StrOutputParser()
    print(cadena.invoke({"destinatario": "Marta", "motivo": "la reunion del martes pasa al jueves a las 10:00", "remitente": "Julia"}))


# --- E. Chain-of-thought vs prompt chaining ----------------------------------
def cot_vs_chaining():
    titulo("E. CoT (1 llamada que razona) vs prompt chaining (2 llamadas encadenadas)")

    # E1. CoT: una sola llamada; el razonamiento esta en la respuesta del modelo.
    prompt_cot = ChatPromptTemplate.from_template(
        "{pregunta}\nRazona paso a paso y termina con una linea 'Respuesta final: <numero>'."
    )
    llm_cot = obtener_modelo(
        respuestas_fake=["Las ventas previas fueron 1.250 / 1,08 = 1.157 millones. Resta: 93 millones.\nRespuesta final: 93"]
    )
    cot = prompt_cot | llm_cot | StrOutputParser()
    print("[CoT] 1 llamada:")
    print(cot.invoke({"pregunta": "Las ventas crecieron 8 % hasta 1.250 millones. Cuantos millones crecieron?"}))

    # E2. Prompt chaining: dos llamadas; la salida de la primera es la entrada de la segunda.
    extraer = (
        ChatPromptTemplate.from_template("Lista los hechos numericos del texto, uno por linea.\n\n{texto}")
        | obtener_modelo(respuestas_fake=["- Ventas: $ 1.250.000.000 (+8 %)\n- Resultado neto: $ 96.500.000\n- Costos logisticos: +12 %"])
        | StrOutputParser()
    )
    resumir = (
        ChatPromptTemplate.from_template("Resume en una frase estos hechos:\n{hechos}")
        | obtener_modelo(respuestas_fake=["Ventas en alza (+8 %) y ganancia de $ 96.500.000, con costos logisticos al alza (+12 %)."])
        | StrOutputParser()
    )
    encadenado = {"hechos": extraer} | resumir  # el dict se convierte en RunnableParallel
    print("\n[Prompt chaining] 2 llamadas (extraer -> resumir):")
    print(encadenado.invoke({"texto": INFORME}))
    print(
        "\nDiferencia: CoT es una tecnica de prompting (el modelo razona dentro de UNA respuesta). "
        "Prompt chaining es estructura de la aplicacion (VARIAS llamadas conectadas). "
        "Se pueden combinar, pero no son lo mismo."
    )


if __name__ == "__main__":
    resumen()
    extraccion()
    preguntas_y_respuestas()
    generacion()
    cot_vs_chaining()
