"""16 - Mensajes, selectores de ejemplos y output parsers.

Docs oficiales:
- Mensajes: https://docs.langchain.com/oss/python/langchain/messages
- Modelos (chat models, tool calling): https://docs.langchain.com/oss/python/langchain/models
- Tools: https://docs.langchain.com/oss/python/langchain/tools
- ToolMessage: https://reference.langchain.com/python/langchain-core/messages/tool/ToolMessage
- FunctionMessage (legado): https://reference.langchain.com/python/langchain-core/messages/function/FunctionMessage
- BaseLLM (modelo de texto): https://reference.langchain.com/python/langchain-core/language_models/llms/BaseLLM
- Example selectors: https://reference.langchain.com/python/langchain-core/example_selectors
- FewShotPromptTemplate: https://reference.langchain.com/python/langchain-core/prompts/few_shot/FewShotPromptTemplate
- Output parsers: https://reference.langchain.com/python/langchain-core/output_parsers
- Salida estructurada: https://docs.langchain.com/oss/python/langchain/structured-output
- MMR (paper): https://arxiv.org/abs/2211.13892

Tres partes, todas con MODEL=fake (sin red ni claves):
  A) Mensajes: modelo de texto vs chat model, tipos de mensaje y un ciclo completo de
     tool: AIMessage con tool_calls -> el codigo ejecuta la funcion -> ToolMessage con el
     RESULTADO -> respuesta final. El modelo no ejecuta nada: solo pide la llamada.
  B) Selectores de ejemplos: por largo (LengthBasedExampleSelector) y por similitud
     (SemanticSimilarityExampleSelector) conectados a FewShotPromptTemplate y
     FewShotChatMessagePromptTemplate. Con MODEL=fake los embeddings son falsos
     (DeterministicFakeEmbedding): el orden NO es semantico, solo se ve la mecanica.
  C) Parsers sobre la misma informacion: JSON, XML, CSV (lista), DataFrame de pandas, y la
     diferencia entre PARSEAR (dar forma) y VALIDAR (contrastar con un esquema).
Con MODEL=fake las respuestas del modelo estan guionadas: muestra la mecanica, no la calidad.
"""
import csv
import io

from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from langchain_core.example_selectors import (
    LengthBasedExampleSelector,
    MaxMarginalRelevanceExampleSelector,
    SemanticSimilarityExampleSelector,
)
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.messages import (
    AIMessage,
    FunctionMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    convert_to_openai_messages,
)
from langchain_core.output_parsers import (
    CommaSeparatedListOutputParser,
    JsonOutputParser,
    PydanticOutputParser,
    XMLOutputParser,
)
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    FewShotPromptTemplate,
    PromptTemplate,
)
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel, ValidationError

from modelo import obtener_modelo

# ---------------------------------------------------------------------------
# A) Mensajes
# ---------------------------------------------------------------------------
print("=== A1. Modelo de texto vs chat model ===")
# Modelo de texto (BaseLLM): str -> str.  FakeListLLM es el falso de langchain-core.
modelo_texto = FakeListLLM(responses=["Madrid"])
salida_texto = modelo_texto.invoke("Capital de Espana:")
print("texto :", type(salida_texto).__name__, repr(salida_texto))

# Chat model (BaseChatModel): lista de mensajes -> AIMessage.  Un str suelto se envuelve
# como HumanMessage.
chat = obtener_modelo(respuestas_fake=["Madrid"])
salida_chat = chat.invoke([SystemMessage("Responde con una palabra."), HumanMessage("Capital de Espana?")])
print("chat  :", type(salida_chat).__name__, repr(salida_chat.content))

print("\n=== A2. Tipos de mensaje y rol que recibe el proveedor ===")


@tool
def consultar_stock(sku: str) -> str:
    """Devuelve las unidades disponibles de un SKU."""
    return f"12 unidades de {sku}"


# Ciclo completo: el modelo PIDE la llamada (AIMessage.tool_calls); la ejecuta el codigo.
pedido_de_tool = AIMessage(
    content="",
    tool_calls=[{"name": "consultar_stock", "args": {"sku": "A-100"}, "id": "call_1"}],
)
chat_tools = obtener_modelo(respuestas_fake=[pedido_de_tool, AIMessage("Quedan 12 unidades de A-100.")])
# Sin bind_tools un modelo real no sabe que la tool existe y nunca la pediria.
chat_tools = chat_tools.bind_tools([consultar_stock])

historial = [
    SystemMessage("Eres un asistente de inventario. Usa las tools cuando haga falta."),
    HumanMessage("Cuanto stock hay del SKU A-100?"),
]
respuesta = chat_tools.invoke(historial)       # 1) el modelo pide la tool
historial.append(respuesta)
for llamada in respuesta.tool_calls:           # 2) el codigo la ejecuta
    resultado = consultar_stock.invoke(llamada)  # con un tool_call devuelve un ToolMessage
    historial.append(resultado)                # 3) el RESULTADO vuelve como ToolMessage
final = chat_tools.invoke(historial)           # 4) el modelo redacta la respuesta final
historial.append(final)

print(f"{'clase':<14}{'type':<8}{'rol (formato OpenAI)':<22}contenido / extra")
for m, d in zip(historial, convert_to_openai_messages(historial)):
    extra = m.content
    if isinstance(m, AIMessage) and m.tool_calls:
        extra = f"tool_calls={[(c['name'], c['args'], c['id']) for c in m.tool_calls]}"
    if isinstance(m, ToolMessage):
        extra = f"{m.content!r} (tool_call_id={m.tool_call_id})"
    print(f"{type(m).__name__:<14}{m.type:<8}{d['role']:<22}{extra}")

print("\nFunctionMessage (legado) vs ToolMessage:")
legado = FunctionMessage(content="12 unidades", name="consultar_stock")
actual = ToolMessage(content="12 unidades", tool_call_id="call_1")
print("  FunctionMessage.type =", legado.type, "| campos propios: name (sin tool_call_id)")
print("  ToolMessage.type     =", actual.type, "| campos propios: tool_call_id =", actual.tool_call_id)

# ---------------------------------------------------------------------------
# B) Selectores de ejemplos
# ---------------------------------------------------------------------------
EJEMPLOS = [
    {"entrada": "feliz", "salida": "triste"},
    {"entrada": "alto", "salida": "bajo"},
    {"entrada": "luminoso y soleado", "salida": "oscuro y nublado"},
    {"entrada": "la cafeteria de la esquina abre temprano", "salida": "la cafeteria de la esquina cierra tarde"},
]
ejemplo_prompt = PromptTemplate.from_template("Entrada: {entrada}\nSalida: {salida}")

print("\n=== B1. Por largo (LengthBasedExampleSelector) ===")
por_largo = LengthBasedExampleSelector(examples=EJEMPLOS, example_prompt=ejemplo_prompt, max_length=14)
for texto in ["frio", "una frase de entrada bastante larga para gastar presupuesto de palabras"]:
    elegidos = por_largo.select_examples({"entrada": texto})
    print(f"entrada de {len(texto.split())} palabra(s) -> {len(elegidos)} ejemplos: {[e['entrada'] for e in elegidos]}")

few_shot_largo = FewShotPromptTemplate(
    example_selector=por_largo,  # en lugar de examples=[...]
    example_prompt=ejemplo_prompt,
    prefix="Da el antonimo de cada entrada.",
    suffix="Entrada: {entrada}\nSalida:",
    input_variables=["entrada"],
)
print("--- prompt armado con el selector por largo ---")
print(few_shot_largo.format(entrada="frio"))

print("\n=== B2. Por similitud (SemanticSimilarityExampleSelector) ===")
embeddings = DeterministicFakeEmbedding(size=32)  # vectores pseudoaleatorios por texto: NO semanticos
por_similitud = SemanticSimilarityExampleSelector.from_examples(
    EJEMPLOS, embeddings, InMemoryVectorStore, k=2
)
elegidos = por_similitud.select_examples({"entrada": "feliz"})
print("k=2 para 'feliz':", [e["entrada"] for e in elegidos])
print("(con embeddings reales entrarian los ejemplos mas parecidos en significado; con los falsos, no)")

mmr = MaxMarginalRelevanceExampleSelector.from_examples(EJEMPLOS, embeddings, InMemoryVectorStore, k=2, fetch_k=4)
print("MMR k=2 para 'feliz':", [e["entrada"] for e in mmr.select_examples({"entrada": "feliz"})])

ejemplo_chat = ChatPromptTemplate.from_messages([("human", "{entrada}"), ("ai", "{salida}")])
few_shot_chat = FewShotChatMessagePromptTemplate(
    example_selector=por_similitud, example_prompt=ejemplo_chat, input_variables=["entrada"]
)
prompt_chat = ChatPromptTemplate.from_messages(
    [("system", "Da el antonimo."), few_shot_chat, ("human", "{entrada}")]
)
mensajes = prompt_chat.format_messages(entrada="feliz")
print("mensajes del prompt chat:", [(m.type, m.content) for m in mensajes])

# ---------------------------------------------------------------------------
# C) Parsers sobre la misma informacion: dos personas
# ---------------------------------------------------------------------------
print("\n=== C1. JSON -> dict ===")
salida_json = '{"personas": [{"nombre": "Ana", "edad": 31}, {"nombre": "Luis", "edad": 45}]}'
dato = JsonOutputParser().parse(salida_json)
print(type(dato).__name__, dato)

print("\n=== C2. XML -> dict ===")
salida_xml = "<personas><persona><nombre>Ana</nombre><edad>31</edad></persona></personas>"
dato = XMLOutputParser().parse(salida_xml)  # parser='defusedxml' por defecto (paquete aparte)
print(type(dato).__name__, dato, "<- los valores quedan como str")

print("\n=== C3. CSV -> lista de strings (no tabla) ===")
dato = CommaSeparatedListOutputParser().parse("Ana, Luis, Marta")
print(type(dato).__name__, dato)
tabla = list(csv.DictReader(io.StringIO("nombre,edad\nAna,31\nLuis,45")))  # la tabla la arma tu codigo
print("tabla con csv.DictReader:", tabla)

print("\n=== C4. DataFrame de pandas: consultar, no convertir ===")
try:
    import pandas as pd
    from langchain_classic.output_parsers import PandasDataFrameOutputParser

    df = pd.DataFrame({"nombre": ["Ana", "Luis"], "edad": [31, 45]})
    parser_df = PandasDataFrameOutputParser(dataframe=df)  # le PASAS el DataFrame
    # El modelo no devuelve una tabla: devuelve una CONSULTA ("operacion:columna[filas]").
    print("consulta 'mean:edad[0..1]' ->", parser_df.parse("mean:edad[0..1]"))
except ModuleNotFoundError as e:
    print(f"omitido: falta el paquete {e.name!r} (no esta en requirements.txt); ver las notas.")

print("\n=== C5. Parsear no es validar ===")


class Persona(BaseModel):
    nombre: str
    edad: int


incompleto = '{"nombre": "Ana"}'  # falta 'edad'
print("JsonOutputParser(pydantic_object=...).parse ->", JsonOutputParser(pydantic_object=Persona).parse(incompleto))
try:
    PydanticOutputParser(pydantic_object=Persona).parse(incompleto)
except OutputParserException as e:
    print("PydanticOutputParser.parse -> OutputParserException:", str(e).splitlines()[0][:70], "...")
try:
    JsonOutputParser().parse("Aqui tienes el JSON: {nombre: Ana}")
except OutputParserException as e:
    print("JSON mal formado -> OutputParserException:", str(e).splitlines()[0])

# Salida estructurada nativa: el modelo devuelve la llamada a una tool/esquema y LangChain
# valida contra Persona. Con MODEL=fake se guiona el AIMessage con tool_calls.
args_incompletos = AIMessage("", tool_calls=[{"name": "Persona", "args": {"nombre": "Ana"}, "id": "c1"}])
args_completos = AIMessage("", tool_calls=[{"name": "Persona", "args": {"nombre": "Ana", "edad": 31}, "id": "c2"}])
try:
    obtener_modelo(respuestas_fake=[args_incompletos]).with_structured_output(Persona).invoke("Ana")
except ValidationError as e:
    print("with_structured_output, falta 'edad' ->", type(e).__name__, f"({e.error_count()} error: {e.errors()[0]['loc']})")
ok = obtener_modelo(respuestas_fake=[args_completos]).with_structured_output(Persona).invoke("Ana")
print("with_structured_output, completo ->", repr(ok))
