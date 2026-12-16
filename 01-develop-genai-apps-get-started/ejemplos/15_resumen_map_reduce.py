"""15 - Resumen de un texto largo (un solo prompt vs map-reduce) y extraccion de cifras verificada.

Docs oficiales:
- RecursiveCharacterTextSplitter: https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter
- Runnable.batch (corre invoke en paralelo con un pool de hilos; max_concurrency lo limita): https://reference.langchain.com/python/langchain-core/runnables/base/Runnable/batch
- Parallelization como patron de workflow: https://docs.langchain.com/oss/python/langgraph/workflows-agents
- Dividir documentos en chunks: https://docs.langchain.com/oss/python/langchain/knowledge-base
- Limite de contexto (ContextOverflowError): https://docs.langchain.com/oss/python/langchain/models
- Lost in the Middle (Liu et al. 2023): https://arxiv.org/abs/2307.03172

Tres partes, sobre un reporte inventado de una empresa ficticia (Andina Logistica S.A.):
  A) Resumen en UN solo prompt: sirve si el texto entra en la ventana de contexto (1 llamada).
  B) Map-reduce: se divide el texto, cada fragmento se resume por separado con `.batch` (map)
     y una cadena combina los resumenes parciales (reduce). N + 1 llamadas (aca N = 6 fragmentos).
  C) Extraccion de cifras a un esquema Pydantic + verificacion EN CODIGO de que cada cifra
     aparezca literal en el texto fuente. Se muestra un caso con una cifra inventada.

Idea central: dividir NO mejora la precision por si mismo. Se usa porque el texto no entra o
para paralelizar, y se paga con relaciones entre partes que pueden perderse (ver B).

Con MODEL=fake las respuestas estan guionadas: se ve la mecanica, no la calidad. En el map
se usa max_concurrency=1 para que el modelo falso (que responde en ciclo) conteste en orden
y la salida sea determinista; con un modelo real se puede subir la concurrencia.
"""
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from modelo import obtener_modelo

# Reporte inventado (no corresponde a ninguna empresa real). Un parrafo por tema.
REPORTE = (
    "Andina Logistica S.A. - Reporte del tercer trimestre de 2026.\n"
    "Ingresos. Los ingresos del trimestre fueron de $ 840.000.000, contra $ 780.000.000 del "
    "trimestre anterior, lo que implica una suba de 7,7 %. El transporte de carga refrigerada "
    "explico la mayor parte del aumento.\n\n"
    "Costos. El costo del combustible subio 14 % y paso a representar el 31 % de los costos "
    "operativos. La empresa renegocio contratos con dos proveedores, pero el efecto recien "
    "se vera en el cuarto trimestre.\n\n"
    "Flota. Se incorporaron 18 camiones nuevos, con lo que la flota llego a 212 unidades. "
    "La edad promedio bajo a 4,2 anos, y eso redujo los costos de mantenimiento correctivo.\n\n"
    "Riesgos. Un solo cliente concentra el 26 % de los ingresos. Ademas, una parte de los "
    "contratos esta en dolares y el resultado depende del tipo de cambio.\n\n"
    "Perspectivas. La gerencia espera cerrar el ano con ingresos cercanos a $ 3.400.000.000 "
    "y abrir un centro de distribucion en Mendoza durante 2027."
)

# --- Division del texto ----------------------------------------------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=0)
fragmentos = splitter.split_text(REPORTE)
print("=== Division del texto ===")
print(f"{len(REPORTE)} caracteres -> {len(fragmentos)} fragmentos (chunk_size=250, overlap=0)")
for i, f in enumerate(fragmentos, 1):
    print(f"  [{i}] ({len(f)} car.) {f[:60].replace(chr(10), ' ')}...")
assert len(fragmentos) == 6, "las respuestas falsas estan escritas para 6 fragmentos"

# --- A) Un solo prompt ---------------------------------------------------------------------
print("\n=== A) Resumen en un solo prompt (1 llamada) ===")
prompt_resumen = ChatPromptTemplate.from_template(
    "Resume el siguiente reporte en 3 oraciones, en espanol. No agregues cifras que no esten.\n\n{texto}"
)
llm_a = obtener_modelo(
    respuestas_fake=[
        "Andina Logistica subio sus ingresos 7,7 % hasta $ 840.000.000 en el tercer trimestre de 2026, "
        "impulsada por la carga refrigerada. El combustible (+14 %) presiono los costos, aunque la flota "
        "renovada (212 camiones) bajo el mantenimiento. Un cliente concentra el 26 % de los ingresos y "
        "parte de los contratos depende del dolar."
    ]
)
print((prompt_resumen | llm_a | StrOutputParser()).invoke({"texto": REPORTE}))

# --- B) Map-reduce -------------------------------------------------------------------------
print("\n=== B) Map-reduce (6 llamadas en el map + 1 en el reduce) ===")
prompt_map = ChatPromptTemplate.from_template(
    "Resume en una oracion este fragmento de un reporte. Conserva las cifras.\n\n{texto}"
)
llm_map = obtener_modelo(
    respuestas_fake=[  # una por fragmento, en orden
        "Reporte del tercer trimestre de 2026 de Andina Logistica S.A.",
        "Los ingresos fueron de $ 840.000.000 (+7,7 %), por la carga refrigerada.",
        "El combustible subio 14 % y es el 31 % de los costos; el efecto de la renegociacion llega en el cuarto trimestre.",
        "La flota sumo 18 camiones (212 en total) y bajo la edad promedio a 4,2 anos.",
        "Un cliente concentra el 26 % de los ingresos y parte de los contratos esta en dolares.",
        "La gerencia proyecta ingresos de $ 3.400.000.000 en el ano y un centro de distribucion en Mendoza en 2027.",
    ]
)
cadena_map = prompt_map | llm_map | StrOutputParser()
# map: una llamada por fragmento. max_concurrency=1 -> orden determinista con el modelo falso.
parciales = cadena_map.batch([{"texto": f} for f in fragmentos], config={"max_concurrency": 1})
for i, p in enumerate(parciales, 1):
    print(f"  parcial {i}: {p}")

prompt_reduce = ChatPromptTemplate.from_template(
    "Combina estos resumenes parciales en un unico resumen de 3 oraciones, sin repetir.\n\n{parciales}"
)
llm_reduce = obtener_modelo(
    respuestas_fake=[
        "Andina Logistica crecio 7,7 % en ingresos ($ 840.000.000) en el tercer trimestre de 2026, pero el "
        "combustible subio 14 %. Renovo la flota (212 camiones). Un cliente concentra el 26 % de los ingresos."
    ]
)
cadena_reduce = prompt_reduce | llm_reduce | StrOutputParser()  # reduce: una llamada
print("\nreduce:", cadena_reduce.invoke({"parciales": "\n".join(f"- {p}" for p in parciales)}))
print(
    "\nQue se pierde: cada parcial se escribio sin ver los demas. Si 'combustible +14 %' y 'contratos en "
    "dolares' se relacionan, esa relacion solo sobrevive si algun parcial la menciona. El reduce no puede "
    "recuperar lo que el map descarto."
)

# --- C) Extraccion de cifras con verificacion en codigo -----------------------------------
print("\n=== C) Extraccion a esquema Pydantic + verificacion contra el texto ===")


class Cifra(BaseModel):
    nombre: str = Field(description="Que mide la cifra, por ejemplo 'ingresos'")
    valor: str = Field(description="La cifra COPIADA TAL CUAL del texto, con su formato")


class CifrasReporte(BaseModel):
    cifras: list[Cifra]


parser = PydanticOutputParser(pydantic_object=CifrasReporte)
prompt_cifras = ChatPromptTemplate.from_template(
    "Extrae las cifras del reporte. Copia cada valor tal cual aparece. Si no esta, no lo inventes.\n"
    "{formato}\n\nReporte:\n{texto}"
).partial(formato=parser.get_format_instructions())

BIEN = (
    '{"cifras": [{"nombre": "ingresos", "valor": "$ 840.000.000"}, '
    '{"nombre": "suba de ingresos", "valor": "7,7 %"}, '
    '{"nombre": "camiones nuevos", "valor": "18"}, '
    '{"nombre": "concentracion en un cliente", "valor": "26 %"}]}'
)
# Mismo formato pero con una cifra que el modelo "invento" (no esta en el reporte).
INVENTADA = BIEN.replace('"26 %"', '"62 %"')


def cifras_no_encontradas(datos: CifrasReporte, texto: str) -> list[Cifra]:
    """Devuelve las cifras cuyo valor NO aparece literal en el texto fuente."""
    return [c for c in datos.cifras if c.valor not in texto]


for rotulo, respuesta in [("respuesta correcta", BIEN), ("respuesta con una cifra inventada", INVENTADA)]:
    llm_c = obtener_modelo(respuestas_fake=[respuesta])
    datos = (prompt_cifras | llm_c | parser).invoke({"texto": REPORTE})
    faltan = cifras_no_encontradas(datos, REPORTE)
    print(f"\n[{rotulo}] {len(datos.cifras)} cifras extraidas")
    if faltan:
        for c in faltan:
            print(f"  RECHAZADA: {c.nombre} = {c.valor!r} no aparece en el texto -> revisar a mano")
    else:
        print("  OK: todas las cifras aparecen literal en el texto")

# El calculo se hace con codigo, no con el LLM: la variacion se recalcula a partir de los numeros.
actual, anterior = 840_000_000, 780_000_000
print(f"\nVariacion recalculada en codigo: {(actual - anterior) / anterior * 100:.1f} %".replace(".", ","))
print(
    "Limite: que el valor aparezca en el texto prueba que no es inventado, no que sea la cifra correcta "
    "para ese nombre (el modelo podria asignar '26 %' a otro concepto). Eso se revisa con muestreo humano."
)
