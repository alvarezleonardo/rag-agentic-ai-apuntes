"""04 - JsonOutputParser con esquema Pydantic e instrucciones de formato.

Docs oficiales:
- https://reference.langchain.com/python/langchain-core/output_parsers/json/JsonOutputParser
- https://docs.langchain.com/oss/python/langchain/structured-output
- https://docs.pydantic.dev/latest/

JsonOutputParser convierte la salida del modelo en un dict de Python.
get_format_instructions() genera el texto que le explica al modelo el esquema.
Nota: con modelos que soportan salida estructurada nativa, la doc oficial
recomienda ademas llm.with_structured_output(Esquema); aqui se muestra el
parser porque es lo que ensena el curso.
"""
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

from modelo import obtener_modelo


class Receta(BaseModel):
    nombre: str = Field(description="Nombre de la receta")
    ingredientes: list[str] = Field(description="Lista de ingredientes")
    minutos: int = Field(description="Tiempo de preparacion en minutos")


parser = JsonOutputParser(pydantic_object=Receta)
print("=== Instrucciones de formato ===")
print(parser.get_format_instructions())

prompt = PromptTemplate(
    template="Dame una receta simple de {plato}.\n{formato}\n",
    input_variables=["plato"],
    partial_variables={"formato": parser.get_format_instructions()},
)

llm = obtener_modelo(
    respuestas_fake=['{"nombre": "Tortilla de papas", "ingredientes": ["papas", "huevos", "aceite"], "minutos": 30}']
)

cadena = prompt | llm | parser
resultado = cadena.invoke({"plato": "tortilla"})
print("\nTipo:", type(resultado).__name__)
print("Resultado:", resultado)

# Validamos con Pydantic: falla si falta un campo o el tipo es incorrecto
receta = Receta(**resultado)
print(f"{receta.nombre}: {len(receta.ingredientes)} ingredientes, {receta.minutos} min")
