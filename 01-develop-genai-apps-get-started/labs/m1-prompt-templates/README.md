# Lab M1: practica de prompting, plantillas y LCEL

Notebook propio del modulo 1 del curso 01. Explicacion y conceptos en
[`notas.md`](../../notas.md#m1--lab--practica-de-prompting-plantillas-y-lcel).

| Archivo | Que es |
|---|---|
| `practica-prompting.ipynb` | Nueve temas con ejercicios (consigna, celda con `TODO` y solucion de ejemplo). Sin outputs guardados |

## Que practica

1. Parametros de generacion: greedy vs muestreo, `top_k=1` anula `temperature` y `top_p`, `seed`.
2. Zero-shot, one-shot y few-shot (tickets de biblioteca y de gimnasio).
3. Chain-of-thought con una linea final `Respuesta final:` extraible con regex.
4. Self-consistency real: N muestras con temperatura mayor que 0, regex y voto con `Counter`.
5. `PromptTemplate` y `ChatPromptTemplate` (variables, llaves literales).
6. LCEL: `prompt | llm | StrOutputParser()` y `batch`.
7. Salida estructurada: `JsonOutputParser` con Pydantic, `with_structured_output` y manejo de `OutputParserException`.
8. Bug de late binding: funcion que lee una global vs template ligado a la cadena.
9. Chat sin memoria: el historial se reenvia en cada llamada.

## Como correrlo

Desde la raiz del repo, con el entorno de `requirements.txt` instalado y Jupyter (o VS Code) apuntando a `.venv`. El notebook ajusta solo la ruta a `ejemplos/modelo.py`.

- `MODEL=fake`: sin red ni claves, respuestas guionadas (muestra la mecanica, no la calidad).
- Ollama: `MODEL=ollama:llama3.2` en `.env`. Los parametros de watsonx se ignoran; la temperatura sale de `TEMPERATURE`.
- watsonx.ai con credenciales propias: `WATSONX_APIKEY`, `WATSONX_PROJECT_ID`, `WATSONX_MODEL_ID` (y `WATSONX_URL` si no es us-south) y `pip install langchain-ibm`. Tiene costo propio.

Sin Jupyter, las celdas de codigo se extraen a un `.py` y se corren con `MODEL=fake .venv/bin/python archivo.py`.
