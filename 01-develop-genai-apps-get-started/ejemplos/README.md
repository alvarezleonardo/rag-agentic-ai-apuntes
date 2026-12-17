# Ejemplos de LangChain - Develop Generative AI Applications: Get Started

Ejemplos ejecutables, comentados en espanol. Versiones fijadas en `requirements.txt`
(langchain 1.x). Cada archivo lleva arriba el enlace a la documentacion oficial.

## Preparacion

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env     # y editar MODEL segun el proveedor
```

## Ejemplos

| Archivo | Que ensena | Necesita LLM |
|---|---|---|
| `01_prompt_template.py` | `PromptTemplate`, `ChatPromptTemplate`, `partial`, variables | No (offline) |
| `02_few_shot.py` | `FewShotPromptTemplate` y `FewShotChatMessagePromptTemplate` | Solo el final |
| `03_lcel_chain.py` | `prompt \| llm \| parser`, `invoke/batch/stream`, `RunnableParallel`, `RunnablePassthrough` | Si |
| `04_json_output_parser.py` | `JsonOutputParser` con esquema Pydantic e instrucciones de formato | Si |
| `05_tools_agent.py` | `@tool` y agente con `langchain.agents.create_agent` | Si (con tool calling) |
| `07_clasificacion_prompting.py` | Clasificacion de sentimiento zero-shot vs few-shot con `ChatPromptTemplate`, `FewShotChatMessagePromptTemplate` y `prompt \| llm \| StrOutputParser` | Si (o `MODEL=fake`) |
| `08_tuning_vs_contexto.py` | Mismo set de llamadas de clientes: arma un dataset JSONL de fine-tuning (sin llamar a ninguna API de tuning) y resuelve una llamada nueva enviando como contexto los casos mas parecidos (similitud por palabras, juguete de RAG) en `ChatPromptTemplate \| llm \| StrOutputParser` | Si (o `MODEL=fake`) |
| `09_nlp_clasico_vs_llm.py` | NLP clasico con spaCy (tokens, lemma, POS, NER) y stemming NLTK vs lemma; tokens de subpalabra de un LLM con `tiktoken` (BPE); y NER por prompting con `ChatPromptTemplate \| llm \| JsonOutputParser`. Requiere `python -m spacy download es_core_news_sm` | Solo la parte C (o `MODEL=fake`) |
| `10_componentes_prompt.py` | Los 4 componentes de un prompt (instrucciones, contexto, datos de entrada, indicador de salida) con `ChatPromptTemplate`; zero-shot vs few-shot de la misma resena; presupuesto de tokens con `tiktoken` (cuantos ejemplos caben en una ventana) y cadena `prompt \| llm \| StrOutputParser` | Si (o `MODEL=fake`) |
| `11_qa_rag_minimo.py` | Q&A con RAG minimo: documentos en el archivo, `RecursiveCharacterTextSplitter`, embeddings (`DeterministicFakeEmbedding` con `MODEL=fake`, `OllamaEmbeddings` si no; variable `EMBEDDINGS`), `InMemoryVectorStore` con `similarity_search_with_score`, cadena `retriever \| format_docs \| prompt \| llm \| StrOutputParser` con fuentes e historial de 2 turnos. Con fake los resultados de la busqueda no son semanticos | Si (o `MODEL=fake`) |
| `12_cot_self_consistency.py` | Chain-of-thought y self-consistency: el mismo problema con prompt directo vs CoT con delimitador `Respuesta final:`; N muestras con `temperature` > 0, extraccion con regex y votacion con `collections.Counter`. Con fake las muestras estan guionadas (3 vs 2) | Si (o `MODEL=fake`) |
| `13_lcel_y_langgraph.py` | LCEL en detalle: `RunnableSequence` vs `\|` con el tipo de cada paso, `RunnableParallel` (error del dict pelado, `dict \| dict`, tiempo paralelo vs secuencial, `batch` con `max_concurrency`), `RunnablePassthrough.assign` + `itemgetter`, `with_fallbacks`/`with_retry`, y un `StateGraph` de LangGraph con dos nodos que ejecutan cadenas LCEL y una arista condicional | Si (o `MODEL=fake`) |
| `14_aplicaciones_langchain.py` | Cuatro aplicaciones tipicas (resumen, extraccion con `JsonOutputParser` + Pydantic, QA con regla "No se", generacion de email), cada una `prompt \| llm \| parser`; y chain-of-thought (1 llamada) vs prompt chaining (2 llamadas encadenadas) | Si (o `MODEL=fake`) |
| `15_resumen_map_reduce.py` | Resumen de un texto largo: un solo prompt vs map-reduce con `.batch`; extraccion de cifras a un esquema Pydantic y verificacion en codigo de que cada cifra este en el texto | Si (o `MODEL=fake`) |
| `16_mensajes_selectores_parsers.py` | Mensajes y parsers sin red: modelo de texto vs chat model, ciclo completo de tool (`AIMessage` con `tool_calls` -> ejecucion en codigo -> `ToolMessage` -> respuesta); selectores de ejemplos (`LengthBasedExampleSelector`, `SemanticSimilarityExampleSelector`, MMR) conectados a `FewShotPromptTemplate`/`FewShotChatMessagePromptTemplate` (con embeddings falsos: no semantico); y parsers JSON, XML, CSV y pandas sobre los mismos datos, con la diferencia entre parsear y validar (`PydanticOutputParser`, `with_structured_output`). El tramo de pandas se omite si el paquete no esta instalado | Si (o `MODEL=fake`) |
| `17_cadenas_memoria_agentes.py` | Cadena de 3 pasos (ubicacion -> plato -> receta -> tiempo): `\|` simple (solo queda la ultima salida) vs `RunnablePassthrough.assign` (se conservan las cuatro), y la version vieja `LLMChain` + `SequentialChain` si `langchain-classic` esta instalado; memoria a mano con `InMemoryChatMessageHistory` (leer antes, escribir despues, mensajes que recibe el modelo en el turno 2) y `trim_messages`, y la via actual `create_agent` + `InMemorySaver` con dos `thread_id`; agente de datos seguro sobre una tabla en memoria con una tool de solo lectura y operaciones y columnas en lista blanca (sin ejecutar codigo del modelo; un pedido invalido vuelve como error) y `ModelCallLimitMiddleware`. Con fake se ve la mecanica, no la calidad | Si (o `MODEL=fake`); la parte C necesita tool calling |
| `18_app_completa_langchain.py` | Mini aplicacion de atencion al cliente que junta lo anterior: plantillas, tres ramas en paralelo (`RunnableParallel`: tono, resumen y ticket), salida estructurada validada con `PydanticOutputParser` y reintento que le devuelve el error al modelo, un agente (`create_agent`) con memoria por conversacion (`InMemorySaver` + `thread_id`), una tool de solo lectura (`estado_pedido`) con manejo de errores (`wrap_tool_call`) y tope de vueltas, y la respuesta en streaming. Con fake las respuestas estan guionadas (el primer ticket sale invalido a proposito para ver el reintento); con un modelo real el guion se ignora y hace falta tool calling | Si (o `MODEL=fake`); la parte del agente necesita tool calling |
| `19_documentos_y_busqueda.py` | Cadena de ingesta y busqueda sin red: loaders minimos (txt, csv, html) a `Document` con metadata; `CharacterTextSplitter` vs `RecursiveCharacterTextSplitter` con estadisticas, solapamiento y `add_start_index`; embeddings lexicos propios (bolsa de palabras con hash estable, sin sinonimos); `InMemoryVectorStore` con puntajes, filtro por metadata, MMR y umbral de puntaje; dos corpus mezclados vs separados y duplicados al re-indexar; padre-hijo a mano; y un RAG en LCEL (reemplazo de `RetrievalQA`) con fuentes calculadas en codigo y negativa sin llamar al modelo. Con fake la busqueda es lexica, no semantica, y la respuesta esta guionada | Si (o `MODEL=fake`); no necesita red |
| `20_temperatura_memoria_react.py` | Temperatura como simulacion (softmax con T = 0.1, 0.8 y 1.5 sobre logits inventados, muestreo con semilla); memoria completa vs ventana vs resumen + ultimos turnos midiendo caracteres por turno y el dato que se pierde; y un agente ReAct textual a mano (prompt, parser con regex, bucle con tope de pasos, error de formato y herramienta desconocida como observacion, corte en `Observation:`) con una calculadora segura basada en `ast` (sin `eval`) que rechaza un intento malicioso. Con fake las respuestas del modelo estan guionadas | Si (o `MODEL=fake`) |
| `06_flask_app/` | Flask con `POST /generar` que devuelve JSON desde una cadena, y `index.html` | Si |
| `modelo.py` | Helper: `init_chat_model` segun `MODEL`, o modelo falso | - |

## Como correr

Desde la raiz del repo:

```bash
.venv/bin/python 01-develop-genai-apps-get-started/ejemplos/01_prompt_template.py
MODEL=fake .venv/bin/python 01-develop-genai-apps-get-started/ejemplos/03_lcel_chain.py
MODEL=fake .venv/bin/python 01-develop-genai-apps-get-started/ejemplos/18_app_completa_langchain.py
MODEL=fake .venv/bin/python 01-develop-genai-apps-get-started/ejemplos/19_documentos_y_busqueda.py
MODEL=fake .venv/bin/python 01-develop-genai-apps-get-started/ejemplos/06_flask_app/app.py
```

## Cambiar de proveedor (variable `MODEL`, formato `proveedor:modelo`)

- `MODEL=fake`: modelo simulado de LangChain, sin red ni claves. Devuelve respuestas
  guionadas, sirve para ver la mecanica (no la calidad).
- `MODEL=ollama:llama3.2` (default): local y gratis. Instalar Ollama, `ollama pull llama3.2`
  y dejar el servidor corriendo. Para el agente (ejemplo 05) hay que usar un modelo con
  tool calling.
- `MODEL=openai:gpt-4o-mini`: requiere `OPENAI_API_KEY` en `.env`.
- `MODEL=ibm:<modelo>`: requiere `pip install langchain-ibm` y credenciales de watsonx.

## Documentacion oficial por concepto

- Modelos e `init_chat_model`: https://docs.langchain.com/oss/python/langchain/models
- PromptTemplate: https://reference.langchain.com/python/langchain-core/prompts/prompt/PromptTemplate
- ChatPromptTemplate: https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate
- Few-shot: https://reference.langchain.com/python/langchain-core/prompts/few_shot/FewShotPromptTemplate
- LCEL / Runnables: https://reference.langchain.com/python/langchain-core/runnables/base/RunnableSequence
- Salida estructurada y JsonOutputParser: https://docs.langchain.com/oss/python/langchain/structured-output
- Mensajes: https://docs.langchain.com/oss/python/langchain/messages y ToolMessage: https://reference.langchain.com/python/langchain-core/messages/tool/ToolMessage
- Example selectors: https://reference.langchain.com/python/langchain-core/example_selectors
- Output parsers: https://reference.langchain.com/python/langchain-core/output_parsers
- Retrieval/RAG: https://docs.langchain.com/oss/python/langchain/retrieval y vector stores: https://docs.langchain.com/oss/python/integrations/vectorstores
- Chroma (colecciones y agregar datos): https://docs.trychroma.com/docs/collections/manage-collections y https://docs.trychroma.com/docs/collections/add-data
- ReAct (paper): https://arxiv.org/abs/2210.03629 y modulo `ast` de Python: https://docs.python.org/3/library/ast.html
- Tools: https://docs.langchain.com/oss/python/langchain/tools
- Agentes: https://docs.langchain.com/oss/python/langchain/agents y middleware: https://docs.langchain.com/oss/python/langchain/middleware/built-in
- Memoria de corto plazo: https://docs.langchain.com/oss/python/langchain/short-term-memory y de largo plazo (store): https://docs.langchain.com/oss/python/langchain/long-term-memory
- Streaming: https://docs.langchain.com/oss/python/langchain/streaming y observabilidad: https://docs.langchain.com/oss/python/langchain/observability
- Embeddings (integraciones): https://docs.langchain.com/oss/python/integrations/text_embedding
- Migracion a v1 (chains y memoria viejas): https://docs.langchain.com/oss/python/migrate/langchain-v1
- Prompt chaining: https://docs.langchain.com/oss/python/langgraph/workflows-agents
- LangGraph (grafo de estados): https://docs.langchain.com/oss/python/langgraph/graph-api
- Ollama: https://docs.langchain.com/oss/python/integrations/chat/ollama y https://docs.ollama.com
- spaCy: https://spacy.io/usage/linguistic-features, NLTK: https://www.nltk.org/api/nltk.stem.snowball.html, tiktoken: https://github.com/openai/tiktoken
- Flask: https://flask.palletsprojects.com/en/stable/quickstart/
