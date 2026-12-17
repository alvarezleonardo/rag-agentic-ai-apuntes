# Glosario — IA generativa, RAG y agentes

Glosario propio de los terminos y herramientas que aparecen a lo largo de la especializacion (curso 01 "Develop Generative AI Applications: Get Started" y siguientes). Los enlaces son solo de fuentes oficiales (documentacion del proyecto, papers en arXiv, paginas de IBM), verificados con HTTP 200 el 05/12/2026.

Cursos del certificado (segun el README): 01 Get Started, 02 Build RAG, 03 Vector DBs, 04 Advanced RAG, 05 Multimodal, 06 Fundamentals of Agents, 07 LangChain y LangGraph, 08 LangGraph/CrewAI/AutoGen/BeeAI, 09 MCP, 10 Capstone.

## Conceptos centrales

| Termino (ES / EN) | Definicion | Ejemplo | Link oficial | Cursos |
|---|---|---|---|---|
| Modelo de lenguaje grande / Large Language Model (LLM) | Modelo de red neuronal entrenado con enormes volumenes de texto que predice el siguiente token y, por eso, puede generar, resumir, traducir o razonar sobre texto. | OpenAI o1, Claude, LLaMA | [IBM: LLMs](https://www.ibm.com/think/topics/large-language-models) · [Claude](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview) · [Llama](https://www.llama.com/) | 01-10 |
| Prompt / Prompting | Instruccion o contexto que se le da al modelo; la calidad del prompt condiciona la calidad de la salida. | "Resumi este texto en 3 puntos" | [IBM: prompt engineering](https://www.ibm.com/think/topics/prompt-engineering) | 01, 02, 06 |
| Plantilla de prompt / Prompt template | Prompt con variables que se rellenan en tiempo de ejecucion, para reutilizarlo de forma consistente. | `"Explica {concepto} para alguien sin conocimientos previos"` | [LangChain: models/prompts](https://docs.langchain.com/oss/python/langchain/models) | 01, 02, 06, 07 |
| Generacion aumentada por recuperacion / Retrieval-Augmented Generation (RAG) | Tecnica que busca informacion relevante en una base externa y la inyecta en el prompt antes de generar, para respuestas actualizadas y fundamentadas. | Chatbot que responde con tus PDFs | [Paper (arXiv 2005.11401)](https://arxiv.org/abs/2005.11401) · [IBM: RAG](https://www.ibm.com/think/topics/retrieval-augmented-generation) | 02, 03, 04, 07, 10 |
| Recuperador / Retriever | Componente que, dada una consulta, devuelve los k fragmentos mas relevantes de un indice o base de datos. | FAISS, Elasticsearch | [FAISS](https://faiss.ai/) · [Elastic: busqueda vectorial](https://www.elastic.co/docs/solutions/search/vector) · [LangChain: retrieval](https://docs.langchain.com/oss/python/langchain/retrieval) | 02, 03, 04, 10 |
| Agente / Agent | Sistema en el que un LLM decide que acciones tomar, que herramientas llamar y cuando terminar, en un bucle hasta cumplir un objetivo. | AutoGPT, agentes de LangChain | [IBM: AI agents](https://www.ibm.com/think/topics/ai-agents) · [LangChain: agents](https://docs.langchain.com/oss/python/langchain/agents) · [AutoGPT](https://github.com/Significant-Gravitas/AutoGPT) | 06, 07, 08, 10 |
| Sistema multiagente / Multi-agent system | Varios agentes especializados que colaboran, cada uno con un rol, coordinados por un orquestador. | Equipo investigador + redactor + critico en CrewAI | [IBM: multiagent system](https://www.ibm.com/think/topics/multiagent-system) · [CrewAI](https://docs.crewai.com/) · [LangChain: multi-agent](https://docs.langchain.com/oss/python/langchain/multi-agent) | 07, 08, 10 |
| Cadena de pensamiento / Chain-of-thought (CoT) | Tecnica de prompting que pide al modelo razonar paso a paso antes de dar la respuesta final, lo que mejora tareas de razonamiento. | "Pensemos paso a paso" (Let's think step by step) | [Paper (arXiv 2201.11903)](https://arxiv.org/abs/2201.11903) · [IBM: CoT](https://www.ibm.com/think/topics/chain-of-thoughts) | 01, 06, 07 |
| Mitigacion de alucinaciones / Hallucination mitigation | Conjunto de tecnicas para reducir respuestas inventadas: RAG (anclar en datos), fine-tuning y restricciones en el prompt (prompt constraints). | "Responde solo con el contexto; si no sabes, decilo" | [IBM: AI hallucinations](https://www.ibm.com/think/topics/ai-hallucinations) | 01, 02, 04 |
| Base de datos vectorial / Vector database | Base que almacena embeddings y permite busqueda por similitud (vecinos mas cercanos) de forma eficiente. | Pinecone, Chroma, Weaviate | [Pinecone](https://docs.pinecone.io/) · [Chroma](https://docs.trychroma.com/) · [Weaviate](https://docs.weaviate.io/weaviate) · [IBM: vector database](https://www.ibm.com/think/topics/vector-database) | 03, 04, 10 |
| Orquestacion / Orchestration | Coordinar prompts, modelos, herramientas, memoria y recuperacion en un flujo de aplicacion. | LangChain, LlamaIndex | [IBM: LLM orchestration](https://www.ibm.com/think/topics/llm-orchestration) · [LangChain](https://docs.langchain.com/oss/python/langchain/overview) · [LlamaIndex](https://developers.llamaindex.ai/python/framework/) | 01, 02, 06-08 |
| Ajuste fino / Fine-tuning | Continuar el entrenamiento de un modelo base con datos propios para especializarlo. Variantes eficientes: LoRA (adaptadores de bajo rango) y QLoRA (LoRA sobre un modelo cuantizado). | LoRA, QLoRA | [IBM: fine-tuning](https://www.ibm.com/think/topics/fine-tuning) · [LoRA (arXiv 2106.09685)](https://arxiv.org/abs/2106.09685) · [QLoRA (arXiv 2305.14314)](https://arxiv.org/abs/2305.14314) | 05 y aplicado en 01 (conceptual) |
| Mensajes / Messages | Unidad de entrada y salida de un chat model: lleva un rol (system, human, AI, tool), un contenido y metadatos. El `AIMessage` puede pedir llamadas a tools (`tool_calls`) y el `ToolMessage` devuelve el resultado; `FunctionMessage` es legado. | `[SystemMessage("..."), HumanMessage("...")]` | [LangChain: messages](https://docs.langchain.com/oss/python/langchain/messages) · [ToolMessage](https://reference.langchain.com/python/langchain-core/messages/tool/ToolMessage) | 01, 06, 07 |
| Selector de ejemplos / Example selector | Componente que elige, segun la entrada, que ejemplos few-shot entran en el prompt: por largo, por similitud de embeddings o por similitud con diversidad (MMR). | `SemanticSimilarityExampleSelector` | [LangChain: example selectors](https://reference.langchain.com/python/langchain-core/example_selectors) | 01, 02 |
| Analizador de salida / Output parser | Componente que convierte la respuesta del modelo en un dato de Python (`str`, `dict`, lista u objeto). Parsear da forma; validar contra un esquema lo hacen `PydanticOutputParser` o `with_structured_output`. | `JsonOutputParser` | [LangChain: output parsers](https://reference.langchain.com/python/langchain-core/output_parsers) · [structured output](https://docs.langchain.com/oss/python/langchain/structured-output) | 01, 02, 07 |
| Cadena / Chain | Secuencia de pasos donde la salida de uno es la entrada del siguiente; el programador fija el recorrido. En v1 se escribe con LCEL (`a \| b \| c`); `RunnablePassthrough.assign` conserva las salidas intermedias. `LLMChain` y `SequentialChain` son legado (`langchain-classic`). | `prompt \| llm \| parser` | [LangChain: Runnable](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable) · [RunnablePassthrough](https://reference.langchain.com/python/langchain-core/runnables/passthrough/RunnablePassthrough) | 01, 02, 07 |
| Memoria de corto plazo / Short-term memory | Historial de la conversacion que la app reenvia al modelo en cada llamada (el modelo no recuerda por si solo). En v1: `create_agent` con `checkpointer` y un `thread_id` por conversacion; las clases `Conversation*Memory` y `RunnableWithMessageHistory` estan deprecadas. | `create_agent(..., checkpointer=InMemorySaver())` | [LangChain: short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory) | 01, 06, 07 |
| Embedding / Embedding (vector de significado) | Lista de numeros que representa el significado de un texto: textos parecidos dan vectores cercanos. Se usa para buscar por similitud y para elegir ejemplos o fragmentos relevantes. Los embeddings falsos del repo (`DeterministicFakeEmbedding`) no son semanticos. | `OllamaEmbeddings(model="nomic-embed-text")` | [LangChain: integraciones de embeddings](https://docs.langchain.com/oss/python/integrations/text_embedding) | 01, 02, 03, 04 |
| Cargador de documentos / Document loader | Componente que convierte una fuente (archivo, PDF, pagina web) en una lista de `Document`, cada uno con `page_content` y `metadata`. Cuanto abarca un `Document` (archivo, pagina, fila) depende del loader. | `PyPDFLoader` (un `Document` por pagina) | [LangChain: busqueda semantica](<https://docs.langchain.com/oss/python/langchain/knowledge-base>) · [Document](https://reference.langchain.com/python/langchain-core/documents/base/Document) | 01, 02, 04 |
| Fragmento y solapamiento / Chunk and overlap | Un fragmento es el trozo de texto de tamano acotado que se vectoriza y se recupera; el solapamiento repite el final de uno al inicio del siguiente para no cortar ideas en el borde. En los splitters por defecto se miden en caracteres, no en tokens. | `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)` | [LangChain: busqueda semantica](<https://docs.langchain.com/oss/python/langchain/knowledge-base>) | 01, 02, 04 |
| Umbral de puntaje / Score threshold | Puntaje minimo de similitud para considerar relevante un fragmento recuperado. Sin umbral, una busqueda siempre devuelve los k mas cercanos aunque ninguno sirva; con umbral se puede responder "no lo se". Depende del modelo de embeddings. | Descartar fragmentos con puntaje menor a 0,25 | [LangChain: retrieval](https://docs.langchain.com/oss/python/langchain/retrieval) | 02, 04 |
| Relevancia marginal maxima / Maximal marginal relevance (MMR) | Criterio de seleccion que equilibra relevancia con la consulta y diversidad respecto de lo ya elegido, para evitar fragmentos casi repetidos. Se controla con un parametro lambda (1 = similitud pura). | `max_marginal_relevance_search(q, k=3, fetch_k=8, lambda_mult=0.5)` | [Carbonell y Goldstein, 1998](https://www.cs.cmu.edu/~jgc/publication/The_Use_MMR_Diversity_Based_LTMIR_1998.pdf) | 01, 04 |
| Recuperador padre-hijo / Parent-child (parent document) retriever | Se indexan fragmentos chicos (hijos) para buscar con precision y se devuelve el fragmento grande (padre) al que pertenecen, sin repetidos. Cuesta mantener dos almacenes. | `ParentDocumentRetriever` (hoy en `langchain_classic.retrievers`) | [LangChain: retrieval](https://docs.langchain.com/oss/python/langchain/retrieval) | 04 |
| Herramienta / Tool | Funcion con docstring y type hints que el modelo puede pedir que se ejecute (`AIMessage.tool_calls`); la ejecuta el codigo y el resultado vuelve como `ToolMessage`. El docstring es lo que lee el modelo para decidir cuando y como usarla. | `@tool def estado_pedido(numero: str) -> str` | [LangChain: tools](https://docs.langchain.com/oss/python/langchain/tools) | 01, 06, 07, 09 |
| Transmision en flujo / Streaming | Recibir la respuesta en trozos a medida que se genera, en vez de esperar a que termine. Mejora la espera percibida; un paso intermedio que necesite la entrada completa lo corta. | `for trozo in cadena.stream(entrada)` | [LangChain: streaming](https://docs.langchain.com/oss/python/langchain/streaming) | 01, 07 |
| Asincronia / Async | Estilo de programacion (`async`/`await`) en el que varias esperas de red se superponen en lugar de ir una detras de otra. Cada `Runnable` trae `ainvoke`, `abatch` y `astream`. | `await cadena.ainvoke(entrada)` | [Python: asyncio](https://docs.python.org/3/library/asyncio.html) | 01, 07 |
| Memoria de largo plazo / Long-term memory (store) | Datos que sobreviven entre conversaciones (preferencias, hechos del usuario), guardados como documentos JSON bajo un `namespace` y una `key`; distinta de la memoria de corto plazo, que es el historial de un solo hilo. | `store.put(("clientes", "ana"), "preferencias", {...})` | [LangChain: long-term memory](https://docs.langchain.com/oss/python/langchain/long-term-memory) | 06, 07 |
| Entorno aislado / Sandbox | Entorno donde se ejecuta codigo no confiable (por ejemplo, el que escribe un modelo) con limites: sin red, con tope de memoria, CPU y tiempo, y permisos minimos. Un subproceso con timeout no alcanza: no aisla archivos ni red. | `docker run --network none --memory 256m ...` | [Docker: limites de recursos](https://docs.docker.com/engine/containers/resource_constraints/) · [Docker: red `none`](https://docs.docker.com/engine/network/drivers/none/) | 01, 06 |
| Parametros de generacion / Generation parameters | Ajustes del modelo al llamarlo: `temperature` (azar), `max_tokens` (tope de la respuesta), `top_p`, `stop`, `timeout`, `max_retries`. Los nombres cambian por proveedor y uno desconocido puede ignorarse sin error (en Ollama el tope es `num_predict`). | `init_chat_model("openai:gpt-4o-mini", temperature=0, max_tokens=300)` | [LangChain: models](https://docs.langchain.com/oss/python/langchain/models) | 01, 02 |
| Operador pipe / Pipe operator (`\|`) | En LCEL, `a \| b` crea un `RunnableSequence`: la salida de `a` es la entrada de `b`. Funciona porque `Runnable` define `__or__` y `__ror__`; hace falta un `Runnable` a un lado, y `dict \| dict` es la union de diccionarios de Python, no una cadena. | `prompt \| llm \| parser` | [Python: modelo de datos](https://docs.python.org/3/reference/datamodel.html) · [LangChain: Runnable](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable) | 01, 02, 07 |

## Herramientas y frameworks

| Termino (ES / EN) | Definicion | Ejemplo | Link oficial | Cursos |
|---|---|---|---|---|
| Hugging Face | Plataforma y librerias abiertas (Hub, Transformers, Diffusers) para compartir y usar modelos y datasets. | GPT-2, BERT, Stable Diffusion | [Docs](https://huggingface.co/docs) · [GPT-2](https://huggingface.co/openai-community/gpt2) · [BERT](https://huggingface.co/google-bert/bert-base-uncased) · [Stable Diffusion XL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | 05 |
| LangChain | Framework para construir apps y agentes con LLM (modelos, prompts, herramientas, retrieval). | Cadena prompt -> modelo -> parser | [Docs](https://docs.langchain.com/oss/python/langchain/overview) | 01, 02, 04, 06, 07, 10 |
| LangGraph | Libreria de LangChain para agentes con estado, multiactor y flujos con ciclos, modelados como grafo (nodos, aristas, estado). | Agente con bucle de reflexion | [Docs](https://docs.langchain.com/oss/python/langgraph/overview) | 07, 08, 10 |
| AutoGen / AG2 | Framework multiagente basado en conversaciones. Ver nota de estado abajo: AutoGen (Microsoft) esta archivado; AG2 es su continuacion comunitaria. | Agentes que conversan para resolver una tarea | [AutoGen](https://microsoft.github.io/autogen/stable/) · [AG2](https://docs.ag2.ai/) | 08 (AG2) |
| CrewAI | Framework para equipos de agentes con roles, tareas y herramientas. | Crew: investigador + redactor | [Docs](https://docs.crewai.com/) | 08 |
| BeeAI Framework | Framework open source "ligero" para sistemas multiagente listos para produccion, en Python o TypeScript; alojado por la Linux Foundation. | Agente con herramientas y memoria | [Docs](https://framework.beeai.dev/introduction/welcome) · [GitHub](https://github.com/i-am-bee/beeai-framework) | 08 |
| LlamaIndex | Framework centrado en conectar datos propios con LLM (ingesta, indices, query engines, RAG). | Indexar PDFs y consultarlos | [Docs](https://developers.llamaindex.ai/python/framework/) | 02, 04 |
| FAISS | Libreria (Meta) para busqueda de similitud y clustering de vectores densos; recupera los top-k vecinos para RAG. | Indice en memoria de embeddings | [faiss.ai](https://faiss.ai/) · [GitHub](https://github.com/facebookresearch/faiss) | 04 |
| Pinecone | Base de datos vectorial administrada (servicio en la nube). | Indice serverless de embeddings | [Docs](https://docs.pinecone.io/) | 03 (opcional) |
| Chroma | Base de datos vectorial open source, facil de usar localmente. | Coleccion con metadata | [Docs](https://docs.trychroma.com/) | 03, 04 |
| Weaviate | Base de datos vectorial open source con busqueda hibrida. | Busqueda semantica + filtros | [Docs](https://docs.weaviate.io/weaviate) | 03 (opcional) |
| Haystack | Framework (deepset) de pipelines para RAG y busqueda empresarial. | Pipeline retriever + generador | [Docs](https://docs.haystack.deepset.ai/docs/intro) | 02 (opcional) |
| Elasticsearch | Motor de busqueda y analitica con soporte de busqueda vectorial e hibrida. | Retriever textual/vectorial | [Docs](https://www.elastic.co/docs) | 04 (opcional) |

## Prompting avanzado

| Termino (ES / EN) | Definicion | Ejemplo | Link oficial | Cursos |
|---|---|---|---|---|
| Ingenieria de prompts / Prompt engineering | Disenar y refinar prompts para obtener salidas utiles y fiables del modelo. | Dar rol, contexto, formato y ejemplos | [IBM](https://www.ibm.com/think/topics/prompt-engineering) · [Claude](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview) · [OpenAI](https://developers.openai.com/api/docs/guides/prompt-engineering) | 01, 06 |
| Prompting con pocos ejemplos / Few-shot prompting | Incluir unos pocos ejemplos en el prompt para que el modelo infiera el patron (in-context learning). | `Translate to French: 'Hello' -> 'Bonjour'; 'Goodbye' -> __` | [IBM](https://www.ibm.com/think/topics/few-shot-prompting) · [GPT-3 (arXiv 2005.14165)](https://arxiv.org/abs/2005.14165) | 01 |
| Prompting sin ejemplos / Zero-shot (direct) prompting | Pedir la tarea directamente, sin ejemplos. | `Classify this tweet as positive, neutral or negative: {tweet}` | [IBM](https://www.ibm.com/think/topics/zero-shot-prompting) | 01 |
| Cadena de pensamiento / Chain-of-thought | Ver tabla de conceptos centrales. | "Let's think step by step" | [arXiv 2201.11903](https://arxiv.org/abs/2201.11903) | 01, 06, 07 |
| Encadenamiento de prompts / Prompt chaining | Dividir una tarea en pasos, donde la salida de un prompt alimenta al siguiente. | Extraer palabras clave -> resumir con ellas | [IBM](https://www.ibm.com/think/topics/prompt-chaining) | 01, 06 |
| Restricciones en el prompt / Prompt constraints | Reglas explicitas en el prompt (fuente permitida, formato, "no inventes") para reducir alucinaciones. | "Si no esta en el contexto, responde 'no se'" | [IBM: prompt engineering techniques](https://www.ibm.com/think/topics/prompt-engineering-techniques) | 01, 02 |

## Arquitecturas

### Pipeline RAG

```
Consulta del usuario
        |
        v
+-------------------+      +------------------------+
| 1. RETRIEVAL      | ---> | Base de datos vectorial|
|  (recuperacion)   | <--- | (top-k fragmentos)     |
+-------------------+      +------------------------+
        |  fragmentos relevantes
        v
+-------------------+
| 2. AUGMENTATION   |  prompt = instrucciones + contexto + pregunta
|  (aumentacion)    |
+-------------------+
        |
        v
+-------------------+
| 3. GENERATION     |  el LLM responde apoyado en el contexto
|  (generacion)     |
+-------------------+
        |
        v
   Respuesta fundamentada
```

### Sistema multiagente

```
                 +----------------------+
   Objetivo ---> |    ORQUESTADOR       |  LangGraph: flujos con ciclos
                 | (LangGraph/AutoGen)  |  AutoGen/AG2: conversaciones
                 +----------+-----------+
          +-----------------+-----------------+
          v                 v                 v
   +-------------+   +-------------+   +-------------+
   | Investigador|   |  Redactor   |   |   Critico   |
   +------+------+   +------+------+   +------+------+
          |                 |                 |
          +--------+--------+--------+--------+
                   v                          ^ (feedback, ciclo)
        +------------------------+            |
        | Herramientas: busqueda |------------+
        | web, ejecucion de      |
        | codigo, APIs           |
        +------------------------+
```

## Sitios de referencia y su estado

Sitios habituales de cada herramienta, verificados el 05/12/2026 (todos responden 200).
Las tablas de arriba usan la URL canonica actual de la documentacion; aca figura tambien la URL de portada.

| Herramienta | Sitio | Estado / equivalente actual |
|---|---|---|
| RAG Paper | https://arxiv.org/abs/2005.11401 | Vigente (paper original, Lewis et al. 2020) |
| Hugging Face | https://huggingface.co/ | Vigente; docs en https://huggingface.co/docs |
| LangChain | https://python.langchain.com/ | Redirige a https://docs.langchain.com/oss/python/langchain/overview (docs unificadas desde v1) |
| AutoGen | https://microsoft.github.io/autogen/ | Carga, pero el proyecto esta archivado; ver "Estado actual de proyectos" (sucesor: Microsoft Agent Framework; continuacion comunitaria: AG2) |
| CrewAI | https://www.crewai.com/ | Sitio comercial; docs en https://docs.crewai.com/ |
| BeeAI | https://github.com/i-am-bee/beeai-framework/tree/main | Vigente (repo oficial) |
| LlamaIndex | https://www.llamaindex.ai/ | Sitio comercial; docs en https://developers.llamaindex.ai/python/framework/ |
| LangGraph | https://www.langchain.com/langgraph | Pagina de producto; docs en https://docs.langchain.com/oss/python/langgraph/overview |
| FAISS | https://faiss.ai/ | Vigente (sitio oficial de Meta) |
| Pinecone | https://www.pinecone.io/ | Sitio comercial; docs en https://docs.pinecone.io/ |
| Haystack | https://haystack.deepset.ai/ | Vigente (sitio oficial de deepset) |

Referencias adicionales:

| Referencia | Link | Nota |
|---|---|---|
| RAG Paper | https://arxiv.org/abs/2005.11401 | Paper original |
| Chain-of-thought | https://arxiv.org/abs/2201.11903 | Paper original (Wei et al. 2022) |
| LangGraph | https://www.langchain.com/langgraph | Pagina de producto |
| CrewAI | https://docs.crewai.com/ | Docs oficiales |
| Prompt engineering | https://www.promptingguide.ai/ | Guia de DAIR.AI: comunitaria, no de un proveedor; para fuente oficial usar https://www.ibm.com/think/topics/prompt-engineering |

## Estado actual de proyectos (verificado 05/12/2026)

- **OpenAI o1**: el modelo se llama "o1" (no "GPT-o1"); es una serie de modelos de razonamiento (lanzamiento 09/2024). La propia pagina oficial indica que "o1 is deprecated in the API", asi que conviene no tomarlo como modelo de referencia actual. Fuentes: [openai.com/o1](https://openai.com/o1/) · [Learning to reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) · [guia de razonamiento](https://developers.openai.com/api/docs/guides/reasoning).
- **AutoGen vs AG2**: Microsoft AutoGen figura como "archived and no longer maintained" (repo archivado el 20/11/2026); su sucesor oficial es Microsoft Agent Framework ([overview](https://learn.microsoft.com/en-us/agent-framework/overview/), [migracion desde AutoGen](https://learn.microsoft.com/en-us/agent-framework/migration-guide/from-autogen/)). AG2 (antes AutoGen) es la continuacion comunitaria y activa ([repo](https://github.com/ag2ai/ag2), [ag2.ai](https://www.ag2.ai/)); es la que usa el curso 08.
- **BeeAI Framework**: origen en IBM (org `i-am-bee`); la documentacion oficial dice que esta alojado por la Linux Foundation bajo gobernanza abierta. Sitio: [framework.beeai.dev](https://framework.beeai.dev/introduction/welcome).
- **LangGraph**: la URL vieja `langchain-ai.github.io/langgraph/` redirige ("Documentation has moved") a `docs.langchain.com`; usar la URL nueva.
- **LlamaIndex**: `docs.llamaindex.ai` redirige (301) a `developers.llamaindex.ai/python/framework/`.
- **CrewAI**: `docs.crewai.com` redirige a una URL versionada; el enlace base sigue valido.
- **Stable Diffusion en Hugging Face**: `stabilityai/stable-diffusion-2-1` devuelve 401 (acceso restringido), por eso se enlaza SDXL base 1.0 como ejemplo de Stable Diffusion.

## Equivalencias de terminos (ES / EN)

Al leer material traducido automaticamente aparecen versiones literales que confunden. Los terminos correctos:

| Termino en ingles | Se dice en espanol |
|---|---|
| Hugging Face | Hugging Face (nombre propio, no se traduce) |
| Prompt engineering | Ingenieria de prompts |
| Retrieval-Augmented Generation | Generacion aumentada por recuperacion |
| Few-shot prompting | Prompting con pocos ejemplos |
| Zero-shot (direct) prompting | Prompting directo, sin ejemplos |
| Prompt constraints | Restricciones en el prompt |
| Prompt chaining | Encadenamiento de prompts |
| Chain | Cadena |
| Short-term memory | Memoria de corto plazo |
| Long-term memory | Memoria de largo plazo |
| Streaming | Transmision en flujo (se usa `streaming`) |
| Sandbox | Entorno aislado (se usa `sandbox`) |
| Tool | Herramienta |
| RAG pipeline | Pipeline (flujo) de RAG |

Notas de contenido: el modelo de OpenAI se llama "o1" (no "GPT-o1", ver estado arriba); "AutoGen" hay que distinguirlo entre Microsoft AutoGen (archivado) y AG2.

## Referencias

Fuentes oficiales elegidas para cada tema (paper de RAG, chain-of-thought, docs de LangGraph y CrewAI, prompt engineering):

- RAG: [arXiv 2005.11401](https://arxiv.org/abs/2005.11401) (200)
- Chain-of-thought: [arXiv 2201.11903](https://arxiv.org/abs/2201.11903) en lugar de la "guia" (200)
- LangGraph: [docs.langchain.com/oss/python/langgraph/overview](https://docs.langchain.com/oss/python/langgraph/overview) (200)
- CrewAI: [docs.crewai.com](https://docs.crewai.com/) (200)
- Prompt engineering: elegida la guia de IBM [ibm.com/think/topics/prompt-engineering](https://www.ibm.com/think/topics/prompt-engineering) (200); complementarias [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview) y [OpenAI](https://developers.openai.com/api/docs/guides/prompt-engineering).
- Otros papers: [ReAct 2210.03629](https://arxiv.org/abs/2210.03629), [GPT-3 few-shot 2005.14165](https://arxiv.org/abs/2005.14165), [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314).

Pendiente: la columna "Cursos" es una estimacion a partir de las herramientas del README; ajustarla al cursar cada curso (sin verificar contra los temarios detallados de los cursos 01-05).
