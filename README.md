# IBM RAG and Agentic AI — apuntes y ejemplos

Apuntes personales, ejemplos de codigo y practicas propias mientras curso el certificado profesional de Coursera
[IBM RAG and Agentic AI](https://www.coursera.org/professional-certificates/ibm-rag-and-agentic-ai)
(10 cursos, nivel avanzado). El repo sirve como material de estudio en espanol sobre LLMs, prompt engineering,
LangChain, RAG y agentes, con codigo ejecutable.

> **Aviso.** Son apuntes personales, sin afiliacion con IBM ni con Coursera. El repo no incluye evaluaciones ni material
> original del curso (notebooks, lecturas, videos); todo el texto y el codigo son de redaccion propia, y los datos
> tecnicos se contrastan con documentacion oficial y papers.

Criterio de los apuntes: todo lo que se amplia o corrige por fuera de lo basico se verifica
contra fuentes oficiales (docs del proyecto o del proveedor, papers originales) y se cita la URL.
Lo que no se pudo verificar queda marcado "(sin verificar)".

## Estructura

```
.
├── README.md              este archivo: que es el repo, como correrlo y avance
├── glosario.md            terminos, herramientas y arquitecturas con links oficiales
├── requirements.txt       dependencias Python (versiones fijadas)
├── .env.example           configuracion del modelo (copiar a .env)
└── NN-<curso>/
    ├── notas.md           apuntes por modulo y leccion, con autoevaluaciones
    ├── ejemplos/          codigo propio ejecutable (README con el indice)
    └── labs/              practicas propias en notebooks
```

## Puesta en marcha

Requiere Python 3.13 y [uv](https://docs.astral.sh/uv/).

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m spacy download es_core_news_sm   # solo para el ejemplo 09 del curso 01
cp .env.example .env                                  # elegir MODEL
```

`MODEL` usa el formato `proveedor:modelo`. Con `MODEL=fake` todos los ejemplos corren sin red ni
API keys (respuestas simuladas). Para un LLM real y gratuito, instalar
[Ollama](https://docs.ollama.com) y `ollama pull llama3.2`.

```bash
MODEL=fake .venv/bin/python 01-develop-genai-apps-get-started/ejemplos/03_lcel_chain.py
```

## Material transversal

- [glosario.md](glosario.md): conceptos (LLM, RAG, agentes, vector DB, fine-tuning), frameworks
  (LangChain, LangGraph, LlamaIndex, CrewAI, AG2, BeeAI) y estado actual de cada proyecto.

## Avance

| # | Curso | Hs | Herramientas | Estado |
|---|---|---|---|---|
| 01 | [Develop Generative AI Applications: Get Started](01-develop-genai-apps-get-started/notas.md) | 10 | LangChain, Flask, Gradio | En curso (M2) |
| 02 | [Build RAG Applications: Get Started](02-build-rag-apps-get-started/) | 7 | LangChain, LlamaIndex, Gradio | Pendiente |
| 03 | [Vector Databases for RAG: An Introduction](03-vector-databases-for-rag/) | 9 | ChromaDB | Pendiente |
| 04 | [Advanced RAG with Vector Databases and Retrievers](04-advanced-rag-vector-dbs-retrievers/) | 8 | FAISS, ChromaDB, LlamaIndex, LangChain, Gradio | Pendiente |
| 05 | [Build Multimodal Generative AI Applications](05-multimodal-genai-apps/) | 9 | watsonx.ai, Hugging Face, Flask, Gradio | Pendiente |
| 06 | [Fundamentals of Building AI Agents](06-fundamentals-building-ai-agents/) | 11 | LangChain, LCEL, tool calling | Pendiente |
| 07 | [Agentic AI with LangChain and LangGraph](07-agentic-ai-langchain-langgraph/) | 11 | LangGraph, Pydantic | Pendiente |
| 08 | [Agentic AI with LangGraph, CrewAI, AutoGen and BeeAI](08-agentic-ai-langgraph-crewai-autogen-beeai/) | 14 | LangGraph, CrewAI, AG2, BeeAI | Pendiente |
| 09 | [Build AI Agents using MCP](09-ai-agents-mcp/) | 10 | MCP, FastMCP | Pendiente |
| 10 | [RAG and Agentic AI Capstone Project](10-capstone-rag-agentic/) | 14 | LangChain, LangGraph, Gradio, MCP | Pendiente |

## Curso 01 en detalle

- [Apuntes](01-develop-genai-apps-get-started/notas.md): vision general, L1 IA generativa, L1b foundation models y
  tuning vs contexto, L1c NLP, panorama de herramientas, L2 aprendizaje en contexto, L3 intro a LangChain, L4 prompting
  avanzado (CoT, self-consistency), L5 LCEL, lab de practica del M1, recetas de prompting, recapitulacion de LangChain con casos de uso reales y conceptos basicos
  (modelos, mensajes, selectores de ejemplos y output parsers), cadenas, memoria y agentes del M2, y el lab integrador del M2 (documentos, busqueda, temperatura, memoria resumida y ReAct textual).
- [Labs](01-develop-genai-apps-get-started/labs/m1-prompt-templates/README.md): notebook propio de practica del M1
  (`MODEL=fake` corre sin red).
- [Ejemplos](01-develop-genai-apps-get-started/ejemplos/README.md): 20 ejemplos (prompt templates,
  few-shot, LCEL, JSON, agente con tools, Flask, clasificacion, tuning vs contexto, NLP clasico vs LLM, componentes de un prompt, Q&A con RAG minimo, CoT y self-consistency, LCEL y LangGraph, aplicaciones de LangChain, resumen map-reduce, mensajes, selectores de ejemplos y parsers, cadenas con salidas intermedias, memoria y agente de datos seguro, una mini app completa de atencion al cliente que integra plantillas, ramas en paralelo, salida estructurada con reintento, memoria por conversacion, una tool acotada y streaming, documentos y busqueda de punta a punta (loaders, splitters, embeddings, vector store, MMR, padre-hijo, RAG en LCEL), y temperatura simulada, memoria resumida y un agente ReAct textual a mano).

| Modulo | Lab | Estado |
|---|---|---|
| M1 Foundations of GenAI and Prompt Engineering | Master Prompt Engineering and LangChain PromptTemplates | Completo (apuntes y lab de practica) |
| M2 Introduction to LangChain in GenAI Applications | Build Smarter AI Apps: Empower LLMs with LangChain | En curso (apuntes y ejemplos del lab; sin notebook propio) |
| M3 Build a GenAI Application with LangChain | Choosing the Right Model for Your Application | Pendiente |

## Detalle de modulos y labs (cursos 06 a 10)

### 06 — Fundamentals of Building AI Agents
- M1 Tool calling y chaining — Lab: AI Math Assistant con tool calling.
- M2 LCEL y tool calling manual — Labs: Data Analysis con LCEL; LLM Agents con tools; Tool Calling Agent.
- M3 Agentes built-in (DataFrame, SQL) — Labs: Data Visualization Agent; Natural Language SQL Agent.

### 07 — Agentic AI with LangChain and LangGraph
- M1 Intro a LangGraph (nodos, edges, estado) — Lab: LangGraph 101.
- M2 Agentes que se auto-mejoran — Labs: Reflection; Reflexion; ReAct.
- M3 Multi-agente y Agentic RAG — Lab: DocChat (multi-agent RAG).

### 08 — Agentic AI with LangGraph, CrewAI, AutoGen and BeeAI
- M1 Patrones de diseno (secuencial, routing, paralelo, orchestrator, evaluator-optimizer) — 2 labs.
- M2 CrewAI — Labs: CrewAI 101; Meal & Grocery Planner; Tools en agentes vs tareas; AI Nutrition Coach.
- M3 BeeAI y AG2 (AutoGen) — Labs: BeeAI; AG2 101; chatbot multi-agente de salud.

### 09 — Build AI Agents using MCP
- M1 Intro a MCP — Labs: correr servers existentes; app MCP en Python.
- M2 MCP Server — Labs: Hello World; server mejorado.
- M3 Hosts y clients — Labs: cliente propio; Streamable HTTP, roots y sampling; permisos y elicitation.

### 10 — Capstone
- M1 Datos de restaurantes a JSON estructurado, multimodal, CLI CRUD.
- M2 RAG multimodal: indice vectorial, filtros por metadata, fusion y reranking.
- M3 Sistema multi-agente recomendador + chatbot Gradio.
- M4 Integracion con MCP: server, client y host con GUI.
- M5 Entrega final (capturas de los labs, corregidas por IA).

Los modulos de los cursos 01 a 05 se completan a medida que se cursan.

## Licencia

- **Codigo** (archivos `.py` y `.html`, celdas de codigo de los notebooks y bloques de codigo de los apuntes): [MIT](LICENSE).
- **Apuntes** (texto de los `.md` y de los notebooks): [CC BY 4.0](LICENSE-docs). Se pueden reutilizar y adaptar citando la fuente.
- Las citas textuales y las marcas mencionadas pertenecen a sus respectivos titulares.
