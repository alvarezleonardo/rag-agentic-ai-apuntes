"""11 - Sistema de preguntas y respuestas (RAG minimo) con historial de conversacion.

Docs oficiales:
- Retrieval y RAG: https://docs.langchain.com/oss/python/langchain/retrieval
- Tutorial de busqueda semantica: https://docs.langchain.com/oss/python/langchain/knowledge-base
- Document: https://reference.langchain.com/python/langchain-core/documents/base/Document
- RecursiveCharacterTextSplitter: https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter
- InMemoryVectorStore: https://reference.langchain.com/python/langchain-core/vectorstores/in_memory/InMemoryVectorStore
- DeterministicFakeEmbedding: https://reference.langchain.com/python/langchain-core/embeddings/fake/DeterministicFakeEmbedding
- OllamaEmbeddings: https://docs.langchain.com/oss/python/integrations/text_embedding/ollama
- Mensajes: https://docs.langchain.com/oss/python/langchain/messages
- Memoria de corto plazo (agentes, checkpointer): https://docs.langchain.com/oss/python/langchain/short-term-memory
- RAG (paper original, Lewis et al. 2020): https://arxiv.org/abs/2005.11401

Cuatro partes:
  A) Documentos en el archivo, partidos en fragmentos (chunks) con un text splitter.
  B) Embeddings + InMemoryVectorStore; similarity_search con puntajes.
  C) Cadena retriever | format_docs | prompt | llm | parser que responde citando fuentes.
  D) Conversacion de 2 turnos: el historial (lista de mensajes) viaja en cada llamada.

Variables de entorno:
  MODEL        igual que en modelo.py ("fake" = sin red ni claves).
  EMBEDDINGS   modelo de embeddings de Ollama (default "nomic-embed-text"; hay que
               hacer `ollama pull nomic-embed-text`). Solo se usa si MODEL != fake.

OJO: con MODEL=fake los embeddings son DeterministicFakeEmbedding: vectores derivados
de un hash del texto, SIN significado semantico. La busqueda "funciona" mecanicamente
pero los resultados no son relevantes y las respuestas estan guionadas.
"""
import os

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from modelo import obtener_modelo

ES_FAKE = os.getenv("MODEL", "ollama:llama3.2") == "fake"

# --- A) Documentos y text splitter ---------------------------------------------------
print("=== A) Documentos -> fragmentos (chunks) ===")
DOCUMENTOS = [
    Document(
        page_content=(
            "LangChain es un framework open source para construir aplicaciones con modelos de "
            "lenguaje. Existe para Python y para JavaScript. Ofrece una interfaz comun para "
            "chat models, plantillas de prompts, tools, retrievers y vector stores, de modo "
            "que se puede cambiar de proveedor sin reescribir la aplicacion."
        ),
        metadata={"source": "langchain.txt"},
    ),
    Document(
        page_content=(
            "Un embedding es un vector de numeros que representa el significado de un texto. "
            "Textos con significado parecido quedan cerca en el espacio vectorial, y esa "
            "cercania se mide con la similitud coseno. Los embeddings permiten la busqueda "
            "semantica: encontrar textos por significado y no por palabras exactas."
        ),
        metadata={"source": "embeddings.txt"},
    ),
    Document(
        page_content=(
            "Una vector store guarda los embeddings de los fragmentos junto con su texto y sus "
            "metadatos. Dada una pregunta, calcula su embedding y devuelve los k fragmentos mas "
            "cercanos. InMemoryVectorStore vive en memoria y sirve para pruebas; en produccion "
            "se usa una base vectorial como Chroma, FAISS o pgvector."
        ),
        metadata={"source": "vector_store.txt"},
    ),
    Document(
        page_content=(
            "RAG (retrieval-augmented generation) responde en dos fases. Primero se indexa: se "
            "cargan los documentos, se parten en fragmentos, se calculan sus embeddings y se "
            "guardan. Despues, en cada pregunta, se recuperan los fragmentos relevantes y se "
            "los pone en el prompt para que el modelo responda apoyado en ellos."
        ),
        metadata={"source": "rag.txt"},
    ),
]

splitter = RecursiveCharacterTextSplitter(chunk_size=220, chunk_overlap=40)
fragmentos = splitter.split_documents(DOCUMENTOS)
print(f"{len(DOCUMENTOS)} documentos -> {len(fragmentos)} fragmentos (chunk_size=220, overlap=40)")
for f in fragmentos[:3]:
    print(f"  [{f.metadata['source']}] ({len(f.page_content)} car.) {f.page_content[:70]}...")

# --- B) Embeddings + vector store ----------------------------------------------------
print("\n=== B) Embeddings + InMemoryVectorStore ===")
if ES_FAKE:
    embeddings = DeterministicFakeEmbedding(size=64)
    print("AVISO: MODEL=fake -> embeddings falsos (hash del texto). Los resultados de la busqueda")
    print("NO son semanticamente relevantes; solo muestran la mecanica.")
else:
    from langchain_ollama import OllamaEmbeddings

    embeddings = OllamaEmbeddings(model=os.getenv("EMBEDDINGS", "nomic-embed-text"))

# Con 'from_documents' se calculan los embeddings de todos los fragmentos y se guardan.
tienda = InMemoryVectorStore.from_documents(fragmentos, embeddings)

PREGUNTA = "Que es un embedding?"
print(f"\nsimilarity_search_with_score({PREGUNTA!r}, k=3)  (puntaje = similitud coseno, mayor = mas cerca)")
for doc, puntaje in tienda.similarity_search_with_score(PREGUNTA, k=3):
    print(f"  {puntaje:+.3f} [{doc.metadata['source']}] {doc.page_content[:60]}...")

# --- C) Cadena de RAG con fuentes ----------------------------------------------------
print("\n=== C) retriever | format_docs | prompt | llm | parser ===")
retriever = tienda.as_retriever(search_kwargs={"k": 3})  # un retriever es un Runnable


def format_docs(docs):
    """Une los fragmentos recuperados, marcando la fuente de cada uno."""
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs)


prompt_rag = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Responde SOLO con el contexto. Cita la fuente entre corchetes, por ejemplo [rag.txt]. "
            "Si el contexto no alcanza, di que no lo sabes.\n\nContexto:\n{contexto}",
        ),
        MessagesPlaceholder("historial"),  # vacio en la parte C
        ("human", "{pregunta}"),
    ]
)

llm = obtener_modelo(
    respuestas_fake=[
        # parte C y turno 1 de D (misma pregunta), y luego el turno 2 de D
        "Un embedding es un vector de numeros que representa el significado de un texto [embeddings.txt].",
        "Un embedding es un vector de numeros que representa el significado de un texto [embeddings.txt].",
        "En RAG sirve para buscar los fragmentos relevantes por significado y pasarselos al modelo [rag.txt].",
    ]
)

cadena = (
    {
        "contexto": (lambda d: d["pregunta"]) | retriever | format_docs,
        "pregunta": lambda d: d["pregunta"],
        "historial": lambda d: d.get("historial", []),
    }
    | prompt_rag
    | llm
    | StrOutputParser()
)
print("Pregunta :", PREGUNTA)
print("Respuesta:", cadena.invoke({"pregunta": PREGUNTA}))

# --- D) Conversacion: el historial viaja en cada llamada ----------------------------------
print("\n=== D) Conversacion de 2 turnos con historial ===")
# El modelo no recuerda nada entre llamadas: el historial es una lista de mensajes que
# nosotros guardamos y reenviamos. En agentes de LangChain v1 esto lo hace un
# checkpointer + thread_id (ver notas.md), aca se muestra la mecanica a mano.
historial = []
for turno in ["Que es un embedding?", "Y para que sirve en RAG?"]:
    respuesta = cadena.invoke({"pregunta": turno, "historial": historial})
    print(f"Usuario  : {turno}")
    print(f"Asistente: {respuesta}")
    historial += [HumanMessage(turno), AIMessage(respuesta)]
    print(f"  (historial: {len(historial)} mensajes)")

print("\nLimite del ejemplo: el retriever busca solo con la ultima pregunta. 'Y para que sirve en RAG?'")
print("depende del turno anterior; una app real reescribe la pregunta usando el historial")
print("(question condensing) o pide una aclaracion antes de buscar.")
