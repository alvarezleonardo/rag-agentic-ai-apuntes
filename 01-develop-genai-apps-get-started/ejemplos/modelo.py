"""Helper para obtener un chat model segun variables de entorno.

Doc oficial:
- init_chat_model: https://docs.langchain.com/oss/python/langchain/models
- Modelos fake: https://reference.langchain.com/python/langchain-core/language_models/fake_chat_models
- Ollama: https://docs.langchain.com/oss/python/integrations/chat/ollama

Variables (se leen de .env en la raiz del repo, ver .env.example):
    MODEL        "proveedor:modelo". Default "ollama:llama3.2".
                 Ejemplos: "openai:gpt-4o-mini", "ibm:ibm/granite-3-8b-instruct"
                 (ibm requiere instalar langchain-ibm), o "fake" (sin red ni claves).
    TEMPERATURE  Opcional, default 0.
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

# .env vive en la raiz del repo (tres niveles arriba de este archivo)
load_dotenv(Path(__file__).resolve().parents[2] / ".env")


class ModeloFalso(FakeMessagesListChatModel):
    """Fake model que recorre una lista de mensajes en ciclo.

    FakeMessagesListChatModel no implementa bind_tools, que create_agent
    necesita; lo sobreescribimos para devolver el mismo modelo.
    """

    def bind_tools(self, tools, **kwargs):  # noqa: D401
        return self


def obtener_modelo(respuestas_fake=None):
    """Devuelve un chat model.

    respuestas_fake: lista de str o AIMessage que el modelo falso devolvera
    en orden (solo se usa si MODEL=fake). Permite que cada ejemplo muestre
    una salida coherente sin llamar a ningun LLM real.
    """
    nombre = os.getenv("MODEL", "ollama:llama3.2")
    if nombre == "fake":
        respuestas = respuestas_fake or ["Respuesta simulada (MODEL=fake)."]
        mensajes = [r if isinstance(r, AIMessage) else AIMessage(content=r) for r in respuestas]
        return ModeloFalso(responses=mensajes)
    return init_chat_model(nombre, temperature=float(os.getenv("TEMPERATURE", "0")))
