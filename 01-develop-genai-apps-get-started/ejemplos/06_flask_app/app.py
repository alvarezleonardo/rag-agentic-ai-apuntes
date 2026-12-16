"""06 - App Flask minima con un endpoint POST /generar que devuelve JSON.

Docs oficiales:
- Flask quickstart: https://flask.palletsprojects.com/en/stable/quickstart/
- JSON en Flask: https://flask.palletsprojects.com/en/stable/api/#flask.Flask.json
- Testing: https://flask.palletsprojects.com/en/stable/testing/
- LCEL: https://docs.langchain.com/oss/python/langchain/models

Ejecutar (desde la raiz del repo):
    MODEL=fake .venv/bin/python 01-develop-genai-apps-get-started/ejemplos/06_flask_app/app.py
    curl -X POST localhost:5000/generar -H 'Content-Type: application/json' \
         -d '{"tema": "embeddings"}'
"""
import sys
from pathlib import Path

# Permite importar modelo.py, que vive en la carpeta superior
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, jsonify, render_template, request
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from modelo import obtener_modelo

app = Flask(__name__)

# La cadena se arma una sola vez al iniciar la app
llm = obtener_modelo(respuestas_fake=["Los embeddings son vectores que representan significado."])
cadena = (
    ChatPromptTemplate.from_template("Explica en dos frases, en espanol: {tema}")
    | llm
    | StrOutputParser()
)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/generar")
def generar():
    datos = request.get_json(silent=True) or {}
    tema = (datos.get("tema") or "").strip()
    if not tema:
        return jsonify({"error": "Falta el campo 'tema'"}), 400
    try:
        respuesta = cadena.invoke({"tema": tema})
    except Exception as exc:  # error del proveedor / modelo no disponible
        return jsonify({"error": str(exc)}), 502
    return jsonify({"tema": tema, "respuesta": respuesta})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
