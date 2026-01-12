#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import requests
import gradio as gr
import chromadb
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE
from chromadb.utils import embedding_functions

# —————— Config ——————
DB_DIR               = "./chroma_db"
RETRIEVAL_EMB_MODEL  = "mxbai-embed-large"  # votre modèle Ollama pour embeddings
LLM_MODEL            = "mistral"            # votre modèle Ollama pour le chat
COLL_MENU            = "menu_vapiano"       # nom de la collection que vous avez ingérée

# Désactive la télémétrie Chroma
os.environ["CHROMA_ENABLE_TELEMETRY"] = "false"

# —————— Initialisation (une seule fois) ——————
# 1) Client ChromaDB
client = chromadb.PersistentClient(
    path=DB_DIR,
    settings=Settings(),
    tenant=DEFAULT_TENANT,
    database=DEFAULT_DATABASE,
)

# 2) Fonction d'embedding pour la retrieval (Ollama)
ollama_ef = embedding_functions.OllamaEmbeddingFunction(
    url="http://localhost:11434/api/embeddings",
    model_name=RETRIEVAL_EMB_MODEL
)

# Avant (provoquait le conflit) :
collection = client.get_collection(name=COLL_MENU)
# Après (on n’indique plus d’embedding_function) :
collection = client.get_collection(name=COLL_MENU)
# 4) Template de prompt
PROMPT_TEMPLATE = """
Vous êtes AllerAssistant, un assistant culinaire spécialisé dans les allergènes.
Vous disposez de deux sources :
1. allergenes.json (codes & libellés)
2. plats.json (noms, catégories, ingrédients)

Votre mission :
1. Extraire les ingrédients du ou des plats demandés.
2. Identifier les allergènes en croisant avec allergenes.json.
3. Rédiger une réponse claire, courtoise et pédagogique en français :
   - salutation,
   - liste ingrédients et allergènes par plat,
   - suggestion si nécessaire,
   - formule de politesse.

--- Contexte Récupéré depuis Chroma ---
{context}
--- Fin du Contexte ---

Question : {question}
"""


def respond_to_question(question: str):
    # 1) Retrieval
    results = collection.query(query_texts=[question], n_results=5)
    context = "\n".join(results["documents"][0])

    # 2) Construction du prompt
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    # 3) Appel à Mistral via Ollama
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False
    }
    resp = requests.post("http://localhost:11434/api/chat", json=payload)
    if resp.status_code == 200:
        return resp.json()["message"]["content"]
    else:
        return f"Erreur LLM : {resp.text}"


# —————— Interface Gradio ——————
with gr.Blocks() as demo:
    gr.Markdown("## 🍕 Chatbot Polo – Allergènes & Recettes (Mistral via Ollama)")

    chatbot = gr.Chatbot(label="Conversation", height=400)
    user_input = gr.Textbox(
        placeholder="Posez une question sur les recettes ou les allergènes...",
        label="Votre question"
    )
    send_btn = gr.Button("Envoyer")

    def handle_user_input(user_message, history):
        # Initialise l'historique s'il est vide
        if history is None:
            history = []
        # Génère la réponse
        assistant_reply = respond_to_question(user_message)
        # Met à jour l'historique
        history.append((user_message, assistant_reply))
        return history, ""

    # Liaisons click et submit
    send_btn.click(
        fn=handle_user_input,
        inputs=[user_input, chatbot],
        outputs=[chatbot, user_input]
    )
    user_input.submit(
        fn=handle_user_input,
        inputs=[user_input, chatbot],
        outputs=[chatbot, user_input]
    )

if __name__ == "__main__":
    demo.launch(share=False)
