#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import requests
import pandas as pd
import chromadb
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE
from chromadb.utils import embedding_functions

# Désactive la télémétrie Chroma
os.environ["CHROMA_ENABLE_TELEMETRY"] = "false"

# ——————— Configuration générale ———————
CSV_ALLERGENS = "Allergens_Mapping.csv"
CSV_DISHES    = "Dishes_Allergens.csv"
CSV_MENU      = "Menu_Vapiano_Cat_gories.csv"

DB_DIR = "./chroma_db"

INGEST_EMB_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
RETRIEVAL_EMB_MODEL = "mxbai-embed-large"
LLM_MODEL           = "mistral"

COLL_ALL  = "allergens_mapping"
COLL_DISH = "dishes_allergens"
COLL_MENU = "menu_vapiano"


def ingest():
    print("📥 Lecture des CSV…")
    df_all = pd.read_csv(CSV_ALLERGENS)
    df_d   = pd.read_csv(CSV_DISHES)
    df_m   = pd.read_csv(CSV_MENU)

    print("⚙️  Connexion à ChromaDB…")
    client = chromadb.PersistentClient(
        path=DB_DIR,
        settings=Settings(),
        tenant=DEFAULT_TENANT,
        database=DEFAULT_DATABASE,
    )

    print("🔧 Initialisation de l'embedding local…")
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=INGEST_EMB_MODEL
    )

    print("📂 Création des collections…")
    col_allergens = client.get_or_create_collection(name=COLL_ALL,  embedding_function=emb_fn)
    col_dishes    = client.get_or_create_collection(name=COLL_DISH, embedding_function=emb_fn)
    col_menu      = client.get_or_create_collection(name=COLL_MENU, embedding_function=emb_fn)

    print("🚀 Ingestion des données…")
    # Allergènes
    col_allergens.add(
        ids       = df_all["Code"].astype(str).tolist(),
        documents = df_all["Allergène"].tolist(),
        metadatas = df_all.to_dict(orient="records")
    )

    # Plats + codes allergènes
    docs_d = df_d.apply(lambda r: f"Plat: {r['Dish']} | Allergènes codes: {r['Allergens']}", axis=1).tolist()
    ids_d  = [f"dish_{i}" for i in df_d.index]
    col_dishes.add(ids=ids_d, documents=docs_d, metadatas=df_d.to_dict(orient="records"))

    # Menu complet
    docs_m = df_m.apply(lambda r: f"Plat: {r['Plat']} | Catégorie: {r['Catégorie']} | Ingrédients: {r['Ingrédients']}", axis=1).tolist()
    col_menu.add(
        ids       = df_m["Plat"].tolist(),
        documents = docs_m,
        metadatas = df_m[["Plat","Prix (€)","Catégorie"]].to_dict(orient="records")
    )

    print("✅ Ingestion terminée, vos données sont persistées dans", DB_DIR)


def rag():
    print("⚙️  Connexion à ChromaDB…")
    client = chromadb.PersistentClient(
        path=DB_DIR,
        settings=Settings(),
        tenant=DEFAULT_TENANT,
        database=DEFAULT_DATABASE,
    )

    print("🔗 Initialisation de l'embedding Ollama…")
    ollama_ef = embedding_functions.OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name=RETRIEVAL_EMB_MODEL
    )

    print(f"📂 Chargement de la collection `{COLL_MENU}`…")
    collection = client.get_collection(name=COLL_MENU, embedding_function=ollama_ef)

    prompt_template = """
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

    print("💬 Mode RAG — tapez 'exit' pour quitter.")
    while True:
        question = input("Vous: ")
        if question.lower() in ("exit", "quit"):
            break

        results = collection.query(query_texts=[question], n_results=5)
        context = "\n".join(results["documents"][0])
        prompt  = prompt_template.format(context=context, question=question)

        resp = requests.post("http://localhost:11434/api/chat", json={
            "model": LLM_MODEL,
            "messages": [{"role":"user","content":prompt}],
            "stream": False
        })
        if resp.status_code == 200:
            print("Assistant:", resp.json()["message"]["content"])
        else:
            print("Erreur LLM :", resp.text)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("ingest", "rag"):
        print(f"Usage: python {os.path.basename(__file__)} [ingest|rag]")
        sys.exit(1)

    if sys.argv[1] == "ingest":
        ingest()
    else:
        rag()
