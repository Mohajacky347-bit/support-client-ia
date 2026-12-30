"""
API FastAPI — MadaNet Support Client
Expose les fonctions du pipeline IA (classer, repondre, tickets) sous forme REST.
"""
import os
import sys
import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# --- Chemins robustes ---
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# --- Imports du pipeline IA ---
from classifieur import classer          # Membre 1
from assistant import repondre           # Membre 2

DB_PATH = Path(os.environ.get("DB_PATH", str(BASE_DIR / "support.db")))

app = FastAPI(
    title="MadaNet Support API",
    description="API de l'assistant IA de support client MadaNet (Projet 3, M1 Info).",
    version="1.0.0",
)


class ChatIn(BaseModel):
    texte: str


class StatutIn(BaseModel):
    statut: str


@app.get("/health", tags=["Santé"])
def health():
    return {"status": "ok", "service": "madanet-support"}


@app.post("/classify", tags=["Classification"])
def classify(payload: ChatIn):
    """Classe une demande client."""
    texte = payload.texte.strip()
    if not texte:
        raise HTTPException(status_code=400, detail="Texte vide")
    categorie, score = classer(texte)
    return {"categorie": categorie, "score": round(float(score), 4)}


@app.post("/chat", tags=["Chat"])
def chat(payload: ChatIn):
    """Pipeline complet : classification + réponse ou ticket."""
    texte = payload.texte.strip()
    if not texte:
        raise HTTPException(status_code=400, detail="Texte vide")

    categorie, score_cls = classer(texte)
    resultat = repondre(texte, categorie=categorie)

    return {
        "categorie": categorie,
        "score_classification": round(float(score_cls), 4),
        "score_recherche": round(float(resultat.get("score", 0.0)), 4),
        "reponse": resultat.get("reponse"),
        "ticket": resultat.get("ticket"),
        "route": "escaladee" if resultat.get("ticket") else "resolue",
    }


def _lire_tickets() -> pd.DataFrame:
    """Lecture défensive des tickets (essaie tickets.py, puis SQLite direct)."""
    try:
        import tickets as tk
        for fn_name in ("lister_tickets", "lister", "get_all", "get_tickets", "all_tickets"):
            fn = getattr(tk, fn_name, None)
            if callable(fn):
                res = fn()
                if isinstance(res, pd.DataFrame):
                    return res
                if isinstance(res, list):
                    return pd.DataFrame(res)
    except Exception:
        pass

    if DB_PATH.exists():
        try:
            conn = sqlite3.connect(str(DB_PATH))
            df = pd.read_sql_query("SELECT * FROM tickets ORDER BY id DESC", conn)
            conn.close()
            return df
        except Exception:
            pass
    return pd.DataFrame()


@app.get("/tickets", tags=["Tickets"])
def list_tickets():
    df = _lire_tickets()
    return df.fillna("").to_dict(orient="records") if not df.empty else []


@app.post("/tickets/{ticket_id}/statut", tags=["Tickets"])
def update_ticket_status(ticket_id: int, payload: StatutIn):
    if payload.statut not in ("nouveau", "en_cours", "resolu"):
        raise HTTPException(status_code=400, detail="Statut invalide")

    # Essaie tickets.py
    try:
        import tickets as tk
        for fn_name in ("mettre_a_jour", "mettre_a_jour_ticket", "update_statut", "set_statut"):
            fn = getattr(tk, fn_name, None)
            if callable(fn):
                try:
                    fn(ticket_id, payload.statut)
                    return {"status": "ok", "ticket_id": ticket_id, "nouveau_statut": payload.statut}
                except TypeError:
                    fn(ticket_id, statut=payload.statut)
                    return {"status": "ok", "ticket_id": ticket_id, "nouveau_statut": payload.statut}
    except Exception:
        pass

    # Fallback SQLite
    if DB_PATH.exists():
        conn = sqlite3.connect(str(DB_PATH))
        try:
            cur = conn.execute("UPDATE tickets SET statut = ? WHERE id = ?", (payload.statut, ticket_id))
            conn.commit()
            if cur.rowcount == 0:
                raise HTTPException(status_code=404, detail="Ticket introuvable")
            return {"status": "ok", "ticket_id": ticket_id, "nouveau_statut": payload.statut}
        finally:
            conn.close()
    raise HTTPException(status_code=500, detail="Base tickets indisponible")
