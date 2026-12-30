import os
import sqlite3
from contextlib import closing
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
DB = os.environ.get("DB_PATH", str(RACINE / "support.db"))
STATUTS = ("nouveau", "en_cours", "resolu")

def _executer(requete, valeurs=()):
    with closing(sqlite3.connect(DB)) as con, con:
        con.row_factory = sqlite3.Row
        con.execute("""CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            texte TEXT NOT NULL,
            categorie TEXT NOT NULL,
            statut TEXT NOT NULL DEFAULT 'nouveau',
            date_creation TEXT DEFAULT CURRENT_TIMESTAMP)""")
        curseur = con.execute(requete, valeurs)
        lignes = [dict(l) for l in curseur.fetchall()]
        return curseur.lastrowid, curseur.rowcount, lignes

def creer_ticket(texte, categorie):
    return _executer(
        "INSERT INTO tickets (texte, categorie) VALUES (?, ?)",
        (texte, categorie))[0]

def lister_tickets():
    return _executer("SELECT * FROM tickets ORDER BY id DESC")[2]

def mettre_a_jour(numero, statut):
    if statut not in STATUTS:
        raise ValueError(f"Statut inconnu : {statut}")
    modifies = _executer("UPDATE tickets SET statut = ? WHERE id = ?",
                         (statut, numero))[1]
    if modifies == 0:
        raise ValueError(f"Ticket introuvable : {numero}")
