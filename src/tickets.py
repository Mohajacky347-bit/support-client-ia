
import sqlite3
from contextlib import closing

DB = "tickets.db"
STATUTS = ("ouvert", "en cours", "résolu")

def _executer(requete, valeurs=()):
    with closing(sqlite3.connect(DB)) as con, con:
        con.row_factory = sqlite3.Row
        con.execute("""CREATE TABLE IF NOT EXISTS tickets (
            numero INTEGER PRIMARY KEY AUTOINCREMENT,
            texte TEXT NOT NULL,
            categorie TEXT NOT NULL,
            statut TEXT NOT NULL DEFAULT 'ouvert',
            cree_le TEXT DEFAULT CURRENT_TIMESTAMP)""")
        curseur = con.execute(requete, valeurs)
        return curseur.lastrowid, [dict(l) for l in curseur.fetchall()]

def creer_ticket(texte, categorie):
    return _executer(
        "INSERT INTO tickets (texte, categorie) VALUES (?, ?)",
        (texte, categorie))[0]

def lister_tickets():
    return _executer("SELECT * FROM tickets ORDER BY numero")[1]

def changer_statut(numero, statut):
    if statut not in STATUTS:
        raise ValueError(f"Statut inconnu : {statut}")
    _executer("UPDATE tickets SET statut = ? WHERE numero = ?",
              (statut, numero))

if __name__ == "__main__":
    n = creer_ticket("Je veux un remboursement", "réclamation")
    changer_statut(n, "en cours")
    print(lister_tickets())
