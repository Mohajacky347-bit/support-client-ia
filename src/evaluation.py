import csv
import os
import sys
import tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
# base temporaire : l'évaluation ne pollue pas les vrais tickets
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "eval.db")

from classifieur import classer
from assistant import repondre

# Numéros des demandes de test (1 à 30) qui DOIVENT créer un ticket
ESCALADE_ATTENDUE = {1, 2, 3, 4, 7, 8, 10, 12, 16, *range(19, 31)}

with open(RACINE / "data" / "test.csv", encoding="utf-8") as f:
    demandes = list(csv.DictReader(f))

lignes = []
for n, d in enumerate(demandes, 1):
    categorie, _ = classer(d["texte"])
    r = repondre(d["texte"], categorie=categorie)
    lignes.append({
        "numero": n, "texte": d["texte"],
        "categorie_attendue": d["categorie"], "categorie_predite": categorie,
        "escalade_attendue": n in ESCALADE_ATTENDUE,
        "escalade_obtenue": r["ticket"] is not None,
        "score_recherche": round(r["score"], 3), "reponse": r["reponse"],
    })

def taux(nom, ok, total):
    print(f"{nom} : {ok}/{total} ({100 * ok / total if total else 0:.1f} %)")

a_escalader = [l for l in lignes if l["escalade_attendue"]]
a_resoudre = [l for l in lignes if not l["escalade_attendue"]]

taux("Précision de classification",
     sum(l["categorie_attendue"] == l["categorie_predite"] for l in lignes), len(lignes))
taux("Taux de résolution automatique",
     sum(not l["escalade_obtenue"] for l in lignes), len(lignes))
taux("Escalades correctement déclenchées",
     sum(l["escalade_obtenue"] for l in a_escalader), len(a_escalader))
taux("Escalades inutiles",
     sum(l["escalade_obtenue"] for l in a_resoudre), len(a_resoudre))

sortie = RACINE / "data" / "resultats_evaluation.csv"
with open(sortie, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=lignes[0].keys())
    w.writeheader()
    w.writerows(lignes)
print("Détail :", sortie)
