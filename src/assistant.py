import json
import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from recherche import chercher, BASE
from tickets import creer_ticket

SEUIL = 0.58
SENSIBLES = ["rembours", "dédommag", "geste commercial", "litige",
             "réclam", "plainte", "délai", "technicien"]

offres = json.loads(BASE.read_text(encoding="utf-8"))["offres"]
DEBITS = {int(o["debit"].split()[0]) for o in offres}

def offre_inconnue(texte):
    cites = re.findall(r"(\d+)\s*(?:m|mb|mbps|m[ée]gas?)\b", texte.lower())
    return any(int(d) not in DEBITS for d in cites)

def repondre(texte, categorie=None):
    reponse, score = chercher(texte)
    sensible = any(mot in texte.lower() for mot in SENSIBLES)

    if (categorie in ("réclamation", "autre") or sensible
            or offre_inconnue(texte) or score < SEUIL):
        numero = creer_ticket(texte, categorie or "autre")
        message = (f"Votre demande a été transmise à un responsable "
                   f"(ticket n° {numero}).")
        return {"reponse": message, "score": score, "ticket": numero}

    return {"reponse": reponse, "score": score, "ticket": None}
