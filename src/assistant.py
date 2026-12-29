import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent))

from recherche import chercher
from tickets import creer_ticket

SEUIL = 0.70
SENSIBLES = ["rembours", "dédommag", "geste commercial", "litige",
             "réclam", "plainte", "délai", "technicien"]

def repondre(texte, categorie="autre"):
    reponse, score = chercher(texte)
    sensible = any(mot in texte.lower() for mot in SENSIBLES)

    if sensible or score < SEUIL:
        numero = creer_ticket(texte, categorie)
        message = (f"Votre demande a été transmise à un responsable "
                   f"(ticket n° {numero}).")
        return {"reponse": message, "score": score, "ticket": numero}

    return {"reponse": reponse, "score": score, "ticket": None}

if __name__ == "__main__":
    for demande in ["Mon internet est coupé",
                    "Je veux être remboursé",
                    "Vendez-vous des téléphones ?"]:
        print(demande, "->", repondre(demande))
