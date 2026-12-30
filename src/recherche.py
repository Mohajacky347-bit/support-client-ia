import json
from pathlib import Path
from sentence_transformers import SentenceTransformer, util

BASE = Path(__file__).resolve().parent.parent / "data" / "base_connaissances.json"
faq = json.loads(BASE.read_text(encoding="utf-8"))["faq"]

modele = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
vecteurs = modele.encode([q["question"] for q in faq], convert_to_tensor=True)

def chercher(texte):
    vecteur = modele.encode(texte, convert_to_tensor=True)
    scores = util.cos_sim(vecteur, vecteurs)[0]
    i = int(scores.argmax())
    return faq[i]["reponse"], float(scores[i])

if __name__ == "__main__":
    for demande in ["Mon internet est coupé", "Je veux être remboursé"]:
        print(demande, "->", chercher(demande))
