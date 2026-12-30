import os
import joblib

_BUNDLE = None


def _charger_modele():
    global _BUNDLE
    if _BUNDLE is None:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        chemin = os.path.join(base, "models", "model.pkl")
        _BUNDLE = joblib.load(chemin)
    return _BUNDLE


def classer(texte):
    """Retourne (categorie, score) pour une demande client."""
    bundle = _charger_modele()
    vectorizer = bundle["vectorizer"]
    model = bundle["model"]
    labels = bundle["labels"]

    X = vectorizer.transform([str(texte)])
    proba = model.predict_proba(X)[0]
    idx = int(proba.argmax())
    return labels[idx], float(proba[idx])


# Alias utiles pour l'intégration avec les autres modules
predict_intent = classer
classer_demande = classer
