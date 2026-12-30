import os
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Détection compatible Evidently ancienne et nouvelle API
EVIDENTLY_AVAILABLE = False
EVIDENTLY_API = None
try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
    EVIDENTLY_AVAILABLE = True
    EVIDENTLY_API = "ancienne"
except Exception:
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        EVIDENTLY_AVAILABLE = True
        EVIDENTLY_API = "nouvelle"
    except Exception as e:
        print("[monitoring] Evidently non disponible :", e)

# Import du classifieur
try:
    from src.classifieur import classer
except ImportError:
    try:
        from classifieur import classer
    except ImportError:
        classer = None


def _base_dir():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def charger_donnees(reference_path=None, current_path=None):
    base = _base_dir()
    reference_path = reference_path or os.path.join(base, "data", "demandes.csv")
    current_path = current_path or os.path.join(base, "data", "test.csv")

    ref_df = pd.read_csv(reference_path)
    cur_df = pd.read_csv(current_path)

    if "texte" not in ref_df.columns or "texte" not in cur_df.columns:
        raise ValueError("Les fichiers CSV doivent contenir une colonne 'texte'.")

    return ref_df, cur_df


def extraire_features_texte(df):
    textes = df["texte"].astype(str)
    return pd.DataFrame({
        "longueur": textes.str.len(),
        "nb_mots": textes.str.split().str.len(),
        "nb_majuscules": textes.apply(lambda s: sum(1 for c in s if c.isupper())),
    })


def predire_categories(df):
    if classer is None:
        return pd.Series(["inconnu"] * len(df)), pd.Series([0.0] * len(df))
    cats = []
    scores = []
    for t in df["texte"].astype(str):
        c, s = classer(t)
        cats.append(c)
        scores.append(s)
    return pd.Series(cats), pd.Series(scores)


def calculer_derive_statistique(ref_features, cur_features):
    rapport = {}
    colonnes_derivees = 0

    for col in ref_features.columns:
        ref = ref_features[col].astype(float)
        cur = cur_features[col].astype(float)
        moy_ref = ref.mean()
        moy_cur = cur.mean()
        ecart_rel = abs(moy_cur - moy_ref) / (abs(moy_ref) + 1e-9)
        derivee = ecart_rel > 0.30
        if derivee:
            colonnes_derivees += 1
        rapport[col] = {
            "moyenne_reference": round(float(moy_ref), 3),
            "moyenne_courante": round(float(moy_cur), 3),
            "ecart_relatif": round(float(ecart_rel), 3),
            "derive_detectee": bool(derivee),
        }

    part_derivee = colonnes_derivees / max(len(ref_features.columns), 1)
    return {
        "details": rapport,
        "share_of_drifted_columns": round(float(part_derivee), 3),
        "derive_globale": bool(part_derivee > 0.30),
    }


def _extraire_share_drift(obj):
    """Cherche récursivement share_of_drifted_columns dans un dict Evidently."""
    if isinstance(obj, dict):
        if "share_of_drifted_columns" in obj:
            return float(obj["share_of_drifted_columns"])
        for v in obj.values():
            res = _extraire_share_drift(v)
            if res is not None:
                return res
    elif isinstance(obj, list):
        for item in obj:
            res = _extraire_share_drift(item)
            if res is not None:
                return res
    return None


def generer_rapport(reference_path=None, current_path=None,
                    output_html=None, output_json=None):
    base = _base_dir()
    reports_dir = os.path.join(base, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    output_html = output_html or os.path.join(reports_dir, "drift_report.html")
    output_json = output_json or os.path.join(reports_dir, "monitoring_summary.json")

    ref_df, cur_df = charger_donnees(reference_path, current_path)
    ref_feat = extraire_features_texte(ref_df)
    cur_feat = extraire_features_texte(cur_df)

    if classer is not None:
        ref_cats, ref_scores = predire_categories(ref_df)
        cur_cats, cur_scores = predire_categories(cur_df)
        ref_feat["categorie_predite"] = ref_cats.values
        cur_feat["categorie_predite"] = cur_cats.values
        ref_feat["score_confiance"] = ref_scores.values
        cur_feat["score_confiance"] = cur_scores.values

    evidently_share = None
    evidently_used = False

    if EVIDENTLY_AVAILABLE:
        try:
            # On ne garde que les colonnes numériques non constantes
            numeric_cols = [
                c for c in ref_feat.columns
                if pd.api.types.is_numeric_dtype(ref_feat[c])
                and c in cur_feat.columns
                and ref_feat[c].std() > 0
                and cur_feat[c].std() > 0
            ]

            drift_report = Report(metrics=[DataDriftPreset()])
            result = drift_report.run(
                reference_data=ref_feat[numeric_cols],
                current_data=cur_feat[numeric_cols],
            )

            # Nouvelle API : run() retourne un Snapshot avec save_html()
            # Ancienne API : l'objet Report a save_html()
            saved = False
            if result is not None and hasattr(result, "save_html"):
                result.save_html(output_html)
                saved = True
            elif hasattr(drift_report, "save_html"):
                drift_report.save_html(output_html)
                saved = True

            if saved:
                evidently_used = True

            # Extraction du taux de dérive
            for obj in (result, drift_report):
                if obj is None:
                    continue
                data = None
                if hasattr(obj, "dict"):
                    data = obj.dict()
                elif hasattr(obj, "as_dict"):
                    data = obj.as_dict()
                elif hasattr(obj, "model_dump"):
                    data = obj.model_dump()

                if data is not None:
                    evidently_share = _extraire_share_drift(data)
                    if evidently_share is not None:
                        break

        except Exception as e:
            print("[monitoring] Erreur Evidently (fallback activé) :", e)

    stat_num_cols = [
        c for c in ref_feat.columns
        if pd.api.types.is_numeric_dtype(ref_feat[c]) and c in cur_feat.columns
    ]
    stat_drift = calculer_derive_statistique(
        ref_feat[stat_num_cols], cur_feat[stat_num_cols]
    )

    share = evidently_share if evidently_share is not None else stat_drift["share_of_drifted_columns"]
    retrain_needed = bool(share > 0.30)

    prediction_counts = {
        "reference": ref_feat["categorie_predite"].value_counts().to_dict()
        if "categorie_predite" in ref_feat.columns else {},
        "courant": cur_feat["categorie_predite"].value_counts().to_dict()
        if "categorie_predite" in cur_feat.columns else {},
    }

    summary = {
        "date_analyse": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "nb_reference": int(len(ref_df)),
        "nb_courant": int(len(cur_df)),
        "evidently_utilise": bool(evidently_used),
        "evidently_api": EVIDENTLY_API,
        "share_of_drifted_columns": float(share) if share is not None else 0.0,
        "derive_globale_detectee": bool(retrain_needed),
        "reentrainement_recommande": bool(retrain_needed),
        "details_statistiques": stat_drift["details"],
        "distribution_predictions": prediction_counts,
        "rapport_html": output_html,
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if not evidently_used:
        html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Rapport de dérive</title></head>
<body>
<h1>Rapport de dérive (fallback statistique)</h1>
<p>Date : {summary['date_analyse']}</p>
<p>Part de colonnes en dérive : {summary['share_of_drifted_columns']}</p>
<p>Réentraînement recommandé : {summary['reentrainement_recommande']}</p>
<pre>{json.dumps(stat_drift['details'], indent=2, ensure_ascii=False)}</pre>
</body></html>"""
        with open(output_html, "w", encoding="utf-8") as f:
            f.write(html)

    return summary


if __name__ == "__main__":
    resume = generer_rapport()
    print("✅ Rapport de dérive généré")
    print(json.dumps(resume, ensure_ascii=False, indent=2))
