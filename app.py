"""
MadaNet — Assistant Support Client
Interface Gradio (Chat + Tableau de bord + Statistiques)
"""
import os
import sys
import sqlite3
import json
from pathlib import Path
from datetime import datetime

import pandas as pd
import gradio as gr
import plotly.graph_objects as go
import spaces


@spaces.GPU
def _gpu():
    """Fonction vide : ZeroGPU exige au moins une fonction GPU."""
    pass


# --- Chemins ---
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DB_PATH = Path(os.environ.get("DB_PATH", str(BASE_DIR / "support.db")))

# --- Modules IA ---
try:
    from classifieur import classer
except Exception as e:
    print(f"[app] Erreur import classifieur: {e}")
    classer = None

try:
    from assistant import repondre
except Exception as e:
    print(f"[app] Erreur import assistant: {e}")
    repondre = None


# =====================================================================
#  Log applicatif (pour le tableau de bord et les statistiques)
# =====================================================================
def init_app_log():
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS demandes_app (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            texte TEXT,
            categorie TEXT,
            score_cls REAL,
            score_rech REAL,
            route TEXT,
            ticket_id INTEGER,
            reponse TEXT
        )
    """)
    conn.commit()
    conn.close()


def log_demande(texte, categorie, score_cls, score_rech, route, ticket_id, reponse):
    try:
        conn = sqlite3.connect(str(DB_PATH))
        conn.execute(
            "INSERT INTO demandes_app (date, texte, categorie, score_cls, score_rech, route, ticket_id, reponse) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), texte, categorie,
             float(score_cls), float(score_rech), route, ticket_id, reponse),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[app] log_demande: {e}")


def lire_demandes(limit=100):
    try:
        conn = sqlite3.connect(str(DB_PATH))
        df = pd.read_sql_query(
            "SELECT id, date, texte, categorie, score_cls, route, ticket_id "
            "FROM demandes_app ORDER BY id DESC LIMIT ?", conn, params=(limit,)
        )
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


def lire_tickets():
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

    try:
        if DB_PATH.exists():
            conn = sqlite3.connect(str(DB_PATH))
            df = pd.read_sql_query("SELECT * FROM tickets ORDER BY id DESC", conn)
            conn.close()
            return df
    except Exception:
        pass
    return pd.DataFrame()


def maj_statut_ticket(ticket_id, statut):
    try:
        import tickets as tk
        for fn_name in ("mettre_a_jour", "mettre_a_jour_ticket", "update_statut", "set_statut"):
            fn = getattr(tk, fn_name, None)
            if callable(fn):
                try:
                    fn(ticket_id, statut)
                    return True, f"Ticket #{ticket_id} → {statut}"
                except TypeError:
                    fn(ticket_id, statut=statut)
                    return True, f"Ticket #{ticket_id} → {statut}"
    except Exception:
        pass

    try:
        conn = sqlite3.connect(str(DB_PATH))
        cur = conn.execute("UPDATE tickets SET statut = ? WHERE id = ?", (statut, ticket_id))
        conn.commit()
        conn.close()
        if cur.rowcount == 0:
            return False, f"Ticket #{ticket_id} introuvable"
        return True, f"Ticket #{ticket_id} → {statut}"
    except Exception as e:
        return False, f"Erreur : {e}"


# =====================================================================
#  Pipeline chat
# =====================================================================
BADGE_COLOR = {
    "information": ("#DBEAFE", "#1E40AF", "ℹ️"),
    "assistance":  ("#D1FAE5", "#065F46", "🛠️"),
    "réclamation": ("#FEE2E2", "#991B1B", "⚠️"),
    "autre":       ("#E5E7EB", "#374151", "❓"),
}


def _badge_html(categorie):
    bg, fg, ico = BADGE_COLOR.get(categorie, ("#E5E7EB", "#374151", "❓"))
    return (
        f'<span style="display:inline-block;padding:3px 10px;border-radius:999px;'
        f'background:{bg};color:{fg};font-size:11px;font-weight:700;'
        f'text-transform:uppercase;letter-spacing:0.4px;">{ico} {categorie}</span>'
    )


def _meta_html(categorie, score_cls, score_rech, ticket, source=None):
    ticket_html = ""
    if ticket:
        ticket_html = (
            f'<span style="display:inline-flex;align-items:center;gap:6px;'
            f'padding:4px 10px;border-radius:8px;background:#FFF7ED;'
            f'border-left:3px solid #F4A261;color:#9A3412;font-size:12px;font-weight:600;">'
            f'🎫 Ticket #{ticket}</span>'
        )
    source_html = ""
    if source:
        source_html = (
            f'<span style="color:#6B7280;font-size:12px;">📚 {source}</span>'
        )

    return f"""
    <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;
                padding:12px 16px;background:#FFFFFF;border:1px solid #E5E7EB;
                border-radius:12px;margin-top:8px;">
      {_badge_html(categorie)}
      <span style="color:#6B7280;font-size:12px;">
        🎯 confiance <b style="color:#0B3C5D;">{score_cls:.2f}</b>
      </span>
      <span style="color:#6B7280;font-size:12px;">
        🔍 recherche <b style="color:#0B3C5D;">{score_rech:.2f}</b>
      </span>
      {source_html}
      {ticket_html}
    </div>
    """


def chat_fn(message, history):
    if not message or not message.strip():
        return history, "", "<div></div>"

    if classer is None or repondre is None:
        erreur = "⚠️ Modules IA indisponibles. Vérifiez les fichiers src/."
        history = history + [(message, erreur)]
        return history, "", "<div></div>"

    try:
        cat, score_cls = classer(message)
        res = repondre(message, categorie=cat)
        reponse = res.get("reponse", "Désolé, je n'ai pas pu répondre.")
        ticket = res.get("ticket")
        score_rech = res.get("score", 0.0)
        route = "escaladee" if ticket else "resolue"

        log_demande(message, cat, score_cls, score_rech, route, ticket, reponse)
        meta = _meta_html(cat, score_cls, score_rech, ticket)

    except Exception as e:
        reponse = f"⚠️ Erreur technique : {e}"
        meta = _meta_html("autre", 0.0, 0.0, None)

    history = history + [(message, reponse)]
    return history, "", meta


def vider_chat():
    return [], "", "<div></div>"


# =====================================================================
#  Tableau de bord
# =====================================================================
def refresh_dashboard():
    df_tickets = lire_tickets()
    df_demandes = lire_demandes(200)

    if not df_tickets.empty:
        # Colonnes préférées pour l'affichage
        cols = [c for c in ["id", "date_creation", "categorie", "statut", "texte"]
                if c in df_tickets.columns]
        if cols:
            df_tickets = df_tickets[cols]
        ticket_ids = ["—"] + [str(int(x)) for x in df_tickets["id"].tolist()] \
            if "id" in df_tickets.columns else ["—"]
    else:
        ticket_ids = ["—"]

    if not df_demandes.empty:
        df_demandes = df_demandes.rename(columns={
            "score_cls": "confiance", "score_rech": "recherche"
        })

    return df_tickets, df_demandes, gr.update(choices=ticket_ids, value=ticket_ids[0])


def action_maj_statut(ticket_choice, statut):
    if not ticket_choice or ticket_choice == "—":
        return "⚠️ Sélectionnez un ticket.", *refresh_dashboard()

    try:
        ticket_id = int(ticket_choice)
    except ValueError:
        return "⚠️ Numéro de ticket invalide.", *refresh_dashboard()

    ok, msg = maj_statut_ticket(ticket_id, statut)
    return ("✅ " if ok else "❌ ") + msg, *refresh_dashboard()


# =====================================================================
#  Statistiques
# =====================================================================
def compute_stats():
    df_d = lire_demandes(1000)
    df_t = lire_tickets()

    total = len(df_d)
    if total > 0:
        resolues = int((df_d["route"] == "resolue").sum())
        escaladees = int((df_d["route"] == "escaladee").sum())
        taux_res = 100 * resolues / total
        taux_esc = 100 * escaladees / total
    else:
        resolues = escaladees = 0
        taux_res = taux_esc = 0.0

    tickets_ouverts = 0
    if not df_t.empty and "statut" in df_t.columns:
        tickets_ouverts = int(df_t["statut"].isin(["nouveau", "en_cours"]).sum())

    cards = f"""
    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:24px;">
      <div style="background:white;border-radius:14px;padding:20px;border:1px solid #E5E7EB;
                  box-shadow:0 2px 8px rgba(0,0,0,0.04);">
        <div style="font-size:12px;color:#6B7280;text-transform:uppercase;letter-spacing:0.5px;">
          Demandes traitées</div>
        <div style="font-size:30px;font-weight:700;color:#0B3C5D;margin-top:6px;">{total}</div>
      </div>
      <div style="background:white;border-radius:14px;padding:20px;border:1px solid #E5E7EB;
                  box-shadow:0 2px 8px rgba(0,0,0,0.04);">
        <div style="font-size:12px;color:#6B7280;text-transform:uppercase;letter-spacing:0.5px;">
          Taux de résolution</div>
        <div style="font-size:30px;font-weight:700;color:#2A9D8F;margin-top:6px;">
          {taux_res:.1f}%</div>
      </div>
      <div style="background:white;border-radius:14px;padding:20px;border:1px solid #E5E7EB;
                  box-shadow:0 2px 8px rgba(0,0,0,0.04);">
        <div style="font-size:12px;color:#6B7280;text-transform:uppercase;letter-spacing:0.5px;">
          Taux d'escalade</div>
        <div style="font-size:30px;font-weight:700;color:#F4A261;margin-top:6px;">
          {taux_esc:.1f}%</div>
      </div>
      <div style="background:white;border-radius:14px;padding:20px;border:1px solid #E5E7EB;
                  box-shadow:0 2px 8px rgba(0,0,0,0.04);">
        <div style="font-size:12px;color:#6B7280;text-transform:uppercase;letter-spacing:0.5px;">
          Tickets ouverts</div>
        <div style="font-size:30px;font-weight:700;color:#E63946;margin-top:6px;">
          {tickets_ouverts}</div>
      </div>
    </div>
    """

    # Graphique 1 : catégories
    fig1 = go.Figure()
    if total > 0 and "categorie" in df_d.columns:
        counts = df_d["categorie"].value_counts()
        colors = {
            "information": "#0077B6", "assistance": "#2A9D8F",
            "réclamation": "#E63946", "autre": "#6C757D"
        }
        fig1.add_trace(go.Bar(
            x=counts.index.tolist(),
            y=counts.values.tolist(),
            marker_color=[colors.get(c, "#6C757D") for c in counts.index],
            text=counts.values.tolist(),
            textposition="outside",
        ))
    fig1.update_layout(
        title="Répartition des demandes par catégorie",
        plot_bgcolor="white", paper_bgcolor="white",
        height=340, margin=dict(l=20, r=20, t=50, b=20),
        font=dict(family="Inter, sans-serif", size=12, color="#374151"),
        showlegend=False,
    )
    fig1.update_yaxes(showgrid=True, gridcolor="#F3F4F6")

    # Graphique 2 : statuts tickets
    fig2 = go.Figure()
    if not df_t.empty and "statut" in df_t.columns:
        st = df_t["statut"].value_counts()
        color_map = {"nouveau": "#F59E0B", "en_cours": "#0077B6", "resolu": "#2A9D8F"}
        fig2.add_trace(go.Pie(
            labels=st.index.tolist(),
            values=st.values.tolist(),
            hole=0.55,
            marker=dict(colors=[color_map.get(s, "#9CA3AF") for s in st.index]),
            textinfo="label+percent",
        ))
    fig2.update_layout(
        title="Répartition des tickets par statut",
        paper_bgcolor="white",
        height=340, margin=dict(l=20, r=20, t=50, b=20),
        font=dict(family="Inter, sans-serif", size=12, color="#374151"),
        showlegend=False,
    )

    return cards, fig1, fig2


# =====================================================================
#  Interface Gradio
# =====================================================================
CSS = """
.gradio-container {max-width: 1400px !important; margin: 0 auto !important; background: #F5F7FA !important;}
footer {display: none !important;}

.madanet-header {
    background: linear-gradient(135deg, #0B3C5D 0%, #0077B6 100%);
    color: white;
    padding: 28px 32px;
    border-radius: 16px;
    margin-bottom: 20px;
    box-shadow: 0 8px 24px rgba(11, 60, 93, 0.18);
}
.madanet-header h1 {margin: 0; font-size: 26px; font-weight: 700; letter-spacing: -0.3px;}
.madanet-header p  {margin: 6px 0 0; opacity: 0.92; font-size: 14px;}

.tab-nav button {font-weight: 600 !important; font-size: 14px !important;}
"""

HEADER = """
<div class="madanet-header">
  <h1>🌐 MadaNet — Assistant Support Client</h1>
  <p>Fournisseur Internet fictif · Master 1 Informatique · Projet 3</p>
</div>
"""

BIENVENUE = (
    "👋 Bonjour ! Je suis l'assistant MadaNet.\n\n"
    "Posez-moi une question sur nos **forfaits**, votre **box**, votre **facture**, "
    "une **assistance technique** ou une **réclamation**.\n\n"
    "Je réponds à partir de notre base de connaissances officielle. "
    "Pour les demandes sensibles ou hors périmètre, un ticket est créé automatiquement."
)


def build_ui():
    with gr.Blocks(css=CSS, title="MadaNet — Support Client",
                   theme=gr.themes.Soft(primary_hue="blue", secondary_hue="orange")) as demo:

        gr.HTML(HEADER)

        with gr.Tabs():
            # ---------- ONGLET 1 : CHAT ----------
            with gr.Tab("💬 Chat client"):
                chatbot = gr.Chatbot(
                    value=[(None, BIENVENUE)],
                    height=420,
                    show_copy_button=True,
                    label="Conversation",
                    avatar_images=(None, "https://api.dicebear.com/7.x/bottts/svg?seed=madanet"),
                )
                meta_html = gr.HTML("<div></div>")

                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="Écrivez votre message...",
                        label="Votre message",
                        scale=4,
                        lines=2,
                    )
                    with gr.Column(scale=1):
                        send_btn = gr.Button("📤 Envoyer", variant="primary")
                        clear_btn = gr.Button("🗑️ Effacer")

                send_btn.click(chat_fn, inputs=[msg, chatbot], outputs=[chatbot, msg, meta_html])
                msg.submit(chat_fn, inputs=[msg, chatbot], outputs=[chatbot, msg, meta_html])
                clear_btn.click(vider_chat, outputs=[chatbot, msg, meta_html])

            # ---------- ONGLET 2 : TABLEAU DE BORD ----------
            with gr.Tab("📋 Tableau de bord"):
                with gr.Tabs():
                    with gr.Tab("🎫 Tickets"):
                        with gr.Row():
                            refresh_btn = gr.Button("🔄 Rafraîchir", variant="secondary")
                        df_tickets = gr.Dataframe(label="Tickets", interactive=False)

                        with gr.Row():
                            ticket_dd = gr.Dropdown(choices=["—"], value="—", label="Ticket à modifier")
                            statut_dd = gr.Dropdown(
                                choices=["nouveau", "en_cours", "resolu"],
                                value="en_cours",
                                label="Nouveau statut",
                            )
                            maj_btn = gr.Button("✅ Mettre à jour", variant="primary")

                        maj_result = gr.Markdown("")

                    with gr.Tab("📨 Demandes"):
                        df_demandes = gr.Dataframe(label="Demandes récentes", interactive=False)

                refresh_btn.click(
                    refresh_dashboard,
                    outputs=[df_tickets, df_demandes, ticket_dd],
                )
                maj_btn.click(
                    action_maj_statut,
                    inputs=[ticket_dd, statut_dd],
                    outputs=[maj_result, df_tickets, df_demandes, ticket_dd],
                )

            # ---------- ONGLET 3 : STATISTIQUES ----------
            with gr.Tab("📊 Statistiques"):
                with gr.Row():
                    refresh_stats_btn = gr.Button("🔄 Rafraîchir les statistiques", variant="secondary")
                cards_html = gr.HTML()
                with gr.Row():
                    fig_cat = gr.Plot(label="Catégories")
                    fig_statut = gr.Plot(label="Statuts")

                refresh_stats_btn.click(
                    compute_stats,
                    outputs=[cards_html, fig_cat, fig_statut],
                )

        # Initialisation au chargement
        demo.load(refresh_dashboard, outputs=[df_tickets, df_demandes, ticket_dd])
        demo.load(compute_stats, outputs=[cards_html, fig_cat, fig_statut])

    return demo


# =====================================================================
#  Point d'entrée
# =====================================================================
if __name__ == "__main__":
    init_app_log()
    demo = build_ui()
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
