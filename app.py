"""
BetsNet — Assistant Support Client IA
Interface Gradio 6 moderne (Chat + Tableau de bord + Statistiques)
Compatible Hugging Face Spaces / ZeroGPU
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
    """Fonction vide : ZeroGPU exige au moins une fonction décorée."""
    pass


# =====================================================================
#  Chemins & imports des modules IA
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DB_PATH = Path(os.environ.get("DB_PATH", str(BASE_DIR / "support.db")))
KB_PATH = BASE_DIR / "data" / "base_connaissances.json"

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
#  Base SQLite applicative (journal des demandes pour le dashboard)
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
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                texte,
                categorie,
                float(score_cls),
                float(score_rech),
                route,
                ticket_id,
                reponse,
            ),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[app] log_demande: {e}")


def lire_demandes(limit=200):
    try:
        conn = sqlite3.connect(str(DB_PATH))
        df = pd.read_sql_query(
            "SELECT id, date, texte, categorie, score_cls, route, ticket_id "
            "FROM demandes_app ORDER BY id DESC LIMIT ?",
            conn,
            params=(limit,),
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


def trouver_source_faq(reponse_texte):
    """Retrouve la question FAQ correspondant à la réponse (pour affichage source)."""
    try:
        if not KB_PATH.exists():
            return None
        data = json.loads(KB_PATH.read_text(encoding="utf-8"))
        for item in data.get("faq", []):
            if item.get("reponse", "").strip() == str(reponse_texte).strip():
                return f"FAQ #{item.get('id')} — {item.get('question')}"
    except Exception:
        pass
    return None


# =====================================================================
#  Badges et panneau Copilote IA
# =====================================================================
BADGE_COLOR = {
    "information": ("#E0F2FE", "#0369A1", "ℹ️"),
    "assistance":  ("#DCFCE7", "#166534", "🛠️"),
    "réclamation": ("#FEE2E2", "#991B1B", "⚠️"),
    "autre":       ("#F1F5F9", "#475569", "❓"),
}


def _badge_html(categorie):
    bg, fg, ico = BADGE_COLOR.get(categorie, ("#F1F5F9", "#475569", "❓"))
    return (
        f'<span style="display:inline-flex;align-items:center;gap:6px;'
        f'padding:5px 12px;border-radius:999px;background:{bg};color:{fg};'
        f'font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.5px;">'
        f'{ico} {categorie}</span>'
    )


def _progress_bar(label, value, color="#0284C7"):
    pct = max(0, min(100, value * 100))
    return f"""
    <div style="margin-bottom:14px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;color:#475569;margin-bottom:4px;">
        <span>{label}</span><b style="color:#0F172A;">{value:.2f}</b>
      </div>
      <div style="height:8px;background:#E2E8F0;border-radius:999px;overflow:hidden;">
        <div style="width:{pct:.0f}%;height:100%;background:{color};border-radius:999px;"></div>
      </div>
    </div>
    """


def _render_copilot_panel(categorie=None, score_cls=0.0, score_rech=0.0, ticket=None, source=None, route="—"):
    if categorie is None:
        inner = """
        <div class="copilot-empty">
          <div style="font-size:38px;margin-bottom:10px;">🤖</div>
          <div style="font-weight:700;color:#0F172A;font-size:15px;">Copilote IA en attente</div>
          <p style="color:#64748B;font-size:13px;margin-top:6px;line-height:1.5;">
            Posez une question pour voir l’analyse en temps réel :
            classification, confiance, score de recherche et création de ticket.
          </p>
        </div>
        """
        return f"""
        <div class="copilot-wrap">
          <div class="copilot-title">🧠 Copilote IA · Analyse en direct</div>
          {inner}
        </div>
        """

    ticket_block = """
      <div class="copilot-box" style="background:#FFF7ED;border-color:#FED7AA;">
        <div style="font-size:12px;color:#9A3412;font-weight:700;">🎫 Ticket créé</div>
        <div style="font-size:20px;font-weight:800;color:#C2410C;">#{ticket}</div>
        <div style="font-size:12px;color:#9A3412;margin-top:2px;">Transmis au service compétent</div>
      </div>
    """.format(ticket=ticket) if ticket else """
      <div class="copilot-box" style="background:#ECFDF5;border-color:#A7F3D0;">
        <div style="font-size:12px;color:#065F46;font-weight:700;">✅ Résolution automatique</div>
        <div style="font-size:13px;color:#047857;margin-top:4px;">Aucun ticket requis</div>
      </div>
    """

    source_block = ""
    if source:
        source_block = f"""
        <div style="margin-top:12px;padding:10px 12px;background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;">
          <div style="font-size:11px;text-transform:uppercase;color:#64748B;font-weight:700;margin-bottom:4px;">📚 Source</div>
          <div style="font-size:12px;color:#334155;">{source}</div>
        </div>
        """

    inner = f"""
    <div style="display:flex;flex-direction:column;gap:12px;">
      <div>
        <div style="font-size:11px;text-transform:uppercase;color:#64748B;font-weight:700;margin-bottom:6px;">
          Catégorie détectée
        </div>
        {_badge_html(categorie)}
      </div>

      {_progress_bar("Confiance classification", score_cls, "#0284C7")}
      {_progress_bar("Score de recherche FAQ", score_rech, "#0D9488")}

      <div class="copilot-box" style="background:#F8FAFC;border-color:#E2E8F0;">
        <div style="font-size:12px;color:#64748B;font-weight:700;">Route décisionnelle</div>
        <div style="font-size:15px;font-weight:800;color:#0F172A;margin-top:2px;">
          {'Escalade vers conseiller' if route == 'escaladee' else 'Réponse automatique'}
        </div>
      </div>

      {ticket_block}
      {source_block}
    </div>
    """
    return f"""
    <div class="copilot-wrap">
      <div class="copilot-title">🧠 Copilote IA · Analyse en direct</div>
      {inner}
    </div>
    """


# =====================================================================
#  Pipeline Chat
# =====================================================================
def chat_fn(message, history):
    history = history or []
    if not message or not str(message).strip():
        return history, "", _render_copilot_panel()

    if classer is None or repondre is None:
        erreur = "⚠️ Modules IA indisponibles. Vérifiez les fichiers src/."
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": erreur},
        ]
        return history, "", _render_copilot_panel("autre", 0, 0, None, None, "escaladee")

    try:
        cat, score_cls = classer(message)
        res = repondre(message, categorie=cat)
        reponse = res.get("reponse", "Désolé, je n'ai pas pu répondre.")
        ticket = res.get("ticket")
        score_rech = float(res.get("score", 0.0))
        route = "escaladee" if ticket else "resolue"
        source = trouver_source_faq(reponse) if not ticket else None

        log_demande(message, cat, float(score_cls), score_rech, route, ticket, reponse)
        panel = _render_copilot_panel(cat, float(score_cls), score_rech, ticket, source, route)

    except Exception as e:
        reponse = f"⚠️ Erreur technique : {e}"
        panel = _render_copilot_panel("autre", 0, 0, None, None, "escaladee")

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reponse},
    ]
    return history, "", panel


def quick_chat(texte, history):
    new_history, _, panel = chat_fn(texte, history)
    return new_history, "", panel


def vider_chat():
    return [], "", _render_copilot_panel()


# =====================================================================
#  Cartes KPI
# =====================================================================
def _kpi_cards(demandes, resolues, escaladees, tickets_ouverts, taux_res, taux_esc):
    return f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-icon" style="background:#E0F2FE;color:#0369A1;">📨</div>
        <div>
          <div class="kpi-label">Demandes traitées</div>
          <div class="kpi-value" style="color:#0F172A;">{demandes}</div>
        </div>
      </div>
      <div class="kpi-card">
        <div class="kpi-icon" style="background:#DCFCE7;color:#166534;">✅</div>
        <div>
          <div class="kpi-label">Taux de résolution</div>
          <div class="kpi-value" style="color:#0D9488;">{taux_res:.1f}%</div>
          <div class="kpi-sub">{resolues} résolue(s)</div>
        </div>
      </div>
      <div class="kpi-card">
        <div class="kpi-icon" style="background:#FFEDD5;color:#C2410C;">🚀</div>
        <div>
          <div class="kpi-label">Taux d'escalade</div>
          <div class="kpi-value" style="color:#EA580C;">{taux_esc:.1f}%</div>
          <div class="kpi-sub">{escaladees} escalade(s)</div>
        </div>
      </div>
      <div class="kpi-card">
        <div class="kpi-icon" style="background:#FEE2E2;color:#B91C1C;">🎫</div>
        <div>
          <div class="kpi-label">Tickets ouverts</div>
          <div class="kpi-value" style="color:#DC2626;">{tickets_ouverts}</div>
          <div class="kpi-sub">À traiter par le support</div>
        </div>
      </div>
    </div>
    """


def _stats_from_db():
    df_d = lire_demandes(1000)
    df_t = lire_tickets()

    total = len(df_d)
    if total > 0:
        resolues = int((df_d["route"] == "resolue").sum())
        escaladees = int((df_d["route"] == "escaladee").sum())
        taux_res = 100.0 * resolues / total
        taux_esc = 100.0 * escaladees / total
    else:
        resolues = escaladees = 0
        taux_res = taux_esc = 0.0

    tickets_ouverts = 0
    if not df_t.empty and "statut" in df_t.columns:
        tickets_ouverts = int(df_t["statut"].isin(["nouveau", "en_cours"]).sum())

    return df_d, df_t, total, resolues, escaladees, tickets_ouverts, taux_res, taux_esc


# =====================================================================
#  Tableau de bord
# =====================================================================
def refresh_dashboard():
    df_d, df_t, total, resolues, escaladees, tickets_ouverts, taux_res, taux_esc = _stats_from_db()

    kpis = _kpi_cards(total, resolues, escaladees, tickets_ouverts, taux_res, taux_esc)

    if not df_t.empty:
        cols = [c for c in ["id", "date_creation", "categorie", "statut", "texte"] if c in df_t.columns]
        if cols:
            df_t = df_t[cols]
        ticket_ids = ["—"] + [str(int(x)) for x in df_t["id"].tolist()]
    else:
        ticket_ids = ["—"]

    if not df_d.empty:
        df_d = df_d.rename(columns={"score_cls": "confiance", "score_rech": "recherche"})

    return df_t, df_d, gr.update(choices=ticket_ids, value=ticket_ids[0]), kpis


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
    df_d, df_t, total, resolues, escaladees, tickets_ouverts, taux_res, taux_esc = _stats_from_db()
    cards = _kpi_cards(total, resolues, escaladees, tickets_ouverts, taux_res, taux_esc)

    cats = ["information", "assistance", "réclamation", "autre"]
    colors = {
        "information": "#0284C7",
        "assistance": "#0D9488",
        "réclamation": "#DC2626",
        "autre": "#64748B",
    }
    cat_html = ""
    if total > 0 and "categorie" in df_d.columns:
        vc = df_d["categorie"].value_counts()
        for c in cats:
            n = int(vc.get(c, 0))
            pct = 100.0 * n / total if total else 0
            cat_html += f"""
            <div style="margin-bottom:12px;">
              <div style="display:flex;justify-content:space-between;font-size:12px;color:#475569;margin-bottom:4px;">
                <span style="font-weight:600;">{c}</span>
                <span><b>{n}</b> ({pct:.0f}%)</span>
              </div>
              <div style="height:8px;background:#E2E8F0;border-radius:999px;overflow:hidden;">
                <div style="width:{pct:.0f}%;height:100%;background:{colors.get(c, '#64748B')};border-radius:999px;"></div>
              </div>
            </div>
            """
    else:
        cat_html = '<p style="color:#64748B;font-size:13px;">Aucune donnée pour le moment.</p>'

    # Figure 1 : catégories
    fig1 = go.Figure()
    if total > 0 and "categorie" in df_d.columns:
        counts = df_d["categorie"].value_counts()
        fig1.add_trace(go.Bar(
            x=counts.index.tolist(),
            y=counts.values.tolist(),
            marker_color=[colors.get(c, "#64748B") for c in counts.index],
            text=counts.values.tolist(),
            textposition="outside",
            width=0.5,
        ))
    fig1.update_layout(
        title=dict(text="Demandes par catégorie", font=dict(size=14, color="#0F172A")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="Inter, sans-serif", size=12, color="#334155"),
        showlegend=False,
    )
    fig1.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    fig1.update_xaxes(showgrid=False)

    # Figure 2 : statuts tickets (donut)
    fig2 = go.Figure()
    if not df_t.empty and "statut" in df_t.columns:
        st = df_t["statut"].value_counts()
        color_map = {"nouveau": "#F59E0B", "en_cours": "#0284C7", "resolu": "#0D9488"}
        fig2.add_trace(go.Pie(
            labels=st.index.tolist(),
            values=st.values.tolist(),
            hole=0.62,
            marker=dict(colors=[color_map.get(s, "#94A3B8") for s in st.index]),
            textinfo="label+percent",
            textfont=dict(size=12, color="#334155"),
        ))
        fig2.add_annotation(
            text=f"<b>{len(df_t)}</b><br><span style='font-size:11px'>tickets</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="#0F172A"),
        )
    fig2.update_layout(
        title=dict(text="Statuts des tickets", font=dict(size=14, color="#0F172A")),
        paper_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="Inter, sans-serif", size=12, color="#334155"),
        showlegend=False,
    )

    return cards, cat_html, fig1, fig2


# =====================================================================
#  CSS & Header
# =====================================================================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

body, .gradio-container, .main, .app {
  background: #F1F5F9 !important;
  color: #0F172A !important;
  font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}
.gradio-container {
  max-width: 1380px !important;
  margin: 0 auto !important;
  padding: 20px !important;
}
footer { display: none !important; }

/* Header */
.mnet-header {
  background: linear-gradient(135deg, #0B2545 0%, #0284C7 100%);
  color: white;
  padding: 26px 30px;
  border-radius: 18px;
  margin-bottom: 18px;
  box-shadow: 0 10px 30px rgba(2, 132, 199, 0.22);
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 16px;
}
.mnet-brand { display: flex; align-items: center; gap: 14px; }
.mnet-logo {
  width: 46px; height: 46px;
  background: rgba(255,255,255,0.16);
  border: 1px solid rgba(255,255,255,0.28);
  border-radius: 14px;
  display: flex; align-items: center; justify-content: center;
  font-size: 22px;
}
.mnet-header h1 { margin: 0; font-size: 22px; font-weight: 800; letter-spacing: -0.3px; }
.mnet-header p { margin: 3px 0 0; opacity: 0.88; font-size: 13px; }
.mnet-badges { display: flex; gap: 8px; flex-wrap: wrap; }
.mnet-badge {
  padding: 5px 11px;
  border-radius: 999px;
  background: rgba(255,255,255,0.14);
  border: 1px solid rgba(255,255,255,0.22);
  font-size: 11px;
  font-weight: 600;
  color: white;
}

/* Tabs */
.tab-nav {
  border-bottom: 2px solid #E2E8F0 !important;
  margin-bottom: 16px !important;
  gap: 6px !important;
}
.tab-nav button {
  font-weight: 700 !important;
  font-size: 14px !important;
  color: #64748B !important;
  padding: 10px 16px !important;
  border-radius: 10px 10px 0 0 !important;
}
.tab-nav button.selected {
  color: #0284C7 !important;
  border-bottom: 3px solid #0284C7 !important;
  background: rgba(2, 132, 199, 0.06) !important;
}

/* Panels / cards */
.gradio-group, .block {
  border-radius: 14px !important;
}
#chatbot-main {
  background: #FFFFFF !important;
  border: 1px solid #E2E8F0 !important;
  border-radius: 16px !important;
  box-shadow: 0 4px 20px rgba(15,23,42,0.05) !important;
}
#msg-box textarea {
  background: #FFFFFF !important;
  border: 1px solid #CBD5E1 !important;
  border-radius: 12px !important;
  color: #0F172A !important;
  font-size: 14px !important;
}
#send-btn {
  background: linear-gradient(135deg, #0284C7, #0369A1) !important;
  color: white !important;
  font-weight: 700 !important;
  border: none !important;
  border-radius: 12px !important;
  box-shadow: 0 4px 12px rgba(2,132,199,0.25) !important;
}
#clear-btn {
  background: #FFFFFF !important;
  color: #475569 !important;
  border: 1px solid #CBD5E1 !important;
  font-weight: 600 !important;
  border-radius: 12px !important;
}
.copilot-wrap {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 16px;
  padding: 18px;
  box-shadow: 0 4px 20px rgba(15,23,42,0.05);
  min-height: 520px;
}
.copilot-title {
  font-size: 13px;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.6px;
  color: #0284C7;
  margin-bottom: 14px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.copilot-empty {
  text-align: center;
  padding: 60px 16px;
}
.copilot-box {
  border: 1px solid #E2E8F0;
  border-radius: 12px;
  padding: 12px 14px;
  background: #F8FAFC;
}

/* KPI grid */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 14px;
  margin-bottom: 18px;
}
@media (max-width: 900px) {
  .kpi-grid { grid-template-columns: repeat(2, 1fr); }
}
.kpi-card {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 16px;
  padding: 18px;
  display: flex;
  align-items: center;
  gap: 14px;
  box-shadow: 0 4px 16px rgba(15,23,42,0.04);
}
.kpi-icon {
  width: 44px; height: 44px;
  border-radius: 12px;
  display: flex; align-items: center; justify-content: center;
  font-size: 20px;
  flex-shrink: 0;
}
.kpi-label {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.5px;
  color: #64748B;
  font-weight: 700;
}
.kpi-value {
  font-size: 26px;
  font-weight: 800;
  line-height: 1.15;
}
.kpi-sub {
  font-size: 11px;
  color: #94A3B8;
  margin-top: 2px;
}

/* Dataframes */
#df-tickets, #df-demandes {
  background: #FFFFFF !important;
  border: 1px solid #E2E8F0 !important;
  border-radius: 14px !important;
}
#df-tickets table, #df-demandes table {
  background: #FFFFFF !important;
  color: #0F172A !important;
}
#df-tickets th, #df-demandes th {
  background: #F8FAFC !important;
  color: #475569 !important;
  font-weight: 700 !important;
  font-size: 12px !important;
}
#df-tickets td, #df-demandes td {
  color: #1E293B !important;
  font-size: 13px !important;
}

/* Plot cards */
#plot-cat, #plot-statut {
  background: #FFFFFF !important;
  border: 1px solid #E2E8F0 !important;
  border-radius: 16px !important;
  padding: 10px !important;
  box-shadow: 0 4px 16px rgba(15,23,42,0.04) !important;
}
"""

HEADER = """
<div class="mnet-header">
  <div class="mnet-brand">
    <div class="mnet-logo">🌐</div>
    <div>
      <h1>BetsNet — Support Client IA</h1>
      <p>Assistant conversationnel · Classification NLP · FAQ vectorielle · Escalade intelligente</p>
    </div>
  </div>
  <div class="mnet-badges">
    <span class="mnet-badge">⚡ ZeroGPU</span>
    <span class="mnet-badge">🎓 M1 Informatique</span>
  </div>
</div>
"""

BIENVENUE = (
    "👋 **Bienvenue sur le support MadaNet !**\n\n"
    "Je peux vous renseigner sur nos **offres Internet** (Essentiel 10M, Confort 30M, Pro 100M), "
    "la **facturation**, le **Wi-Fi**, les **pannes**, ou transmettre votre **réclamation** à un conseiller.\n\n"
    "💡 *Utilisez les boutons ci-dessous ou écrivez votre question.*"
)


# =====================================================================
#  Construction de l'interface
# =====================================================================
def build_ui():
    with gr.Blocks(title="MadaNet — Support Client IA") as demo:
        gr.HTML(HEADER)

        with gr.Tabs():
            # =========================================================
            # ONGLET 1 : CHAT CLIENT + COPILOTE IA
            # =========================================================
            with gr.Tab("💬 Chat client"):
                with gr.Row():
                    with gr.Column(scale=7):
                        chatbot = gr.Chatbot(
                            value=[{"role": "assistant", "content": BIENVENUE}],
                            height=480,
                            buttons=["copy"],
                            label="Conversation",
                            elem_id="chatbot-main",
                            avatar_images=(None, "https://api.dicebear.com/7.x/bottts/svg?seed=madanet"),
                        )

                        with gr.Row():
                            msg = gr.Textbox(
                                placeholder="Posez votre question (ex: Combien coûte l'offre Confort ?)",
                                label="Votre message",
                                scale=4,
                                lines=2,
                                elem_id="msg-box",
                            )
                            with gr.Column(scale=1):
                                send_btn = gr.Button("📤 Envoyer", variant="primary", elem_id="send-btn")
                                clear_btn = gr.Button("🗑️ Effacer", elem_id="clear-btn")

                        gr.Markdown("**Questions rapides :**")
                        with gr.Row():
                            q1 = gr.Button("💰 Prix Confort", size="sm")
                            q2 = gr.Button("📶 Voyant rouge", size="sm")
                            q3 = gr.Button("🔑 Mot de passe Wi-Fi", size="sm")
                            q4 = gr.Button("⚠️ Réclamation", size="sm")

                    with gr.Column(scale=4):
                        copilot_html = gr.HTML(value=_render_copilot_panel())

                send_btn.click(chat_fn, inputs=[msg, chatbot], outputs=[chatbot, msg, copilot_html])
                msg.submit(chat_fn, inputs=[msg, chatbot], outputs=[chatbot, msg, copilot_html])
                clear_btn.click(vider_chat, outputs=[chatbot, msg, copilot_html])

                q1.click(lambda h: quick_chat("Combien coûte l'offre Confort ?", h),
                         inputs=[chatbot], outputs=[chatbot, msg, copilot_html])
                q2.click(lambda h: quick_chat("Que signifie le voyant rouge du modem ?", h),
                         inputs=[chatbot], outputs=[chatbot, msg, copilot_html])
                q3.click(lambda h: quick_chat("Comment changer le mot de passe Wi-Fi ?", h),
                         inputs=[chatbot], outputs=[chatbot, msg, copilot_html])
                q4.click(lambda h: quick_chat("Je veux un remboursement immédiat, ma connexion est coupée depuis 3 jours.", h),
                         inputs=[chatbot], outputs=[chatbot, msg, copilot_html])

            # =========================================================
            # ONGLET 2 : TABLEAU DE BORD
            # =========================================================
            with gr.Tab("📋 Tableau de bord"):
                dash_kpis = gr.HTML()

                with gr.Row():
                    with gr.Column(scale=8):
                        with gr.Row():
                            refresh_btn = gr.Button("🔄 Rafraîchir les données", variant="secondary")

                        with gr.Tabs():
                            with gr.Tab("🎫 Tickets"):
                                df_tickets = gr.Dataframe(
                                    label="Liste des tickets",
                                    interactive=False,
                                    elem_id="df-tickets",
                                )
                            with gr.Tab("📨 Demandes"):
                                df_demandes = gr.Dataframe(
                                    label="Demandes récentes",
                                    interactive=False,
                                    elem_id="df-demandes",
                                )

                    with gr.Column(scale=4):
                        gr.Markdown("### ⚙️ Gestion d'un ticket")
                        ticket_dd = gr.Dropdown(choices=["—"], value="—", label="Ticket à modifier")
                        statut_dd = gr.Dropdown(
                            choices=["nouveau", "en_cours", "resolu"],
                            value="en_cours",
                            label="Nouveau statut",
                        )
                        maj_btn = gr.Button("✅ Mettre à jour le statut", variant="primary")
                        maj_result = gr.Markdown("")

                refresh_btn.click(
                    refresh_dashboard,
                    outputs=[df_tickets, df_demandes, ticket_dd, dash_kpis],
                )
                maj_btn.click(
                    action_maj_statut,
                    inputs=[ticket_dd, statut_dd],
                    outputs=[maj_result, df_tickets, df_demandes, ticket_dd, dash_kpis],
                )

            # =========================================================
            # ONGLET 3 : STATISTIQUES
            # =========================================================
            with gr.Tab("📊 Statistiques"):
                with gr.Row():
                    refresh_stats_btn = gr.Button("🔄 Rafraîchir les statistiques", variant="secondary")

                stats_cards = gr.HTML()

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div style="font-weight:700;color:#0F172A;margin-bottom:10px;">Répartition par catégorie</div>')
                        cat_bars = gr.HTML()
                    with gr.Column(scale=1):
                        fig_cat = gr.Plot(elem_id="plot-cat")
                    with gr.Column(scale=1):
                        fig_statut = gr.Plot(elem_id="plot-statut")

                refresh_stats_btn.click(
                    compute_stats,
                    outputs=[stats_cards, cat_bars, fig_cat, fig_statut],
                )

        demo.load(
            refresh_dashboard,
            outputs=[df_tickets, df_demandes, ticket_dd, dash_kpis],
        )
        demo.load(
            compute_stats,
            outputs=[stats_cards, cat_bars, fig_cat, fig_statut],
        )

    return demo


# =====================================================================
#  Point d'entrée
# =====================================================================
if __name__ == "__main__":
    init_app_log()
    demo = build_ui()
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=7860,
        css=CSS,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="orange",
            neutral_hue="slate",
        ),
    )
