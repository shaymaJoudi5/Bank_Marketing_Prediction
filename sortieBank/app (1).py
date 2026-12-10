# ============================================================
# BANK MARKETING ANALYTICS  (version 3 : épurée, réglages sur le côté)
# Application de démonstration - Projet Machine Learning
# Compatible avec le notebook final (Pipeline complet + calibrateur + variante sans calendrier)
# ============================================================

import inspect
import io
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge

# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(page_title="Bank Marketing Analytics", page_icon="🏦",
                   layout="wide", initial_sidebar_state="expanded")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modele_bank_marketing.joblib"
FICHIER_TEST = "clients_test.csv"      # clients du jeu de test (jamais vus à l'entraînement), avec la colonne y
FICHIER_COMPLET = "bank-full.csv"      # facultatif : sert uniquement à l'atelier d'hyperparamètres

# use_container_width est déprécié dans les versions récentes de Streamlit (remplacé par width="stretch")
_NOUVELLE_API = "width" in inspect.signature(st.button).parameters
STRETCH = {"width": "stretch"} if _NOUVELLE_API else {"use_container_width": True}

PRIMARY, ACCENT, ACCENT_LIGHT = "#1E3A5F", "#3B6FD1", "#9CC3E6"
SUCCESS, WARNING, DANGER = "#0F766E", "#D97706", "#B91C1C"
CARD_BG, MUTED, GRID = "#FFFFFF", "#64748B", "#E2E8F0"
TAUX_BASE = 11.7                        # part de « yes » dans les données (%)

COLONNES_BRUTES = ["age", "job", "marital", "education", "default", "balance", "housing", "loan",
                   "contact", "day", "month", "campaign", "pdays", "previous", "poutcome"]
COLONNES_NUM = ["age", "balance", "day", "campaign", "pdays", "previous"]
COLONNES_CAT = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]

NOMS = {"age": "Âge", "balance": "Solde", "job": "Métier", "marital": "Situation familiale",
        "education": "Éducation", "default": "Défaut de crédit", "housing": "Prêt immobilier",
        "loan": "Prêt personnel", "contact": "Type de contact", "day": "Jour du contact",
        "month": "Mois du contact", "campaign": "Contacts (campagne)", "pdays": "Jours depuis dernier contact",
        "previous": "Contacts précédents", "poutcome": "Résultat campagne précédente"}

# Valeurs testées pour les variables numériques (analyse « et si... ? »)
GRILLES_NUM = {"age": list(range(18, 96, 2)),
               "balance": [-1000, -500, 0, 250, 500, 1000, 2000, 3500, 5000, 8000, 12000],
               "day": list(range(1, 32)),
               "campaign": list(range(1, 21)),
               "pdays": [10, 30, 60, 90, 180, 270, 365, 500],
               "previous": list(range(1, 11))}

plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "font.size": 8.5})

# ------------------------------------------------------------
# 2. STYLE
# ------------------------------------------------------------

st.markdown(
    f"""
<style>
    .stApp {{ background: linear-gradient(180deg, #F4F7FB 0%, #EEF3FA 100%); }}
    .block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1300px; }}
    [data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {GRID}; }}
    .main-title {{ font-size: 2rem; font-weight: 800; color: {PRIMARY}; margin-bottom: 0.1rem; letter-spacing: -0.02em; }}
    .subtitle {{ color: {MUTED}; font-size: 1rem; margin-bottom: 1rem; }}
    div[data-testid="stMetric"] {{ background: {CARD_BG}; border: 1px solid {GRID}; border-radius: 12px;
        padding: 10px 14px; box-shadow: 0 1px 3px rgba(15, 28, 46, 0.04); }}
    div[data-testid="stMetricLabel"] {{ color: {MUTED}; font-size: 0.8rem; }}
    div[data-testid="stMetricValue"] {{ color: {PRIMARY}; font-weight: 700; font-size: 1.5rem; }}
    .callout {{ background: linear-gradient(135deg, #EEF4FF 0%, #F8FAFF 100%); border-left: 4px solid {ACCENT};
        border-radius: 0 12px 12px 0; padding: 12px 16px; margin: 0.5rem 0 0.8rem 0; color: {PRIMARY}; }}
    .callout-warn {{ background: linear-gradient(135deg, #FFFBEB 0%, #FFF7ED 100%); border-left: 4px solid {WARNING};
        border-radius: 0 12px 12px 0; padding: 12px 16px; margin: 0.5rem 0 0.8rem 0; color: {PRIMARY}; }}
    .lecture {{ font-size: 0.84rem; color: #334155; background: #F1F5F9; border-radius: 8px;
        padding: 6px 10px; margin: 0.15rem 0 0.9rem 0; line-height: 1.35; }}
    .verdict {{ border-radius: 14px; padding: 16px 22px; margin: 0.4rem 0 0.9rem 0; color: white; font-size: 1.02rem; }}
    .verdict b {{ font-size: 1.3rem; }}
    .verdict-oui {{ background: linear-gradient(135deg, #0F766E 0%, #14A38F 100%); }}
    .verdict-non {{ background: linear-gradient(135deg, #B45309 0%, #D97706 100%); }}
    h1, h2, h3 {{ color: {PRIMARY}; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
    .stTabs [data-baseweb="tab"] {{ border-radius: 10px 10px 0 0; padding: 8px 14px; font-weight: 600; }}
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# 3. CHARGEMENT DU MODELE
# ------------------------------------------------------------

if not MODEL_PATH.exists():
    st.error(f"Fichier du modèle introuvable : `{MODEL_PATH.name}`. Placez `modele_bank_marketing.joblib` "
             "(exporté par le notebook) dans le même dossier que `app.py`.")
    st.stop()


@st.cache_resource
def charger_modele():
    return joblib.load(MODEL_PATH)


try:
    paquet = charger_modele()
except Exception as e:
    st.error("Impossible de charger le modèle. Cause la plus fréquente : la version de scikit-learn installée "
             "n'est pas celle utilisée pour entraîner le modèle (voir `requirements.txt`, scikit-learn doit être "
             f"identique).\n\nDétail technique : `{type(e).__name__}: {e}`")
    st.stop()

versions = paquet.get("versions", {})
try:
    import sklearn
    if versions.get("scikit-learn") and versions["scikit-learn"] != sklearn.__version__:
        st.warning(f"Version de scikit-learn différente : modèle entraîné avec {versions['scikit-learn']}, "
                   f"application lancée avec {sklearn.__version__}. Les prédictions peuvent être faussées.")
except Exception:
    pass

nom_modele = paquet.get("nom_modele", "Gradient Boosting")
seuil_f1 = float(paquet["seuil"])
seuil_rentable_nb = float(paquet.get("seuil_rentable", seuil_f1))
colonnes_modele = paquet["colonnes_modele"]
modalites = paquet["modalites"]
bornes = paquet["bornes"]                         # [min, max, médiane]
n_test = int(paquet.get("n_test", 9043))
n_test_pos = int(paquet.get("n_test_positifs", 1058))
gain_defaut = float(paquet.get("gain_defaut", 10))
cout_defaut = float(paquet.get("cout_defaut", 1))

NOM_PRINCIPAL = f"Modèle principal ({nom_modele})"
NOM_VARIANTE = "Variante sans mois ni jour (campagne future)"
MODELES = {NOM_PRINCIPAL: {"pipeline": paquet["pipeline"], "seuil": seuil_f1,
                           "calibrateur": paquet.get("calibrateur"), "sans_calendrier": False}}
if "variante_sans_calendrier" in paquet:
    _v = paquet["variante_sans_calendrier"]
    MODELES[NOM_VARIANTE] = {"pipeline": _v["pipeline"], "seuil": float(_v["seuil"]),
                             "calibrateur": _v.get("calibrateur"), "sans_calendrier": True}


# ------------------------------------------------------------
# 4. FONCTIONS UTILITAIRES
# ------------------------------------------------------------

def lire_csv(nom):
    chemin = BASE_DIR / nom
    if chemin.exists():
        try:
            return pd.read_csv(chemin)
        except Exception as e:
            st.warning(f"Impossible de lire {nom} : {e}")
    return None


def format_nombre(x):
    try:
        return f"{int(x):,}".replace(",", " ")
    except Exception:
        return str(x)


def pct(x, d=0):
    return f"{x * 100:.{d}f} %".replace(".", ",")


def fr(x, d=2):
    """Nombre avec virgule décimale."""
    return f"{x:.{d}f}".replace(".", ",")


def style_axes(ax, title=None, xlabel=None, ylabel=None, grille="y"):
    if title:
        ax.set_title(title, color=PRIMARY, fontweight="700", pad=8, fontsize=9.5)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.grid(axis=grille, color=GRID, alpha=0.8, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)


def montrer(fig):
    """Affiche une figure à une taille réglable depuis la barre latérale (curseur « Taille des graphiques »)."""
    fig.tight_layout()
    largeur_px = int(fig.get_size_inches()[0] * 100 * ECHELLE)
    tampon = io.BytesIO()
    fig.savefig(tampon, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    st.image(tampon.getvalue(), width=max(largeur_px, 200))


def lecture(texte):
    """Petite interprétation sous un graphique."""
    st.markdown(f'<div class="lecture">💡 {texte}</div>', unsafe_allow_html=True)


def en_pourcentage(serie):
    """Les fichiers eda_taux_*.csv du notebook sont DÉJÀ en pourcentage ; on ne multiplie par 100 que si ce sont des proportions."""
    serie = pd.to_numeric(serie, errors="coerce")
    return serie * 100 if serie.max() <= 1.0 else serie


def ajouter_variables(clients_bruts):
    """Mêmes transformations ligne par ligne que le notebook (sections 3.1 et 3.3)."""
    c = clients_bruts.copy()
    c["jamais_contacte"] = (c["pdays"] == -1).astype(int)
    c.loc[c["pdays"] == -1, "pdays"] = 0
    c["solde_negatif"] = (c["balance"] < 0).astype(int)
    c["nb_prets"] = (c["housing"] == "yes").astype(int) + (c["loan"] == "yes").astype(int)
    c["groupe_age"] = pd.cut(c["age"], bins=[0, 25, 35, 45, 60, 120],
                             labels=["18-25", "26-35", "36-45", "46-60", "60+"]).astype(str)
    return c[colonnes_modele]


def scores_bruts(clients_bruts, nom_choisi):
    return MODELES[nom_choisi]["pipeline"].predict_proba(ajouter_variables(clients_bruts))[:, 1]


def taux_estime(score, nom_choisi):
    """Taux de souscription estimé = score calibré (calibrateur isotonique appris sur l'apprentissage)."""
    cal = MODELES[nom_choisi]["calibrateur"]
    if cal is not None:
        return np.asarray(cal.predict(np.atleast_1d(score)), dtype=float)
    table = lire_csv("calibration.csv")                     # secours : interpolation de la table de calibration
    if table is None or table.shape[1] < 2:
        return np.full(np.atleast_1d(score).shape, np.nan)
    table = table.sort_values(table.columns[0])
    return np.interp(np.atleast_1d(score), table.iloc[:, 0], table.iloc[:, 1])


def predire(clients_bruts, nom_choisi, seuil=None):
    m = MODELES[nom_choisi]
    seuil = m["seuil"] if seuil is None else seuil
    score = scores_bruts(clients_bruts, nom_choisi)
    decision = np.where(score >= seuil, "À appeler", "Ne pas appeler")
    return score, decision, taux_estime(score, nom_choisi)


def borne(var, idx):
    try:
        return int(bornes[var][idx])
    except Exception:
        defaults = {"age": (18, 95, 39), "balance": (-8000, 100000, 450), "day": (1, 31, 16),
                    "campaign": (1, 50, 2), "pdays": (0, 900, 0), "previous": (0, 50, 0)}
        return defaults.get(var, (0, 100, 1))[idx]


def valider_fichier_lot(clients):
    """Contrôles du CSV importé. Renvoie (clients_propres, erreurs, avertissements)."""
    erreurs, avertissements = [], []
    clients = clients.copy()
    clients.columns = [str(c).strip() for c in clients.columns]
    manquantes = [c for c in COLONNES_BRUTES if c not in clients.columns]
    if manquantes:
        erreurs.append("Colonnes manquantes : " + ", ".join(f"`{c}`" for c in manquantes)
                       + ". Colonnes attendues : " + ", ".join(COLONNES_BRUTES) + ".")
        return clients, erreurs, avertissements
    if "duration" in clients.columns:
        avertissements.append("La colonne `duration` est ignorée (elle n'est connue qu'après l'appel).")
    for c in COLONNES_NUM:
        clients[c] = pd.to_numeric(clients[c], errors="coerce")
    for c in COLONNES_CAT:
        clients[c] = clients[c].astype("string").str.strip()
    vides = clients[COLONNES_BRUTES].isna()
    if vides.any().any():
        detail = ", ".join(f"`{c}` ({int(n)})" for c, n in vides.sum().items() if n > 0)
        lignes = (vides.any(axis=1)[vides.any(axis=1)].index[:10] + 2).tolist()
        erreurs.append(f"Valeurs manquantes ou non numériques dans : {detail}. Premières lignes concernées : {lignes}.")
    if not erreurs:
        for c in COLONNES_CAT:
            inconnues = sorted(set(clients[c].dropna()) - set(modalites.get(c, [])))
            if inconnues:
                avertissements.append(f"`{c}` contient des modalités absentes de l'entraînement ({', '.join(inconnues[:5])}) : "
                                      "elles sont traitées comme « inconnues » par le modèle.")
        if (clients["age"] < 18).any():
            avertissements.append("Certains âges sont inférieurs à 18 ans (hors du domaine d'entraînement).")
        if ((clients["pdays"] == -1) & (clients["poutcome"] != "unknown")).any():
            avertissements.append("Profils incohérents : `pdays = -1` (jamais contacté) avec un `poutcome` autre que « unknown ».")
        clients[COLONNES_NUM] = clients[COLONNES_NUM].astype(float)
        for c in COLONNES_CAT:                       # type « object » classique pour le Pipeline scikit-learn
            clients[c] = clients[c].astype(object)
    return clients, erreurs, avertissements


def vrai_y(clients):
    """Renvoie la colonne y en 0/1 si elle existe (fichier du jeu de test), sinon None."""
    if "y" not in clients.columns:
        return None
    y = clients["y"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0})
    return y.values.astype(float) if y.notna().all() else None


@st.cache_data(show_spinner=False)
def reference_test(cle_modele):
    """Score les clients du jeu de test avec le modèle choisi : sert de référence pour situer un client dans la liste d'appels."""
    chemin = BASE_DIR / FICHIER_TEST
    if not chemin.exists():
        return None
    ref = pd.read_csv(chemin)
    ref_ok, erreurs, _ = valider_fichier_lot(ref)
    if erreurs:
        return None
    y = vrai_y(ref)
    s = scores_bruts(ref_ok[COLONNES_BRUTES], cle_modele)
    ordre = np.argsort(-s)
    return {"scores": s, "y": y, "scores_tries": s[ordre],
            "gain": (np.cumsum(y[ordre]) / y.sum()) if (y is not None and y.sum() > 0) else None}


@st.cache_data(show_spinner=False)
def table_seuils(cle_modele):
    """Précision / rappel / F1 / nombre d'appels pour chaque seuil, calculés sur le jeu de test pour le modèle choisi.
    Secours : fichier courbe_seuils.csv du notebook (modèle principal uniquement)."""
    ref = reference_test(cle_modele)
    if ref is not None and ref["y"] is not None:
        s, y = ref["scores"], ref["y"]
        lignes = []
        for t in np.round(np.arange(0.05, 0.951, 0.01), 2):
            m = s >= t
            appeles = int(m.sum())
            trouves = int(y[m].sum())
            prec = trouves / appeles if appeles else 0.0
            rap = trouves / y.sum() if y.sum() else 0.0
            f1 = 2 * prec * rap / (prec + rap) if prec + rap else 0.0
            lignes.append({"seuil": float(t), "appeles": appeles, "trouves": trouves,
                           "precision": prec, "rappel": rap, "f1": f1})
        return pd.DataFrame(lignes), len(s), int(y.sum())
    if cle_modele == NOM_PRINCIPAL:
        c = lire_csv("courbe_seuils.csv")
        if c is not None and {"seuil", "appeles", "trouves"}.issubset(c.columns):
            return c, n_test, n_test_pos
    return None


def avec_profit(table, n, gain, cout):
    t = table.copy()
    t["profit"] = (t["trouves"] * gain - t["appeles"] * cout) / n
    return t


def seuil_le_plus_rentable(nom_choisi, gain, cout):
    res = table_seuils(nom_choisi)
    if res is None:
        return seuil_rentable_nb
    t = avec_profit(res[0], res[1], gain, cout)
    return float(t.loc[int(t["profit"].idxmax()), "seuil"])



def barres_groupees(df, colonnes, titre, ylabel, taille=(5.2, 3.3), ymax=None):
    """Barres groupées : une série par colonne, un groupe par ligne du tableau (1re colonne = nom)."""
    import textwrap
    tmp = df.set_index(df.columns[0])[colonnes].astype(float)
    tmp.index = [textwrap.fill(str(i), 14) for i in tmp.index]
    fig, ax = plt.subplots(figsize=taille)
    tmp.plot(kind="bar", ax=ax, rot=0, color=[ACCENT, SUCCESS, WARNING, ACCENT_LIGHT, MUTED][:len(colonnes)],
             width=0.78, edgecolor="white")
    for conteneur in ax.containers:
        ax.bar_label(conteneur, fmt="%.2f", fontsize=6.5, padding=1)
    style_axes(ax, titre, None, ylabel)
    ax.legend(frameon=False, fontsize=7.5)
    plt.setp(ax.get_xticklabels(), fontsize=7.5)
    ax.set_ylim(0, (ymax if ymax else float(tmp.values.max()) * 1.18))
    montrer(fig)
    return tmp


@st.cache_data(show_spinner=False)
def courbes_calibration(cle_modele, n_groupes=10):
    """Courbe de calibration avant / après calibrage isotonique, calculée sur le jeu de test pour le modèle choisi."""
    ref = reference_test(cle_modele)
    cal = MODELES[cle_modele]["calibrateur"]
    if ref is None or ref["y"] is None or cal is None:
        return None
    s, y = ref["scores"], ref["y"]
    p = np.asarray(cal.predict(s), dtype=float)
    groupes = pd.qcut(pd.Series(s).rank(method="first"), n_groupes, labels=False)
    d = pd.DataFrame({"s": s, "p": p, "y": y, "g": groupes}).groupby("g").mean()
    return {"brut": (d["s"].values, d["y"].values), "calibre": (d["p"].values, d["y"].values),
            "brier_brut": float(np.mean((s - y) ** 2)), "brier_calibre": float(np.mean((p - y) ** 2))}


# ---- effets locaux : « que se passe-t-il si cette variable changeait ? » ----

def variables_modifiables(client, nom_choisi):
    jamais = client["pdays"] == -1
    liste = [v for v in COLONNES_BRUTES if v not in ("pdays", "previous", "poutcome")]
    if not jamais:
        liste += ["pdays", "previous", "poutcome"]
    if MODELES[nom_choisi]["sans_calendrier"]:
        liste = [v for v in liste if v not in ("month", "day")]
    return liste


def valeurs_possibles(var):
    return GRILLES_NUM[var] if var in GRILLES_NUM else list(modalites[var])


@st.cache_data(show_spinner=False)
def _scores_si(items, var, valeurs, nom_choisi):
    base = dict(items)
    lignes = []
    for val in valeurs:
        r = dict(base)
        r[var] = val
        lignes.append(r)
    return scores_bruts(pd.DataFrame(lignes)[COLONNES_BRUTES], nom_choisi)


def scores_si_variable_change(client, var, nom_choisi):
    return _scores_si(tuple(sorted(client.items())), var, tuple(valeurs_possibles(var)), nom_choisi)


@st.cache_data(show_spinner=False)
def _effets(items, score, nom_choisi):
    client = dict(items)
    resultats = []
    for var in variables_modifiables(client, nom_choisi):
        s = scores_si_variable_change(client, var, nom_choisi)
        valeur = client[var]
        libelle = f"{NOMS[var]} = {valeur}" if not isinstance(valeur, float) else f"{NOMS[var]} = {valeur:g}"
        resultats.append({"variable": var, "libelle": libelle, "effet": score - float(np.mean(s)),
                          "min": float(np.min(s)), "max": float(np.max(s))})
    return pd.DataFrame(resultats)


def effets_locaux(client, score, nom_choisi):
    """Écart entre le score du client et le score moyen obtenu en changeant UNE variable à la fois (les autres restent fixes)."""
    return _effets(tuple(sorted(client.items())), score, nom_choisi)


# ---- graphiques de la page Prédiction ----

def graphique_jauge(score, seuil, titre):
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    angle = lambda s: 180 - 180 * s
    ax.add_patch(Wedge((0, 0), 1.0, angle(seuil), 180, width=0.30, color="#F4D9A8"))
    ax.add_patch(Wedge((0, 0), 1.0, 0, angle(seuil), width=0.30, color="#A7DCD2"))
    a = np.deg2rad(angle(score))
    ax.plot([0, 0.84 * np.cos(a)], [0, 0.84 * np.sin(a)], color=PRIMARY, linewidth=3, solid_capstyle="round")
    ax.add_patch(plt.Circle((0, 0), 0.06, color=PRIMARY))
    t = np.deg2rad(angle(seuil))
    ax.plot([0.68 * np.cos(t), 1.07 * np.cos(t)], [0.68 * np.sin(t), 1.07 * np.sin(t)], color=DANGER, linewidth=2, linestyle="--")
    ax.text(1.07 * np.cos(t), 1.12 * np.sin(t), f"seuil {seuil:.2f}", color=DANGER, ha="center", fontsize=8)
    ax.text(0, -0.28, f"{score * 100:.0f}", ha="center", fontsize=24, fontweight="bold", color=PRIMARY)
    ax.text(0, -0.52, "indice de score (0-100)", ha="center", fontsize=8, color=MUTED)
    ax.text(-1.0, -0.08, "0", ha="center", fontsize=8, color=MUTED)
    ax.text(1.0, -0.08, "100", ha="center", fontsize=8, color=MUTED)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.65, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(titre, color=PRIMARY, fontweight="700", fontsize=9.5)
    return fig


def graphique_distribution(ref, score, seuil):
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    bins = np.linspace(0, 1, 41)
    if ref["y"] is not None:
        ax.hist(ref["scores"][ref["y"] == 0], bins=bins, alpha=0.75, color=ACCENT_LIGHT, label="ont refusé")
        ax.hist(ref["scores"][ref["y"] == 1], bins=bins, alpha=0.75, color=WARNING, label="ont souscrit")
    else:
        ax.hist(ref["scores"], bins=bins, alpha=0.85, color=ACCENT_LIGHT, label="clients de référence")
    ax.axvline(seuil, color=DANGER, linestyle="--", linewidth=1.6, label=f"seuil ({seuil:.2f})")
    ax.axvline(score, color=PRIMARY, linewidth=2.6, label="ce client")
    style_axes(ax, f"Où se situe ce client parmi {format_nombre(len(ref['scores']))} clients réels ?", "Score du modèle", "Nombre de clients")
    ax.legend(frameon=False, fontsize=7.5)
    return fig


def graphique_gains_client(ref, score, seuil):
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    n = len(ref["scores_tries"])
    x = np.arange(1, n + 1) / n * 100
    ax.plot(x, ref["gain"] * 100, color=ACCENT, linewidth=2.3, label="avec le modèle")
    ax.plot([0, 100], [0, 100], "--", color=MUTED, label="au hasard")
    ax.fill_between(x, ref["gain"] * 100, x, color=ACCENT, alpha=0.10)
    rang = (ref["scores_tries"] >= score).mean() * 100          # % de clients mieux ou aussi bien classés
    i = int(np.clip(np.searchsorted(-ref["scores_tries"], -score), 0, n - 1))
    ax.scatter([rang], [ref["gain"][i] * 100], s=90, color=DANGER, zorder=5, label="ce client")
    ax.annotate(f"top {rang:.0f} %", (rang, ref["gain"][i] * 100), textcoords="offset points", xytext=(10, -14),
                color=DANGER, fontsize=8.5, fontweight="bold")
    rang_seuil = (ref["scores_tries"] >= seuil).mean() * 100
    ax.axvline(rang_seuil, color=PRIMARY, linestyle=":", linewidth=1.2)
    ax.text(min(rang_seuil + 1, 55), 4, f"seuil : {rang_seuil:.0f} % appelés", fontsize=7.5, color=PRIMARY)
    style_axes(ax, "Position du client dans la liste d'appels", "% de clients appelés (du mieux classé au moins bien)",
               "% des souscripteurs trouvés")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    return fig


def graphique_effets(effets):
    top = effets.reindex(effets["effet"].abs().sort_values(ascending=False).index).head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    couleurs = [SUCCESS if v >= 0 else DANGER for v in top["effet"]]
    ax.barh(top["libelle"], top["effet"] * 100, color=couleurs)
    ax.axvline(0, color=PRIMARY, linewidth=1)
    for y_, v in enumerate(top["effet"]):
        ax.text(v * 100 + (0.6 if v >= 0 else -0.6), y_, f"{v * 100:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7.5, color=PRIMARY)
    style_axes(ax, "Ce qui tire le score vers le haut (vert) ou le bas (rouge)", "Points d'indice vs moyenne des autres valeurs",
               None, grille="x")
    ax.margins(x=0.18)
    return fig


def graphique_comparaison_modeles(lignes):
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    noms = [l["nom"] for l in lignes]
    x = np.arange(len(noms))
    ax.bar(x - 0.18, [l["score"] * 100 for l in lignes], 0.36, color=ACCENT, label="indice de score")
    ax.bar(x + 0.18, [l["taux"] * 100 for l in lignes], 0.36, color=WARNING, label="taux estimé (%)")
    for i, l in enumerate(lignes):
        ax.hlines(l["seuil"] * 100, i - 0.4, i + 0.4, color=DANGER, linestyle="--", linewidth=1.5)
        ax.text(i, l["seuil"] * 100 + 2, f"seuil {l['seuil'] * 100:.0f}", fontsize=7.5, color=DANGER, ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels(noms, fontsize=8.5)
    ax.set_ylim(0, max(100 * max(max(l["score"], l["seuil"], l["taux"]) for l in lignes) * 1.45, 15))
    style_axes(ax, "Le même client avec les deux modèles", None, "Valeur (0-100)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
    ax.margins(x=0.25)
    return fig


def graphique_rentabilite(taux_est, gain, cout):
    seuil_rentab = cout / gain if gain > 0 else 1.0
    fig, ax = plt.subplots(figsize=(4.8, 2.4))
    ax.barh(["Taux estimé\npour ce client", "Taux minimum\npour rentabiliser"],
            [taux_est * 100, seuil_rentab * 100],
            color=[SUCCESS if taux_est >= seuil_rentab else DANGER, MUTED])
    for y_, v in enumerate([taux_est * 100, seuil_rentab * 100]):
        ax.text(v + 0.8, y_, f"{v:.1f} %", va="center", fontsize=8.5, color=PRIMARY, fontweight="bold")
    style_axes(ax, "Rentabilité de l'appel", "%", None, grille="x")
    ax.margins(x=0.2)
    return fig


def graphique_sensibilite(client, var, score, seuil, nom_choisi):
    valeurs = valeurs_possibles(var)
    s = scores_si_variable_change(client, var, nom_choisi)
    fig, ax = plt.subplots(figsize=(5.8, 3.1))
    if var in GRILLES_NUM:
        ax.plot(valeurs, s * 100, color=ACCENT, linewidth=2.3, marker="o", markersize=3)
        ax.scatter([client[var]], [score * 100], s=100, color=DANGER, zorder=5, label="valeur actuelle")
    else:
        couleurs = [DANGER if str(v) == str(client[var]) else ACCENT_LIGHT for v in valeurs]
        ax.bar([str(v) for v in valeurs], s * 100, color=couleurs)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.axhline(seuil * 100, color=DANGER, linestyle="--", linewidth=1.3, label=f"seuil ({seuil * 100:.0f})")
    style_axes(ax, f"Score selon « {NOMS[var]} » (autres variables inchangées)", NOMS[var], "Indice de score (0-100)")
    ax.legend(frameon=False, fontsize=7.5)
    return fig, s


# ------------------------------------------------------------
# 5. ATELIER D'HYPERPARAMETRES (réentraînement facultatif)
# ------------------------------------------------------------

def parametres_notebook():
    """Hyperparamètres du modèle enregistré, utilisés comme valeurs de départ des curseurs."""
    defauts = {"learning_rate": 0.1, "max_iter": 200, "max_depth": 6, "min_samples_leaf": 50,
               "max_leaf_nodes": 31, "l2_regularization": 0.0, "class_weight": "balanced"}
    try:
        p = paquet["pipeline"].named_steps["modele"].get_params()
        for k in defauts:
            if k in p and p[k] is not None:
                defauts[k] = p[k]
        return defauts, hasattr(paquet["pipeline"].named_steps["modele"], "max_iter")
    except Exception:
        return defauts, False


@st.cache_data(show_spinner=False)
def charger_donnees_completes():
    chemin = BASE_DIR / FICHIER_COMPLET
    if not chemin.exists():
        return None
    try:
        df = pd.read_csv(chemin, sep=";")
        if "y" not in df.columns:
            df = pd.read_csv(chemin)
        return df if {"y"}.issubset(df.columns) else None
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def entrainer_atelier(params):
    """Réentraîne le Pipeline avec d'autres hyperparamètres, sur les clients qui ne sont PAS dans le jeu de test,
    puis évalue sur le même jeu de test que le modèle principal (comparaison équitable)."""
    from sklearn.base import clone
    from sklearn.metrics import average_precision_score, precision_recall_curve

    complet = charger_donnees_completes()
    if complet is None:
        return {"erreur": f"Fichier `{FICHIER_COMPLET}` absent : ajoutez-le au dépôt pour activer l'atelier."}
    test = lire_csv(FICHIER_TEST)
    if test is None or "y" not in test.columns:
        return {"erreur": f"Fichier `{FICHIER_TEST}` (avec la colonne y) absent."}
    manque = [c for c in COLONNES_BRUTES if c not in complet.columns]
    if manque:
        return {"erreur": "Colonnes absentes de bank-full.csv : " + ", ".join(manque)}

    # apprentissage = tous les clients sauf ceux du jeu de test (retrouvés par leurs valeurs)
    cles = test[COLONNES_BRUTES].drop_duplicates()
    fusion = complet.merge(cles, on=COLONNES_BRUTES, how="left", indicator=True)
    train = complet[(fusion["_merge"] == "left_only").values]
    if len(train) < 0.5 * len(complet):
        return {"erreur": "Impossible de séparer apprentissage et test (les lignes du jeu de test ne correspondent pas à bank-full.csv)."}
    y_tr = (train["y"].astype(str).str.strip().str.lower() == "yes").astype(int)
    y_te = vrai_y(test)
    if y_te is None:
        return {"erreur": "La colonne y du jeu de test est illisible."}

    lr, n_iter, prof, feuille, noeuds, l2, poids = params
    pipe = clone(paquet["pipeline"])
    try:
        pipe.set_params(**{"modele__learning_rate": lr, "modele__max_iter": n_iter, "modele__max_depth": prof,
                           "modele__min_samples_leaf": feuille, "modele__max_leaf_nodes": noeuds,
                           "modele__l2_regularization": l2,
                           "modele__class_weight": "balanced" if poids else None})
        t0 = time.time()
        pipe.fit(ajouter_variables(train[COLONNES_BRUTES]), y_tr)
        duree = time.time() - t0
        s_new = pipe.predict_proba(ajouter_variables(test[COLONNES_BRUTES]))[:, 1]
    except Exception as e:
        return {"erreur": f"Échec de l'entraînement : {type(e).__name__}: {e}"}

    ref = reference_test(NOM_PRINCIPAL)
    s_ref = ref["scores"]
    k = int((s_ref >= seuil_f1).sum())               # nombre de clients appelés par le modèle principal

    def top_k(s):
        idx = np.argsort(-s)[:k]
        vp = y_te[idx].sum()
        return vp / k, vp / y_te.sum()

    p_new, r_new = top_k(s_new)
    p_ref, r_ref = top_k(s_ref)
    pr_new = precision_recall_curve(y_te, s_new)
    pr_ref = precision_recall_curve(y_te, s_ref)

    def gains(s):
        o = np.argsort(-s)
        return np.cumsum(y_te[o]) / y_te.sum()

    return {"erreur": None, "n_train": len(train), "duree": duree, "k": k,
            "ap_new": float(average_precision_score(y_te, s_new)), "ap_ref": float(average_precision_score(y_te, s_ref)),
            "prec_new": float(p_new), "rec_new": float(r_new), "prec_ref": float(p_ref), "rec_ref": float(r_ref),
            "pr_new": (pr_new[1], pr_new[0]), "pr_ref": (pr_ref[1], pr_ref[0]),
            "gain_new": gains(s_new), "gain_ref": gains(s_ref), "taux_base": float(y_te.mean())}


# ------------------------------------------------------------
# 6. BARRE LATERALE : REGLAGES MANUELS
# ------------------------------------------------------------

DEFAUTS_ATELIER, ATELIER_POSSIBLE = parametres_notebook()
CLES_ATELIER = {"h_lr": DEFAUTS_ATELIER["learning_rate"], "h_iter": int(DEFAUTS_ATELIER["max_iter"]),
                "h_prof": int(DEFAUTS_ATELIER["max_depth"]), "h_feuille": int(DEFAUTS_ATELIER["min_samples_leaf"]),
                "h_noeuds": int(DEFAUTS_ATELIER["max_leaf_nodes"]), "h_l2": float(DEFAUTS_ATELIER["l2_regularization"]),
                "h_poids": DEFAUTS_ATELIER["class_weight"] == "balanced"}


def reinitialiser_atelier():
    for cle, val in CLES_ATELIER.items():
        st.session_state[cle] = val


with st.sidebar:
    st.markdown("## 🏦 Bank Marketing")
    st.caption("Aide à la décision pour campagnes de dépôts à terme")

    st.markdown("### ⚙️ Réglages")
    nom_choisi = st.selectbox("Modèle utilisé", list(MODELES.keys()),
                              help="La variante sans mois ni jour est recommandée pour une campagne future.")
    idx_modele = list(MODELES.keys()).index(nom_choisi)
    sans_cal = MODELES[nom_choisi]["sans_calendrier"]
    seuil_defaut = MODELES[nom_choisi]["seuil"]

    gain_c = st.number_input("Gain d'un dépôt", min_value=0.0, value=gain_defaut, step=1.0, key="gain_global",
                             help="Unité libre (euros, points...). Hypothèse du notebook : 10.")
    cout_c = st.number_input("Coût d'un appel", min_value=0.0, value=cout_defaut, step=0.5, key="cout_global",
                             help="Même unité que le gain. Hypothèse du notebook : 1.")

    mode_seuil = st.radio("Seuil de décision", ["Seuil F1 (notebook)", "Seuil le plus rentable", "Manuel"],
                          help="F1 : meilleur compromis précision/rappel. Rentable : maximise le profit avec le gain et le coût ci-dessus.")
    if mode_seuil == "Seuil F1 (notebook)":
        seuil = seuil_defaut
    elif mode_seuil == "Seuil le plus rentable":
        seuil = seuil_le_plus_rentable(nom_choisi, gain_c, cout_c)
    else:
        seuil = st.slider("Seuil manuel", 0.05, 0.95, float(np.clip(seuil_defaut, 0.05, 0.95)), 0.01,
                          key=f"seuil_manuel_{idx_modele}",
                          help="Plus le seuil est haut, moins on appelle de clients (précision en hausse, rappel en baisse).")
    st.metric("Seuil appliqué", fr(seuil, 2))

    pourcent_taille = st.slider("Taille des graphiques (%)", 40, 120, 70, 5,
                                help="Réduit ou agrandit tous les graphiques.")
    ECHELLE = pourcent_taille / 100

    st.divider()
    with st.expander("🧪 Hyperparamètres (atelier)", expanded=False):
        if not ATELIER_POSSIBLE:
            st.caption("Cet atelier fonctionne avec un modèle Gradient Boosting (HistGradientBoosting).")
        else:
            st.caption("Réentraîne le modèle avec d'autres réglages (onglet « Atelier »). "
                       f"Nécessite `{FICHIER_COMPLET}` et `{FICHIER_TEST}`.")
            h_lr = st.slider("Taux d'apprentissage (learning_rate)", 0.01, 0.50, float(CLES_ATELIER["h_lr"]), 0.01, key="h_lr")
            h_iter = st.slider("Nombre d'arbres (max_iter)", 50, 600, int(CLES_ATELIER["h_iter"]), 50, key="h_iter")
            h_prof = st.slider("Profondeur max (max_depth)", 2, 12, int(CLES_ATELIER["h_prof"]), 1, key="h_prof")
            h_feuille = st.slider("Taille min. d'une feuille (min_samples_leaf)", 5, 200, int(CLES_ATELIER["h_feuille"]), 5, key="h_feuille")
            h_noeuds = st.slider("Feuilles max. par arbre (max_leaf_nodes)", 8, 63, int(CLES_ATELIER["h_noeuds"]), 1, key="h_noeuds")
            h_l2 = st.slider("Régularisation L2 (l2_regularization)", 0.0, 10.0, float(CLES_ATELIER["h_l2"]), 0.5, key="h_l2")
            h_poids = st.checkbox("Pondérer les classes (class_weight = balanced)", value=bool(CLES_ATELIER["h_poids"]), key="h_poids")
            b1, b2 = st.columns(2)
            lancer = b1.button("🚀 Entraîner", **STRETCH)
            b2.button("↩️ Notebook", on_click=reinitialiser_atelier, **STRETCH)
            if lancer:
                st.session_state["atelier_params"] = (float(h_lr), int(h_iter), int(h_prof), int(h_feuille),
                                                      int(h_noeuds), float(h_l2), bool(h_poids))

    with st.expander("ℹ️ Données du modèle"):
        st.write(f"**Modèle** · {nom_modele}")
        st.write("**Apprentissage** · 36 168 clients (80 %)")
        st.write(f"**Test** · {format_nombre(n_test)} clients (20 %)")
        st.caption("Toutes les performances viennent du jeu de test, jamais vu pendant l'entraînement. "
                   "Le score brut classe les clients ; ce n'est pas une probabilité.")
        for k, v in versions.items():
            st.caption(f"{k}: {v}")
    st.caption("Projet académique · ISG Bizerte · 2026-2027")

# ------------------------------------------------------------
# 7. EN-TETE ET ONGLETS
# ------------------------------------------------------------

st.markdown('<p class="main-title">Bank Marketing Analytics</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Explorer les données, comparer les modèles, régler le seuil '
            'et prioriser les clients à contacter.</p>', unsafe_allow_html=True)

onglets = st.tabs(["🏠 Vue d'ensemble", "🔎 Exploration", "🧠 Performance", "⚖️ Seuil & profit",
                   "🎯 Prédiction", "🧪 Atelier", "📘 Méthode & limites"])

# ============================================================
# ONGLET 1 : VUE D'ENSEMBLE
# ============================================================
with onglets[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients", "45 211")
    c2.metric("Taux de souscription", "11,7 %")
    c3.metric("Modèle retenu", str(nom_modele))
    comparaison = lire_csv("comparaison_modeles_test.csv")
    pr_auc_txt = "n.d."
    if comparaison is not None and "PR-AUC" in comparaison.columns:
        ligne = comparaison[comparaison.iloc[:, 0].astype(str).str.contains(str(nom_modele), regex=False)]
        if not ligne.empty:
            pr_auc_txt = f"{float(ligne['PR-AUC'].iloc[0]):.3f}"
    c4.metric("PR-AUC (test)", pr_auc_txt, help="Un classement au hasard donne 0,117.")

    st.markdown('<div class="callout"><b>Objectif :</b> seulement 11,7 % des clients appelés souscrivent. '
                "Le modèle donne un <b>score</b> à partir des informations connues <b>avant</b> l'appel, pour prioriser les clients "
                "et réduire les appels inutiles. <code>duration</code> (durée de l'appel) est exclue : elle n'est connue qu'après.</div>",
                unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    with g1:
        gains = lire_csv("courbe_gains.csv")
        if gains is not None and gains.shape[1] >= 2:
            fig, ax = plt.subplots(figsize=(5.2, 3.3))
            x, y = gains.iloc[:, 0] * 100, gains.iloc[:, 1] * 100
            ax.plot(x, y, color=ACCENT, linewidth=2.3, label="avec le modèle")
            ax.plot([0, 100], [0, 100], "--", color=MUTED, label="au hasard")
            ax.fill_between(x, y, x, alpha=0.12, color=ACCENT)
            style_axes(ax, "Courbe de gains", "% de clients appelés", "% des souscripteurs trouvés")
            ax.legend(frameon=False)
            montrer(fig)
            r20 = float(np.interp(20, x, y))
            lecture(f"En appelant seulement les <b>20 %</b> de clients les mieux classés, on retrouve environ <b>{r20:.0f} %</b> "
                    "des souscripteurs (20 % avec un tirage au hasard).")
    with g2:
        if comparaison is not None and "PR-AUC" in comparaison.columns:
            vrais = comparaison[~comparaison.iloc[:, 0].astype(str).str.contains("Toujours")]
            fig, ax = plt.subplots(figsize=(5.2, 3.3))
            noms_m = vrais.iloc[:, 0].astype(str)
            valeurs_m = vrais["PR-AUC"].astype(float)
            ax.bar(noms_m, valeurs_m, color=[ACCENT if str(nom_modele) in n else ACCENT_LIGHT for n in noms_m], edgecolor="white")
            ax.axhline(TAUX_BASE / 100, color=DANGER, linestyle="--", label="hasard (0,117)")
            for i_, v_ in enumerate(valeurs_m):
                ax.text(i_, v_ + 0.008, fr(v_, 3), ha="center", fontsize=8, color=PRIMARY)
            style_axes(ax, "PR-AUC des modèles (jeu de test)", None, "PR-AUC")
            ax.legend(frameon=False, fontsize=8)
            plt.setp(ax.get_xticklabels(), fontsize=7.5)
            montrer(fig)
            meilleur_m = noms_m.iloc[int(np.argmax(valeurs_m.values))]
            lecture(f"Le PR-AUC mesure la qualité du classement quand les « yes » sont rares. Meilleur modèle : <b>{meilleur_m}</b> "
                    f"({fr(valeurs_m.max(), 3)}, soit environ {valeurs_m.max() / (TAUX_BASE / 100):.1f} fois le hasard).")
        else:
            st.info("Fichier `comparaison_modeles_test.csv` non trouvé.")
    if comparaison is not None:
        with st.expander("Tableau de comparaison des modèles"):
            st.dataframe(comparaison.round(3), hide_index=True, **STRETCH)

# ============================================================
# ONGLET 2 : EXPLORATION
# ============================================================
with onglets[1]:
    tab_age, tab_mois, tab_cramer = st.tabs(["Taux par âge", "Taux par mois", "Liens (V de Cramér)"])

    def graphique_taux(donnees, couleur, titre, xlabel):
        xcol = donnees.columns[0]
        ycol = "taux_pct" if "taux_pct" in donnees.columns else ("taux" if "taux" in donnees.columns else donnees.columns[1])
        valeurs = en_pourcentage(donnees[ycol]).reset_index(drop=True)
        etiquettes = donnees[xcol].astype(str).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(6.4, 3.3))
        ax.bar(etiquettes, valeurs, color=couleur, edgecolor="white")
        ax.axhline(TAUX_BASE, color=DANGER, linestyle="--", linewidth=1.4, label="moyenne (11,7 %)")
        style_axes(ax, titre, xlabel, "Taux (%)")
        ax.legend(frameon=False, fontsize=8)
        montrer(fig)
        return etiquettes, valeurs

    with tab_age:
        par_age = lire_csv("eda_taux_age.csv")
        if par_age is not None and not par_age.empty:
            et, va = graphique_taux(par_age, ACCENT, "Taux de souscription par groupe d'âge", "Groupe d'âge")
            lecture(f"Plus fort taux : <b>{et[int(va.idxmax())]}</b> ({va.max():.0f} %) ; plus faible : <b>{et[int(va.idxmin())]}</b> "
                    f"({va.min():.0f} %). La relation est en U : jeunes et seniors souscrivent plus. "
                    "Cela guide le ciblage, sans exclure automatiquement les autres tranches.")
        else:
            st.info("`eda_taux_age.csv` introuvable.")

    with tab_mois:
        par_mois = lire_csv("eda_taux_mois.csv")
        if par_mois is not None and not par_mois.empty:
            et, va = graphique_taux(par_mois, ACCENT_LIGHT, "Taux de souscription par mois de contact", "Mois")
            lecture(f"Taux le plus élevé : <b>{et[int(va.idxmax())]}</b> ({va.max():.0f} %) ; le plus bas : <b>{et[int(va.idxmin())]}</b> "
                    f"({va.min():.0f} %). Le mois reflète en partie l'organisation des campagnes (certains mois ont très peu de contacts, "
                    "donc des taux peu fiables).")
        else:
            st.info("`eda_taux_mois.csv` introuvable.")

    with tab_cramer:
        cramer = lire_csv("eda_cramer.csv")
        if cramer is not None and not cramer.empty:
            num = cramer.select_dtypes(include=np.number).columns.tolist()
            if num:
                top = cramer.sort_values(num[0]).tail(10)
                fig, ax = plt.subplots(figsize=(6.0, 3.4))
                ax.barh(top[cramer.columns[0]].astype(str), top[num[0]], color=ACCENT)
                style_axes(ax, "Intensité du lien avec la souscription (V de Cramér)", None, None, grille="x")
                montrer(fig)
                meilleur_v = top.iloc[-1]
                lecture(f"La variable la plus liée à la souscription est <b>{meilleur_v[cramer.columns[0]]}</b> "
                        f"(V = {fr(float(meilleur_v[num[0]]), 2)}). 0 = aucun lien, 1 = lien parfait ; un lien n'est pas une causalité.")
        else:
            st.info("`eda_cramer.csv` introuvable.")

# ============================================================
# ONGLET 3 : PERFORMANCE
# ============================================================
with onglets[2]:
    tab1, tab2, tab3, tab4 = st.tabs(["Comparaison", "Importance", "Déciles de score", "Intervalles de confiance"])

    with tab1:
        test_df = lire_csv("comparaison_modeles_test.csv")
        cv_df = lire_csv("comparaison_validation_croisee.csv")
        var_df = lire_csv("comparaison_variante.csv")
        reg = lire_csv("reglage_hyperparametres.csv")

        g1, g2 = st.columns(2)
        with g1:
            if test_df is not None:
                vrais = test_df[~test_df.iloc[:, 0].astype(str).str.contains("Toujours")]
                cols = [c for c in ["Précision", "Rappel", "F1"] if c in vrais.columns]
                if cols:
                    barres_groupees(vrais, cols, "Précision, rappel et F1 au seuil 0,5 (test)", "Valeur", ymax=1.0)
                    i_f1 = vrais["F1"].astype(float).idxmax() if "F1" in vrais.columns else None
                    lecture("Au seuil 0,5, ces modèles pondérés par classe appellent beaucoup de clients : bon rappel, précision modeste."
                            + (f" Meilleur F1 : <b>{vrais.loc[i_f1, vrais.columns[0]]}</b>." if i_f1 is not None else "")
                            + " Le seuil final du projet est ajusté ensuite (onglet Seuil & profit).")
                with st.expander("Tableau : résultats sur le jeu de test"):
                    st.dataframe(test_df.round(3), hide_index=True, **STRETCH)
        with g2:
            if cv_df is not None:
                if {"Données", "Modèle", "PR-AUC"}.issubset(cv_df.columns):
                    piv = cv_df.pivot(index="Modèle", columns="Données", values="PR-AUC").reset_index()
                    barres_groupees(piv, [c for c in piv.columns if c != "Modèle"],
                                    "PR-AUC en validation croisée (apprentissage)", "PR-AUC")
                    lecture("Mesuré sur l'apprentissage par validation croisée : plus stable qu'un seul test. "
                            "Garder toutes les variables est au moins aussi bon que d'en sélectionner.")
                else:
                    num_cv = cv_df.select_dtypes(include=np.number).columns.tolist()[:3]
                    if num_cv:
                        barres_groupees(cv_df, num_cv, "Validation croisée (apprentissage)", "Valeur")
                with st.expander("Tableau : validation croisée"):
                    st.dataframe(cv_df.round(3), hide_index=True, **STRETCH)

        if var_df is not None:
            st.markdown("**Modèle principal et variante sans mois ni jour**")
            cols_v = [c for c in ["PR-AUC (validation croisée)", "PR-AUC (test)", "Précision", "Rappel", "F1"] if c in var_df.columns]
            v1, v2 = st.columns(2)
            with v1:
                if cols_v:
                    barres_groupees(var_df, cols_v, "Modèle principal vs variante (test)", "Valeur", taille=(5.6, 3.3))
            with v2:
                lecture("La variante coûte un peu de PR-AUC sur un test aléatoire, car ce test récompense les variables de calendrier. "
                        "Elle ne dépend pas du calendrier des campagnes passées : à privilégier pour une campagne future.")
                with st.expander("Tableau : modèle principal et variante"):
                    st.dataframe(var_df.round(3), hide_index=True, **STRETCH)
        if reg is not None:
            with st.expander("Réglage des hyperparamètres (notebook)"):
                st.dataframe(reg.round(3), hide_index=True, **STRETCH)
                st.caption("Les gains sont du même ordre que la variabilité entre plis : le plafond vient des données, pas des réglages.")
        lecture("On privilégie le <b>PR-AUC</b> car les classes sont déséquilibrées : l'accuracy seule est trompeuse "
                "(répondre toujours « no » donne déjà ~88 %).")

    with tab2:
        imp = lire_csv("importance_variables.csv")
        if imp is not None and not imp.empty:
            num_cols = imp.select_dtypes(include=np.number).columns.tolist()
            name_col = imp.columns[0]
            if num_cols:
                score_col = num_cols[0]
                top = imp.nlargest(min(12, len(imp)), score_col).sort_values(score_col)
                fig, ax = plt.subplots(figsize=(6.0, 3.8))
                ax.barh(top[name_col].astype(str), top[score_col], color=ACCENT)
                style_axes(ax, "Importance par permutation (baisse du PR-AUC)", "Importance", None, grille="x")
                montrer(fig)
                trois = imp.nlargest(3, score_col)[name_col].astype(str).tolist()
                lecture(f"Les variables qui font le plus baisser le PR-AUC quand on les mélange : <b>{', '.join(trois)}</b>. "
                        "L'importance décrit le modèle, pas une cause ; `month` et `day` reflètent en partie le calendrier des campagnes.")
            with st.expander("Tableau"):
                st.dataframe(imp.round(4), hide_index=True, **STRETCH)
        else:
            st.info("`importance_variables.csv` introuvable.")

    with tab3:
        deciles = lire_csv("taux_par_decile.csv")
        if deciles is not None:
            col_taux = next((c for c in deciles.columns if "taux" in str(c).lower()), deciles.columns[-1])
            vals = pd.to_numeric(deciles[col_taux], errors="coerce").fillna(0)
            d1, d2 = st.columns(2)
            with d1:
                fig, ax = plt.subplots(figsize=(5.4, 3.4))
                ax.bar(range(1, len(vals) + 1), vals, color=ACCENT, edgecolor="white")
                ax.axhline(TAUX_BASE, color=DANGER, linestyle="--", label="moyenne (11,7 %)")
                for i_, v_ in enumerate(vals):
                    ax.text(i_ + 1, v_ + 0.8, f"{v_:.0f}", ha="center", fontsize=7.5, color=PRIMARY)
                style_axes(ax, "Taux de souscription par décile de score", "Décile (1 = meilleurs scores)", "Taux (%)")
                ax.legend(frameon=False, fontsize=8)
                montrer(fig)
            with d2:
                lecture(f"Le 1er décile (les 10 % de clients les mieux classés) atteint <b>{vals.iloc[0]:.0f} %</b> de souscription, "
                        f"soit <b>{vals.iloc[0] / TAUX_BASE:.1f} fois</b> la moyenne ; le dernier seulement {vals.iloc[-1]:.0f} %. "
                        "Le classement est fiable surtout en haut de liste ; au milieu, les clients sont peu distingués.")
                lecture("La courbe de gains cumulés (qui résume ces déciles) est dans la « Vue d'ensemble ».")
                with st.expander("Tableau : taux par décile"):
                    st.dataframe(deciles.round(2), hide_index=True, **STRETCH)
        else:
            st.info("`taux_par_decile.csv` introuvable.")

    with tab4:
        ic = lire_csv("intervalles_confiance_test.csv")
        if ic is not None:
            col_bas = next((c for c in ic.columns if "bas" in str(c)), None)
            col_haut = next((c for c in ic.columns if "haut" in str(c)), None)
            col_val = next((c for c in ic.columns if "PR-AUC" in str(c)), None)
            if col_bas and col_haut and col_val:
                fig, ax = plt.subplots(figsize=(5.6, 3.2))
                noms_ic = ic.iloc[:, 0].astype(str)
                centres = ic[col_val].astype(float).values
                ax.errorbar(noms_ic, centres, yerr=[centres - ic[col_bas].astype(float).values,
                                                    ic[col_haut].astype(float).values - centres],
                            fmt="o", color=ACCENT, capsize=7, markersize=7)
                ax.axhline(TAUX_BASE / 100, color=DANGER, linestyle="--", label="hasard (0,117)")
                style_axes(ax, "PR-AUC sur le test et intervalle à 95 %", None, "PR-AUC")
                ax.legend(frameon=False, fontsize=8)
                plt.setp(ax.get_xticklabels(), fontsize=8)
                montrer(fig)
                lecture("Si les intervalles de deux modèles se chevauchent largement, leur différence n'est pas nette sur ce test "
                        "(l'incertitude est d'environ ±0,03 sur le PR-AUC).")
            diff = lire_csv("differences_modeles.csv")
            if diff is not None:
                with st.expander("Différences appariées entre modèles (si l'intervalle contient 0 : égalité statistique)"):
                    st.dataframe(diff.round(4), **STRETCH)
        else:
            st.info("Fichier d'intervalles de confiance introuvable.")

# ============================================================
# ONGLET 4 : SEUIL & PROFIT (suit les réglages de la barre latérale)
# ============================================================
with onglets[3]:
    st.markdown(f"**{nom_choisi}** · seuil appliqué : **{fr(seuil, 2)}** · gain {gain_c:g} · coût {cout_c:g} "
                "(réglables dans la barre latérale)")
    res = table_seuils(nom_choisi)
    if res is not None:
        courbe, n_tab, pos_tab = res
        courbe = avec_profit(courbe, n_tab, gain_c, cout_c)
        profit_tous = (pos_tab * gain_c - n_tab * cout_c) / n_tab
        i_best = int(courbe["profit"].idxmax())
        seuil_best = float(courbe.loc[i_best, "seuil"])
        profit_best = float(courbe.loc[i_best, "profit"])
        ligne_seuil = courbe.iloc[(courbe["seuil"] - seuil).abs().argmin()]
        profit_seuil = float(ligne_seuil["profit"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Seuil le plus rentable", fr(seuil_best, 2))
        m2.metric("Profit / client à ce seuil", fr(profit_best, 3))
        m3.metric(f"Profit au seuil appliqué ({fr(seuil, 2)})", fr(profit_seuil, 3))
        m4.metric("Appeler tout le monde", fr(profit_tous, 3))

        p1, p2 = st.columns(2)
        with p1:
            fig, ax = plt.subplots(figsize=(5.2, 3.3))
            for col, label, color in [("precision", "Précision", ACCENT), ("rappel", "Rappel", SUCCESS), ("f1", "F1", WARNING)]:
                if col in courbe.columns:
                    ax.plot(courbe["seuil"], courbe[col], linewidth=2, label=label, color=color)
            ax.axvline(seuil, linestyle="--", color=PRIMARY, linewidth=1.4, label=f"seuil ({seuil:.2f})")
            style_axes(ax, "Précision / rappel / F1 selon le seuil", "Seuil", "Valeur")
            ax.legend(frameon=False, fontsize=8)
            ax.set_ylim(0, 1.05)
            montrer(fig)
            lecture(f"À {fr(seuil, 2)} : on appelle <b>{format_nombre(ligne_seuil['appeles'])}</b> clients, précision "
                    f"<b>{pct(float(ligne_seuil['precision']))}</b>, rappel <b>{pct(float(ligne_seuil['rappel']))}</b>. "
                    "Monter le seuil améliore la précision mais fait perdre des souscripteurs.")
        with p2:
            fig, ax = plt.subplots(figsize=(5.2, 3.3))
            ax.plot(courbe["seuil"], courbe["profit"], color=ACCENT, linewidth=2.2)
            ax.axvline(seuil_best, linestyle="--", color=DANGER, label=f"rentable ({seuil_best:.2f})")
            ax.axvline(seuil, linestyle=":", color=PRIMARY, label=f"appliqué ({seuil:.2f})")
            ax.axhline(profit_tous, color=MUTED, linestyle=":", label="appeler tout le monde")
            ax.axhline(0, color=MUTED, linewidth=1)
            style_axes(ax, f"Profit moyen par client (gain {gain_c:g}, coût {cout_c:g})", "Seuil", "Profit / client")
            ax.legend(frameon=False, fontsize=8)
            montrer(fig)
            lecture(f"Avec ces valeurs, le profit est maximal vers le seuil <b>{fr(seuil_best, 2)}</b> ({fr(profit_best, 3)} par client) "
                    f"contre {fr(profit_tous, 3)} si l'on appelle tout le monde. Un gain élevé par rapport au coût pousse le seuil vers le bas. "
                    "Calculé sur le jeu de test : valeurs réelles à fournir par la banque.")
        with st.expander("Tableau détaillé des seuils"):
            st.dataframe(courbe.round(3), hide_index=True, **STRETCH)
    else:
        st.warning("Impossible de calculer les seuils : ajoutez `clients_test.csv` (avec y) ou `courbe_seuils.csv`.")

    q1, q2 = st.columns(2)
    with q1:
        pf = lire_csv("points_de_fonctionnement.csv")
        if pf is not None and {"% de clients appelés", "Rappel"}.issubset(pf.columns):
            gains = lire_csv("courbe_gains.csv")
            fig, ax = plt.subplots(figsize=(5.2, 3.5))
            if gains is not None and gains.shape[1] >= 2:
                ax.plot(gains.iloc[:, 0] * 100, gains.iloc[:, 1] * 100, color=ACCENT, linewidth=2.1, label="avec le modèle")
            ax.plot([0, 100], [0, 100], "--", color=MUTED, label="au hasard")
            nom_col = pf.columns[0]
            for _, r in pf.iterrows():
                ax.scatter(r["% de clients appelés"] * 100, r["Rappel"] * 100, color=WARNING, s=45, zorder=4)
                ax.annotate(str(r[nom_col]), (r["% de clients appelés"] * 100, r["Rappel"] * 100),
                            textcoords="offset points", xytext=(6, -11), fontsize=7)
            style_axes(ax, "Façons d'utiliser le même modèle", "% de clients appelés", "% des souscripteurs trouvés")
            ax.legend(frameon=False, loc="lower right", fontsize=8)
            montrer(fig)
            lecture("Chaque point est un objectif (rappel visé, F1, rentabilité). Chaque souscripteur supplémentaire coûte de plus en plus d'appels : "
                    "rendements décroissants.")
    with q2:
        cc = courbes_calibration(nom_choisi)
        cal = lire_csv("calibration.csv")
        cal_apres = lire_csv("calibration_apres.csv")
        if cc is not None or (cal is not None and cal.shape[1] >= 2):
            fig, ax = plt.subplots(figsize=(5.2, 3.5))
            if cc is not None:
                ax.plot(*cc["brut"], "o-", color=ACCENT, markersize=4, label="score brut")
                ax.plot(*cc["calibre"], "s-", color=SUCCESS, markersize=4, label="après calibrage isotonique")
            else:
                ax.plot(cal.iloc[:, 0], cal.iloc[:, 1], "o-", color=ACCENT, markersize=4, label="score brut")
                if cal_apres is not None and cal_apres.shape[1] >= 2:
                    ax.plot(cal_apres.iloc[:, 0], cal_apres.iloc[:, 1], "s-", color=SUCCESS, markersize=4, label="après calibrage isotonique")
            ax.plot([0, 1], [0, 1], "--", color=MUTED, label="calibration parfaite")
            style_axes(ax, "Courbe de calibration (jeu de test)", "Valeur prédite (moyenne par groupe de 10 %)", "Fréquence réelle de souscription")
            ax.legend(frameon=False, fontsize=8)
            montrer(fig)
            if cc is not None:
                lecture(f"Le score brut (bleu) s'éloigne de la diagonale : il surestime les probabilités (effet de `class_weight`). "
                        f"Après calibrage isotonique (vert), les points se rapprochent de la diagonale : erreur de Brier "
                        f"<b>{fr(cc['brier_brut'], 3)} → {fr(cc['brier_calibre'], 3)}</b>. "
                        "Le score calibré est le « taux estimé » de l'onglet Prédiction.")
            else:
                lecture("Le score brut classe bien mais surestime les probabilités (effet de `class_weight`) : la courbe bleue est loin de la diagonale. "
                        "Pour voir la courbe après calibrage, ajoutez `clients_test.csv` (avec y) au dossier de l'application.")

# ============================================================
# ONGLET 5 : PREDICTION (résultats et graphiques en direct)
# ============================================================
with onglets[4]:
    st.markdown("### Prédiction de souscription")
    st.caption(f"Modèle : **{nom_choisi}** · seuil : **{fr(seuil, 2)}** · gain {gain_c:g} · coût {cout_c:g} (réglables dans la barre latérale)")
    mode = st.radio("Mode", ["Client individuel", "Liste de clients"], horizontal=True)

    # -------------------------------------------------------
    # MODE 1 : UN CLIENT, graphiques en direct
    # -------------------------------------------------------
    if mode == "Client individuel":
        with st.container(border=True):
            st.markdown("**Profil du client** (les résultats se mettent à jour à chaque changement)")
            jamais = st.checkbox("Jamais contacté auparavant", value=True,
                                 help="Si coché : pas de jours depuis le dernier contact ni de contacts précédents, "
                                      "et le résultat de la campagne précédente est forcément « unknown ».")
            c1, c2, c3 = st.columns(3)
            v = {}
            with c1:
                v["age"] = st.number_input("Âge", min_value=18, max_value=100, value=borne("age", 2))
                v["balance"] = st.number_input("Solde annuel moyen", min_value=borne("balance", 0),
                                               max_value=max(borne("balance", 1), 1000), value=borne("balance", 2), step=100)
                v["job"] = st.selectbox("Métier", modalites["job"])
                v["marital"] = st.selectbox("Situation familiale", modalites["marital"])
                v["education"] = st.selectbox("Niveau d'éducation", modalites["education"])
            with c2:
                v["default"] = st.selectbox("Défaut de crédit", modalites["default"])
                v["housing"] = st.selectbox("Prêt immobilier", modalites["housing"])
                v["loan"] = st.selectbox("Prêt personnel", modalites["loan"])
                v["contact"] = st.selectbox("Type de contact", modalites["contact"])
                liste_mois = list(modalites["month"])
                v["month"] = st.selectbox("Mois du contact" + (" (ignoré par la variante)" if sans_cal else ""), liste_mois,
                                          index=liste_mois.index("may") if "may" in liste_mois else 0)
            with c3:
                v["day"] = st.number_input("Jour du mois" + (" (ignoré par la variante)" if sans_cal else ""),
                                           min_value=1, max_value=31, value=borne("day", 2))
                v["campaign"] = st.number_input("Contacts (campagne en cours)", min_value=1, max_value=100,
                                                value=max(1, borne("campaign", 2)))
                if jamais:
                    v["pdays"], v["previous"], v["poutcome"] = -1, 0, "unknown"
                    st.selectbox("Résultat campagne précédente", ["unknown"], disabled=True)
                else:
                    v["pdays"] = st.number_input("Jours depuis dernier contact", min_value=0, max_value=900, value=90)
                    v["previous"] = st.number_input("Contacts avant cette campagne", min_value=1, max_value=100, value=1)
                    v["poutcome"] = st.selectbox("Résultat campagne précédente", modalites["poutcome"])

        client = {k: (float(x) if k in COLONNES_NUM else x) for k, x in v.items()}
        try:
            score = float(scores_bruts(pd.DataFrame([client])[COLONNES_BRUTES], nom_choisi)[0])
            taux_est = float(taux_estime(score, nom_choisi)[0])
            appeler = score >= seuil
            ref = reference_test(nom_choisi)
        except Exception as e:
            st.error(f"Erreur pendant la prédiction : {e}")
            st.stop()

        # ---- verdict et indicateurs ----
        st.markdown(
            f'<div class="verdict {"verdict-oui" if appeler else "verdict-non"}">'
            f'{"✅" if appeler else "⏸️"} <b>{"À appeler : client prioritaire" if appeler else "Non prioritaire selon ce seuil"}</b><br>'
            f'Score {score:.3f} {"≥" if appeler else "<"} seuil {seuil:.2f} · '
            f'taux de souscription estimé pour ce profil : <b>{taux_est * 100:.0f} %</b> (moyenne de la banque : 11,7 %)</div>',
            unsafe_allow_html=True)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Indice de score (0-100)", f"{score * 100:.0f}",
                  help="Sert à classer les clients. Ce n'est PAS une probabilité (voir le taux estimé).")
        k2.metric("Taux estimé", f"{taux_est * 100:.0f} %", delta=f"{(taux_est * 100 - TAUX_BASE):+.0f} pts vs moyenne",
                  help="Part de clients ayant réellement souscrit parmi ceux qui ont ce score (calibrage isotonique).")
        if ref is not None:
            part_mieux = (ref["scores"] < score).mean()
            k3.metric("Mieux classé que", pct(part_mieux), help="Part des clients du jeu de test ayant un score plus faible.")
        else:
            part_mieux = None
            k3.metric("Mieux classé que", "n.d.")
        profit_att = taux_est * gain_c - cout_c
        k4.metric("Profit attendu de l'appel", f"{profit_att:+.2f}", help="Taux estimé × gain − coût d'un appel.")

        # ---- rangée 1 : jauge + distribution ----
        g1, g2 = st.columns(2)
        with g1:
            montrer(graphique_jauge(score, seuil, "Score et seuil de décision"))
            lecture(f"L'aiguille est à <b>{score * 100:.0f}</b>, {'au-dessus' if appeler else 'en dessous'} du seuil ({seuil * 100:.0f}) : "
                    f"{'zone verte, client à appeler.' if appeler else 'zone orange, client non prioritaire.'}")
        with g2:
            if ref is not None:
                montrer(graphique_distribution(ref, score, seuil))
                texte = f"<b>{pct(part_mieux)}</b> des clients du jeu de test ont un score plus faible que ce client. "
                if ref["y"] is not None:
                    proche = np.abs(ref["scores"] - score) <= 0.05
                    if proche.sum() >= 30:
                        texte += (f"Parmi les {format_nombre(proche.sum())} clients de score voisin (±0,05), "
                                  f"<b>{pct(float(ref['y'][proche].mean()))}</b> ont réellement souscrit.")
                lecture(texte)
            else:
                st.info(f"Ajoutez `{FICHIER_TEST}` (clients du jeu de test, voir le notebook) pour afficher la position du client "
                        "parmi des clients réels.")

        # ---- rangée 2 : effets locaux + rentabilité / comparaison ----
        effets = effets_locaux(client, score, nom_choisi)
        h1, h2 = st.columns(2)
        with h1:
            montrer(graphique_effets(effets))
            meilleur = effets.reindex(effets["effet"].abs().sort_values(ascending=False).index).iloc[0]
            levier = effets.reindex((effets["max"] - effets["min"]).sort_values(ascending=False).index).iloc[0]
            lecture(f"Le facteur qui pèse le plus sur ce score est <b>{meilleur['libelle']}</b> "
                    f"({meilleur['effet'] * 100:+.0f} points par rapport à la moyenne de ses autres valeurs). "
                    f"La variable qui ferait le plus varier le score est <b>{NOMS[levier['variable']]}</b> "
                    f"(de {levier['min'] * 100:.0f} à {levier['max'] * 100:.0f}). Cela décrit le modèle, pas une cause.")
        with h2:
            montrer(graphique_rentabilite(taux_est, gain_c, cout_c))
            seuil_r = cout_c / gain_c if gain_c > 0 else 1.0
            lecture(f"Taux estimé <b>{taux_est * 100:.1f} %</b> {'≥' if taux_est >= seuil_r else '<'} taux minimum <b>{seuil_r * 100:.1f} %</b> "
                    f"(coût ÷ gain) : l'appel est en moyenne <b>{'rentable' if taux_est >= seuil_r else 'non rentable'}</b>.")
            if len(MODELES) > 1:
                lignes_cmp, decisions_cmp = [], []
                for nom_m in MODELES:
                    s_m = float(scores_bruts(pd.DataFrame([client])[COLONNES_BRUTES], nom_m)[0])
                    lignes_cmp.append({"nom": "Principal" if nom_m == NOM_PRINCIPAL else "Sans calendrier", "score": s_m,
                                       "taux": float(taux_estime(s_m, nom_m)[0]), "seuil": MODELES[nom_m]["seuil"]})
                    decisions_cmp.append(s_m >= MODELES[nom_m]["seuil"])
                montrer(graphique_comparaison_modeles(lignes_cmp))
                if len(set(decisions_cmp)) > 1:
                    lecture("Les deux modèles <b>ne sont pas d'accord</b> : la décision dépend du calendrier (mois, jour) de la campagne passée.")
                else:
                    lecture(f"Les deux modèles donnent la <b>même décision</b> ({'à appeler' if decisions_cmp[0] else 'non prioritaire'}) "
                            "au seuil F1 de chacun : le résultat ne dépend pas du calendrier.")

        # ---- rangée 3 : sensibilité (et si ... ?) + gains ----
        s1, s2 = st.columns(2)
        with s1:
            var_choisie = st.selectbox("Que se passerait-il si cette variable changeait ?",
                                       variables_modifiables(client, nom_choisi),
                                       format_func=lambda k: NOMS[k], key="var_sensibilite")
            fig_s, s_vals = graphique_sensibilite(client, var_choisie, score, seuil, nom_choisi)
            montrer(fig_s)
            n_haut = int((s_vals >= seuil).sum())
            lecture(f"En ne changeant que « {NOMS[var_choisie]} », <b>{n_haut} valeur(s) sur {len(s_vals)}</b> testées donneraient « à appeler » "
                    "(au-dessus de la ligne pointillée). Le point rouge ou la barre rouge marque la valeur actuelle.")
        with s2:
            if ref is not None and ref["gain"] is not None:
                montrer(graphique_gains_client(ref, score, seuil))
                rang = (ref["scores_tries"] >= score).mean() * 100
                i_g = int(np.clip(np.searchsorted(-ref["scores_tries"], -score), 0, len(ref["gain"]) - 1))
                lecture(f"Ce client est dans le <b>top {rang:.0f} %</b> de la liste. En appelant tous les clients jusqu'à son rang, "
                        f"on retrouverait environ <b>{ref['gain'][i_g] * 100:.0f} %</b> des souscripteurs du jeu de test.")
            else:
                st.info("La courbe de gains personnalisée nécessite le fichier du jeu de test avec la colonne `y`.")

        with st.expander("Données envoyées au modèle"):
            st.dataframe(pd.DataFrame([client]), **STRETCH)
        st.caption("Le taux estimé est une moyenne observée sur des clients au score comparable : ce n'est pas une garantie individuelle.")

    # -------------------------------------------------------
    # MODE 2 : LISTE DE CLIENTS
    # -------------------------------------------------------
    else:
        st.markdown("Importez un CSV avec les colonnes du jeu d'origine : " + ", ".join(f"`{c}`" for c in COLONNES_BRUTES)
                    + ". **Ne pas fournir `duration`** (elle sera ignorée). Si le fichier contient la colonne `y`, "
                    "les performances réelles sont calculées.")
        present_test = (BASE_DIR / FICHIER_TEST).exists()
        utiliser_test = False
        if present_test:
            utiliser_test = st.toggle(f"Utiliser les {format_nombre(n_test)} clients du jeu de test (jamais vus à l'entraînement)", value=False,
                                      help="Recommandé pour une démonstration honnête : le modèle n'a jamais vu ces clients.")
        fichier = None if utiliser_test else st.file_uploader("Fichier clients", type=["csv"], key="batch_up")
        seuil_lot, gain_l, cout_l = seuil, gain_c, cout_c        # réglages de la barre latérale

        clients_bruts = None
        if utiliser_test:
            clients_bruts = pd.read_csv(BASE_DIR / FICHIER_TEST)
        elif fichier is not None:
            try:
                clients_bruts = pd.read_csv(fichier, sep=None, engine="python")
            except Exception:
                fichier.seek(0)
                clients_bruts = pd.read_csv(fichier, sep=";")

        if clients_bruts is not None:
            with st.expander(f"Aperçu ({format_nombre(len(clients_bruts))} lignes)"):
                st.dataframe(clients_bruts.head(), **STRETCH)
            if len(clients_bruts) >= 45000:
                st.warning("Ce fichier ressemble au jeu de données complet : 80 % de ces clients ont servi à entraîner le modèle. "
                           "Les performances calculées seraient trop optimistes. Utilisez plutôt les clients du jeu de test.")

            clients_ok, erreurs, avertissements = valider_fichier_lot(clients_bruts)
            for msg in avertissements:
                st.warning(msg)
            for msg in erreurs:
                st.error(msg)

            if not erreurs:
                try:
                    scores, decisions, taux = predire(clients_ok[COLONNES_BRUTES], nom_choisi, seuil=seuil_lot)
                    y_reel = vrai_y(clients_bruts)
                    out = clients_bruts.copy()
                    out["indice_score_0_100"] = np.round(scores * 100, 1)
                    out["taux_estime"] = np.round(taux, 3)
                    out["decision"] = decisions
                    out = out.sort_values("indice_score_0_100", ascending=False)
                    appeler_m = scores >= seuil_lot
                    n_call = int(appeler_m.sum())
                    n_tot = len(scores)
                    succes_att = float(np.nansum(taux[appeler_m]))
                    profit_lot = succes_att * gain_l - n_call * cout_l

                    st.success(f"{format_nombre(n_tot)} clients scorés · {format_nombre(n_call)} à appeler ({pct(n_call / n_tot, 1)}) · seuil {seuil_lot:.2f}")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Clients à appeler", format_nombre(n_call), delta=pct(n_call / n_tot, 1) + " de la liste", delta_color="off")
                    m2.metric("Souscriptions attendues", f"{succes_att:.0f}", help="Somme des taux estimés des clients à appeler.")
                    m3.metric("Taux de réussite attendu", pct(succes_att / n_call, 1) if n_call else "n.d.", help="Contre 11,7 % si on appelait tout le monde.")
                    m4.metric("Profit attendu", f"{profit_lot:,.0f}".replace(",", " "))

                    # ---- graphiques du lot ----
                    a1, a2 = st.columns(2)
                    with a1:
                        fig, ax = plt.subplots(figsize=(5.0, 3.1))
                        bins = np.linspace(0, 1, 41)
                        ax.hist(scores[~appeler_m], bins=bins, color=ACCENT_LIGHT, label="ne pas appeler")
                        ax.hist(scores[appeler_m], bins=bins, color=SUCCESS, label="à appeler")
                        ax.axvline(seuil_lot, color=DANGER, linestyle="--", label=f"seuil ({seuil_lot:.2f})")
                        style_axes(ax, "Répartition des scores de la liste", "Score", "Clients")
                        ax.legend(frameon=False, fontsize=7.5)
                        montrer(fig)
                        lecture(f"Les clients à droite du seuil (vert) sont à appeler : <b>{pct(n_call / n_tot, 1)}</b> de la liste. "
                                "La majorité des clients a un score faible, ce qui est normal (11,7 % de « yes »).")
                    with a2:
                        ordre = np.argsort(-scores)
                        fig, ax = plt.subplots(figsize=(5.0, 3.1))
                        x_pct = np.arange(1, n_tot + 1) / n_tot * 100
                        ax.plot(x_pct, np.cumsum(taux[ordre]) / np.nansum(taux) * 100, color=ACCENT, linewidth=2.2,
                                label="attendus (taux estimés)")
                        if y_reel is not None and y_reel.sum() > 0:
                            ax.plot(x_pct, np.cumsum(y_reel[ordre]) / y_reel.sum() * 100, color=WARNING, linewidth=2.2, label="réels")
                        ax.plot([0, 100], [0, 100], "--", color=MUTED, label="au hasard")
                        ax.axvline(n_call / n_tot * 100, color=DANGER, linestyle=":", label="seuil choisi")
                        style_axes(ax, "Courbe de gains de la liste", "% de clients appelés", "% des souscripteurs trouvés")
                        ax.legend(frameon=False, fontsize=7.5)
                        montrer(fig)
                        if y_reel is not None and y_reel.sum() > 0:
                            trouves_pct = y_reel[appeler_m].sum() / y_reel.sum() * 100
                            lecture(f"En appelant les {pct(n_call / n_tot, 1)} de la liste au seuil choisi, on retrouve "
                                    f"<b>{trouves_pct:.0f} %</b> des souscripteurs réels.")
                        else:
                            lecture("Plus la courbe est au-dessus de la diagonale, plus l'ordre de la liste est utile. "
                                    "Sans colonne `y`, la courbe est estimée avec les taux calibrés.")

                    b1, b2 = st.columns(2)
                    with b1:
                        # taux moyen estimé par groupe de 10 % de la liste (déciles de score)
                        dec = pd.qcut(pd.Series(scores).rank(method="first", ascending=False), 10, labels=range(1, 11))
                        base = pd.DataFrame({"decile": dec, "estime": taux * 100})
                        if y_reel is not None:
                            base["reel"] = y_reel * 100
                        par_dec = base.groupby("decile", observed=True).mean()
                        fig, ax = plt.subplots(figsize=(5.0, 3.1))
                        xs = np.arange(len(par_dec))
                        ax.bar(xs - (0.2 if y_reel is not None else 0), par_dec["estime"], 0.4 if y_reel is not None else 0.7,
                               color=ACCENT, label="taux estimé")
                        if y_reel is not None:
                            ax.bar(xs + 0.2, par_dec["reel"], 0.4, color=WARNING, label="taux réel")
                        ax.axhline(TAUX_BASE, color=DANGER, linestyle="--", label="moyenne (11,7 %)")
                        ax.set_xticks(xs)
                        ax.set_xticklabels(par_dec.index)
                        style_axes(ax, "Taux de souscription par décile de score", "Décile (1 = meilleurs scores)", "Taux (%)")
                        ax.legend(frameon=False, fontsize=7.5)
                        montrer(fig)
                        top_dec = par_dec["reel"].iloc[0] if y_reel is not None else par_dec["estime"].iloc[0]
                        lecture(f"Le 1er décile (les 10 % les mieux classés) a un taux {'réel' if y_reel is not None else 'estimé'} de "
                                f"<b>{top_dec:.0f} %</b>, contre 11,7 % en moyenne. Si les barres bleues et oranges se ressemblent, le calibrage est fiable.")
                    with b2:
                        seuils_g = np.linspace(0.05, 0.95, 46)
                        appeles_g = np.array([(scores >= s).sum() for s in seuils_g])
                        fig, ax = plt.subplots(figsize=(5.0, 3.1))
                        ax.plot(seuils_g, appeles_g / n_tot * 100, color=ACCENT, linewidth=2.2)
                        ax.axvline(seuil_lot, color=DANGER, linestyle="--")
                        ax.scatter([seuil_lot], [n_call / n_tot * 100], color=DANGER, zorder=5)
                        style_axes(ax, "Combien de clients appeler selon le seuil ?", "Seuil", "% de la liste à appeler")
                        montrer(fig)
                        lecture("Quand le seuil monte, la part de la liste à appeler diminue : cette courbe aide à adapter le seuil "
                                "à la capacité d'appel des conseillers.")

                    # ---- performance réelle si y est connu ----
                    if y_reel is not None:
                        st.markdown("#### Performance réelle sur cette liste")
                        pred = appeler_m.astype(int)
                        vp = int(((pred == 1) & (y_reel == 1)).sum())
                        fp = int(((pred == 1) & (y_reel == 0)).sum())
                        fn = int(((pred == 0) & (y_reel == 1)).sum())
                        vn = int(((pred == 0) & (y_reel == 0)).sum())
                        prec = vp / (vp + fp) if vp + fp else 0
                        rap = vp / (vp + fn) if vp + fn else 0
                        f1 = 2 * prec * rap / (prec + rap) if prec + rap else 0
                        q1_, q2_, q3_, q4_ = st.columns(4)
                        q1_.metric("Précision", pct(prec, 1))
                        q2_.metric("Rappel", pct(rap, 1))
                        q3_.metric("F1", f"{f1:.3f}")
                        q4_.metric("Appels inutiles", format_nombre(fp))
                        cm = np.array([[vn, fp], [fn, vp]])
                        cc1, cc2 = st.columns(2)
                        with cc1:
                            fig, ax = plt.subplots(figsize=(4.0, 3.2))
                            ax.imshow(cm, cmap="Blues")
                            for (i, j), val in np.ndenumerate(cm):
                                ax.text(j, i, format_nombre(val), ha="center", va="center", fontsize=12,
                                        color="white" if val > cm.max() / 2 else PRIMARY, fontweight="bold")
                            ax.set_xticks([0, 1]); ax.set_xticklabels(["prédit : non", "prédit : oui"])
                            ax.set_yticks([0, 1]); ax.set_yticklabels(["réel : non", "réel : oui"])
                            ax.set_title("Matrice de confusion de la liste", color=PRIMARY, fontweight="700", fontsize=9.5)
                            montrer(fig)
                        with cc2:
                            lecture(f"Sur {format_nombre(vp + fp)} clients appelés, <b>{format_nombre(vp)}</b> ont souscrit (précision {pct(prec, 1)}) ; "
                                    f"<b>{format_nombre(fn)}</b> souscripteurs n'ont pas été appelés (rappel {pct(rap, 1)}) ; "
                                    f"<b>{format_nombre(fp)}</b> appels n'ont rien donné.")

                    st.markdown("#### Les 20 clients les mieux classés")
                    st.dataframe(out.head(20), **STRETCH)
                    st.download_button("⬇️ Télécharger tous les résultats", data=out.to_csv(index=False).encode("utf-8"),
                                       file_name="predictions_bank_marketing.csv", mime="text/csv", **STRETCH)
                except Exception as e:
                    st.error(f"Erreur : {e}")
        else:
            st.info("Importez un fichier" + (" ou activez l'interrupteur ci-dessus pour utiliser le jeu de test." if present_test else "."))

# ============================================================
# ONGLET 6 : ATELIER D'HYPERPARAMETRES
# ============================================================
with onglets[5]:
    st.markdown("### Atelier : tester d'autres hyperparamètres")
    st.markdown('<div class="callout">Réglez les hyperparamètres dans la barre latérale (« 🧪 Hyperparamètres ») puis cliquez sur '
                "<b>Entraîner</b>. Le modèle est réentraîné sur les clients <b>hors jeu de test</b> et comparé au modèle principal "
                "sur le <b>même jeu de test</b>.</div>", unsafe_allow_html=True)
    params_atelier = st.session_state.get("atelier_params")
    if not ATELIER_POSSIBLE:
        st.info("L'atelier n'est disponible que pour un modèle Gradient Boosting (HistGradientBoosting).")
    elif params_atelier is None:
        st.info(f"Aucun entraînement lancé. Les valeurs de départ sont celles du notebook. Fichiers requis : `{FICHIER_COMPLET}` "
                f"et `{FICHIER_TEST}` dans le dossier de l'application.")
    else:
        with st.spinner("Entraînement en cours..."):
            r = entrainer_atelier(params_atelier)
        if r["erreur"]:
            st.error(r["erreur"])
        else:
            lr_, it_, pr_, fe_, no_, l2_, po_ = params_atelier
            st.caption(f"Réglages testés : learning_rate {lr_:g} · max_iter {it_} · max_depth {pr_} · min_samples_leaf {fe_} · "
                       f"max_leaf_nodes {no_} · L2 {l2_:g} · class_weight {'balanced' if po_ else 'aucun'} · "
                       f"{format_nombre(r['n_train'])} clients d'apprentissage · {r['duree']:.1f} s")
            d_ap = r["ap_new"] - r["ap_ref"]
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("PR-AUC (test)", fr(r["ap_new"], 3), delta=f"{d_ap:+.3f} vs principal".replace(".", ","))
            e2.metric("Clients appelés (même nombre)", format_nombre(r["k"]), help="Nombre d'appels du modèle principal au seuil F1.")
            e3.metric("Précision", pct(r["prec_new"], 1), delta=f"{(r['prec_new'] - r['prec_ref']) * 100:+.1f} pts".replace(".", ","))
            e4.metric("Rappel", pct(r["rec_new"], 1), delta=f"{(r['rec_new'] - r['rec_ref']) * 100:+.1f} pts".replace(".", ","))

            t1, t2 = st.columns(2)
            with t1:
                fig, ax = plt.subplots(figsize=(5.0, 3.3))
                ax.plot(*r["pr_ref"], color=MUTED, linewidth=1.8, label=f"principal ({fr(r['ap_ref'], 3)})")
                ax.plot(*r["pr_new"], color=ACCENT, linewidth=1.8, label=f"atelier ({fr(r['ap_new'], 3)})")
                ax.axhline(r["taux_base"], color=DANGER, linestyle="--", linewidth=1.2, label="hasard")
                style_axes(ax, "Courbe précision-rappel", "Rappel", "Précision")
                ax.legend(frameon=False, fontsize=8)
                montrer(fig)
                lecture("Plus la courbe est haute, mieux le modèle classe les souscripteurs. Les deux courbes sont mesurées sur les mêmes clients de test.")
            with t2:
                n_g = len(r["gain_new"])
                xg = np.arange(1, n_g + 1) / n_g * 100
                fig, ax = plt.subplots(figsize=(5.0, 3.3))
                ax.plot(xg, r["gain_ref"] * 100, color=MUTED, linewidth=1.8, label="principal")
                ax.plot(xg, r["gain_new"] * 100, color=ACCENT, linewidth=1.8, label="atelier")
                ax.plot([0, 100], [0, 100], "--", color=MUTED, linewidth=1, label="au hasard")
                style_axes(ax, "Courbe de gains", "% de clients appelés", "% des souscripteurs trouvés")
                ax.legend(frameon=False, fontsize=8)
                montrer(fig)
                lecture("Si les deux courbes se confondent, ces réglages n'apportent rien de visible sur le classement.")

            if abs(d_ap) < 0.01:
                verdict = "L'écart de PR-AUC est inférieur à <b>0,01</b> : il est plus petit que l'incertitude du test (environ ±0,03), donc <b>non significatif</b>."
            elif d_ap > 0:
                verdict = f"Le PR-AUC augmente de <b>{fr(d_ap, 3)}</b>. Un gain n'est crédible que s'il dépasse environ 0,03 et se confirme en validation croisée."
            else:
                verdict = f"Le PR-AUC baisse de <b>{fr(-d_ap, 3)}</b> : ces réglages sont moins bons que ceux du notebook."
            st.markdown(f'<div class="callout-warn"><b>Lecture :</b> {verdict} '
                        "<b>Attention :</b> choisir des réglages d'après le jeu de test les rend optimistes ; dans le projet, "
                        "le choix se fait en validation croisée et le test ne sert qu'à vérifier à la fin. "
                        "Cet atelier sert à comprendre l'effet des réglages, pas à remplacer le modèle enregistré.</div>",
                        unsafe_allow_html=True)

# ============================================================
# ONGLET 7 : METHODE & LIMITES
# ============================================================
with onglets[6]:
    t1, t2, t3 = st.tabs(["Pipeline", "Segments", "Limites"])

    with t1:
        st.markdown(
            """
            1. Réception des variables brutes (sans `duration`)
            2. Feature engineering ligne à ligne : `jamais_contacte`, `solde_negatif`, `nb_prets`, `groupe_age`
            3. **Pipeline scikit-learn** (sauvegardé avec le modèle) : standardisation des numériques, encodage one-hot des catégorielles
            4. Score via le classifieur entraîné
            5. Comparaison au seuil → décision d'appel
            6. Calibrage isotonique → taux de souscription estimé (affiché à part)
            """)
        infos = pd.DataFrame({
            "Élément": ["Type de problème", "Modèle", "Seuil F1", "Seuil rentable (hypothèses notebook)",
                        "Données d'apprentissage", "Données de test", "Classes"],
            "Valeur": ["Classification binaire supervisée", str(nom_modele), f"{seuil_f1:.3f}", f"{seuil_rentable_nb:.3f}",
                       "36 168 clients (80 %)", f"{format_nombre(n_test)} clients (20 %)", "yes ≈ 11,7 % · no ≈ 88,3 %"]})
        st.dataframe(infos, hide_index=True, **STRETCH)
        try:
            estimateur = paquet["pipeline"].named_steps["modele"]
            with st.expander("Hyperparamètres du modèle enregistré"):
                params = estimateur.get_params(deep=False)
                st.dataframe(pd.DataFrame([(k, str(val)) for k, val in params.items()], columns=["Paramètre", "Valeur"]),
                             hide_index=True, **STRETCH)
        except Exception:
            pass

    with t2:
        seg = lire_csv("performance_par_segment.csv")
        if seg is not None:
            if {"Variable", "Groupe", "Rappel (%)"}.issubset(seg.columns):
                fig, ax = plt.subplots(figsize=(6.4, 4.0))
                etiquettes = (seg["Variable"].astype(str) + " : " + seg["Groupe"].astype(str)).iloc[::-1]
                ax.barh(etiquettes, seg["Rappel (%)"].iloc[::-1], color=ACCENT)
                style_axes(ax, "Part des souscripteurs retrouvés selon le profil (rappel)", "Rappel (%)", None, grille="x")
                montrer(fig)
                i_max, i_min = seg["Rappel (%)"].idxmax(), seg["Rappel (%)"].idxmin()
                lecture(f"Meilleur rappel : <b>{seg.loc[i_max, 'Variable']} = {seg.loc[i_max, 'Groupe']}</b> ({seg.loc[i_max, 'Rappel (%)']:.0f} %) ; "
                        f"le plus faible : <b>{seg.loc[i_min, 'Variable']} = {seg.loc[i_min, 'Groupe']}</b> ({seg.loc[i_min, 'Rappel (%)']:.0f} %). "
                        "Le modèle ne se comporte pas de façon homogène : certains profils échappent davantage au ciblage.")
            with st.expander("Tableau"):
                st.dataframe(seg.round(3), hide_index=True, **STRETCH)
        else:
            st.info("`performance_par_segment.csv` introuvable.")

    with t3:
        st.markdown(
            """
            **Données**
            - Campagnes d'une banque portugaise (2008-2010) ; comportements pouvant différer aujourd'hui ou ailleurs
            - Le mois / jour de contact reflètent aussi l'organisation des campagnes : pour une campagne future, utiliser la **variante sans mois ni jour**

            **Modèle**
            - Outil d'**aide à la décision**, pas un oracle ; environ 47 % des souscripteurs échappent au ciblage au seuil F1
            - Le score brut **classe** ; le taux estimé vient d'un calibrage moyen, pas d'une garantie individuelle
            - `duration` est volontairement exclue (connue seulement après l'appel)

            **Éthique & usage**
            - L'âge entre dans le modèle : éviter tout usage discriminatoire
            - Un conseiller doit garder la main sur la décision finale
            - Ré-entraîner régulièrement avec de nouvelles campagnes
            """)
        st.markdown('<div class="callout-warn">Adapter le seuil aux <b>coûts réels</b> d\'un appel et au <b>gain moyen</b> '
                    "d'un dépôt à terme (barre latérale) avant tout usage opérationnel.</div>", unsafe_allow_html=True)

st.divider()
st.caption("Bank Marketing Analytics · Projet Machine Learning · ISG Bizerte, Université de Carthage · 2026-2027 · Prototype de démonstration")
