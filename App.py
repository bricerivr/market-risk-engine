"""Module 7 — Tableau de bord interactif du moteur de risque (Streamlit)."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from data import get_prices
from portfolio import prix_en_eur, rendements, pnl_portefeuille
from risk import var_es_historique, var_es_parametrique, var_es_monte_carlo
from backtest import var_glissante, var_filtree, test_kupiec, test_christoffersen, feu_bale, FENETRE
from limits import var_filtree_demain

st.set_page_config(page_title="Market Risk Engine", layout="wide")
st.title("Market Risk Engine — portefeuille multi-actifs de 10 M€")

@st.cache_data
def charger():
    rets = rendements(prix_en_eur(get_prices()))
    return rets, pnl_portefeuille(rets)

rets, pnl = charger()

niveau = st.sidebar.slider("Niveau de confiance de la VaR", 0.95, 0.995, 0.99, 0.005)
st.sidebar.caption("Données : Yahoo Finance. ES à 97,5 % (référence FRTB).")

# Indicateurs clés
var_h = var_es_historique(pnl, niveau)[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"VaR {niveau:.1%} 1 j (historique)", f"{var_h:,.0f} €")
c2.metric("ES 97,5 % 1 j", f"{var_es_historique(pnl, 0.975)[1]:,.0f} €")
c3.metric("VaR filtrée EWMA (demain)", f"{var_filtree_demain(pnl):,.0f} €")
c4.metric("Pire jour", f"{pnl.min():,.0f} €")
c4.caption(f"le {pnl.idxmin():%d/%m/%Y}")

t1, t2, t3, t4 = st.tabs(["VaR et ES", "Backtesting", "Stress tests", "Limites"])

with t1:
    lignes = []
    for nom, f in [("Historique", lambda a: var_es_historique(pnl, a)),
                   ("Paramétrique", lambda a: var_es_parametrique(pnl, a)),
                   ("Monte-Carlo", lambda a: var_es_monte_carlo(rets, a))]:
        lignes.append({"Méthode": nom, f"VaR {niveau:.1%} (€)": round(f(niveau)[0]),
                       "ES 97,5 % (€)": round(f(0.975)[1])})
    st.dataframe(pd.DataFrame(lignes).set_index("Méthode"))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(pnl, bins=150, color="grey")
    ax.axvline(-var_h, color="red", linestyle="--", label=f"−VaR {niveau:.1%}")
    ax.set_xlabel("P&L quotidien (€)"); ax.legend()
    st.pyplot(fig)

with t2:
    methode = st.radio("Méthode (VaR 99 %)", ["historique", "paramétrique", "filtrée (EWMA)"], horizontal=True)
    var = var_filtree(pnl) if methode.startswith("filtrée") else var_glissante(pnl, methode)
    p = pnl.loc[var.index]
    exc = p < -var
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Dépassements", f"{int(exc.sum())}", f"{len(exc) * 0.01:.0f} attendus", delta_color="off")
    b2.metric("Kupiec p-value", f"{test_kupiec(exc)[1]:.3f}")
    b3.metric("Christoffersen p-value", f"{test_christoffersen(exc)[1]:.3f}")
    b4.metric("Feu Bâle (250 derniers jours)", feu_bale(exc.iloc[-FENETRE:].sum()))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(p.index, p, lw=0.5, color="grey", label="P&L")
    ax.plot(var.index, -var, color="red", label="−VaR 99 %")
    ax.scatter(p.index[exc], p[exc], color="red", s=10, zorder=3, label="Dépassements")
    ax.set_ylabel("€"); ax.legend()
    st.pyplot(fig)

with t3:
    stress = pd.read_csv("reports/stress.csv", index_col=0)
    st.dataframe(stress)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(stress.index, stress["P&L (€)"].fillna(0), color="C3")
    ax.set_xlabel("P&L (€)")
    st.pyplot(fig)

with t4:
    limites = pd.read_csv("reports/limites.csv", index_col=0)
    couleurs = {"OK": "background-color: #c8e6c9", "ALERTE": "background-color: #ffe0b2",
                "DÉPASSEMENT": "background-color: #ffcdd2"}
    st.dataframe(limites.style.map(lambda s: couleurs.get(s, ""), subset=["Statut"])
                 .format({"Mesure": "{:,.0f}", "Limite": "{:,.0f}", "Utilisation": "{:.0%}"}))