"""Module 6 — Limites de risque et alertes."""
import numpy as np
import pandas as pd
from data import get_prices
from portfolio import prix_en_eur, rendements, pnl_portefeuille, POIDS, NOTIONNEL, ACTIFS_USD
from pricing import duration_convexite
from risk import var_es_historique
from backtest import LAMBDA, FENETRE, ALPHA

# Limites fixées par l'appétit au risque (exemple)
LIMITES = {
    "VaR 99 % 1 j filtrée (€)": 200_000,
    "ES 97,5 % 1 j (€)": 250_000,
    "Pire stress test (€)": 2_000_000,
    "Exposition actions (€)": 7_000_000,
    "Exposition USD non couverte (€)": 5_000_000,
    "Sensibilité taux DV01 (€/pb)": 3_000,
    "Concentration max par actif (%)": 40,
}
SEUIL_ALERTE = 0.80

def var_filtree_demain(pnl):
    """VaR filtrée pour demain : la volatilité EWMA intègre la dernière journée."""
    sigma = np.sqrt(pnl.pow(2).ewm(alpha=1 - LAMBDA, adjust=False).mean())
    z = pnl / sigma.shift(1)
    return -z.iloc[-FENETRE:].quantile(1 - ALPHA) * sigma.iloc[-1]

def statut(utilisation):
    if utilisation > 1:
        return "DÉPASSEMENT"
    if utilisation >= SEUIL_ALERTE:
        return "ALERTE"
    return "OK"

if __name__ == "__main__":
    pnl = pnl_portefeuille(rendements(prix_en_eur(get_prices())))
    duration, _ = duration_convexite(100, 0.03, 0.03, 10)   # obligation 10 ans comme proxy de l'ETF

    mesures = {
        "VaR 99 % 1 j filtrée (€)": var_filtree_demain(pnl),
        "ES 97,5 % 1 j (€)": var_es_historique(pnl, 0.975)[1],
        "Pire stress test (€)": -pd.read_csv("reports/stress.csv", index_col=0)["P&L (€)"].min(),
        "Exposition actions (€)": (POIDS["CAC 40"] + POIDS["S&P 500"]) * NOTIONNEL,
        "Exposition USD non couverte (€)": sum(POIDS[a] for a in ACTIFS_USD) * NOTIONNEL,
        "Sensibilité taux DV01 (€/pb)": duration * POIDS["Bund (ETF)"] * NOTIONNEL * 0.0001,
        "Concentration max par actif (%)": max(POIDS.values()) * 100,
    }

    res = pd.DataFrame({"Mesure": mesures, "Limite": LIMITES})
    res["Utilisation"] = res["Mesure"] / res["Limite"]
    res["Statut"] = res["Utilisation"].apply(statut)
    res.to_csv("reports/limites.csv")

    affichage = res.copy()
    affichage["Mesure"] = affichage["Mesure"].map("{:,.0f}".format)
    affichage["Limite"] = affichage["Limite"].map("{:,.0f}".format)
    affichage["Utilisation"] = affichage["Utilisation"].map("{:.0%}".format)
    print(affichage.to_string())

    alertes = res[res["Statut"] != "OK"]
    print(f"\n{len(alertes)} alerte(s) :" if len(alertes) else "\nAucune alerte.")
    for nom, ligne in alertes.iterrows():
        print(f"  [{ligne['Statut']}] {nom} : {ligne['Utilisation']:.0%} de la limite")