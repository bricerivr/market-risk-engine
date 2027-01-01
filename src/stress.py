"""Module 5 — Stress tests : scénarios historiques et hypothétiques."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from data import TICKERS, get_prices
from portfolio import prix_en_eur, rendements, pnl_portefeuille, POIDS, NOTIONNEL, ACTIFS_USD
from pricing import prix_obligation
from risk import var_es_historique

HISTORIQUES = {
    "Lehman 2008": ("2008-09-12", "2008-10-10"),
    "Dette souveraine 2011": ("2011-07-01", "2011-09-22"),
    "Covid 2020": ("2020-02-19", "2020-03-18"),
    "Choc de taux 2022": ("2022-01-03", "2022-10-14"),
}

def choc_taux(delta_taux, taux=0.03, maturite=10):
    """Variation de prix d'une obligation 10 ans pour un choc de taux (réévaluation complète, module 2)."""
    return prix_obligation(100, taux, taux + delta_taux, maturite) / prix_obligation(100, taux, taux, maturite) - 1

# Chocs en devise locale ; "EUR/USD" = variation du taux de change (+ = l'euro monte, le dollar baisse)
HYPOTHETIQUES = {
    "Krach actions −30 %": {"CAC 40": -0.30, "S&P 500": -0.30, "Or": 0.05, "Bund (ETF)": 0.03, "EUR/USD": 0.0},
    "Taux +200 pb": {"CAC 40": -0.10, "S&P 500": -0.10, "Or": -0.05, "Bund (ETF)": choc_taux(0.02), "EUR/USD": 0.0},
    "Stagflation": {"CAC 40": -0.20, "S&P 500": -0.20, "Or": 0.10, "Bund (ETF)": choc_taux(0.015), "EUR/USD": -0.10},
    "Dollar −15 %": {"CAC 40": 0.0, "S&P 500": 0.0, "Or": 0.0, "Bund (ETF)": 0.0, "EUR/USD": 0.15},
}

def prix_longs(start="2007-01-01"):
    """Historique long pour rejouer 2008 (sans dropna : un actif peut manquer sur les vieilles périodes)."""
    data = yf.download(list(TICKERS.values()), start=start, auto_adjust=True, progress=False)["Close"]
    return data.rename(columns={v: k for k, v in TICKERS.items()}).ffill()

def pnl_historique(prices_eur, debut, fin):
    """P&L du portefeuille actuel s'il avait été détenu pendant la crise."""
    periode = prices_eur.loc[debut:fin]
    if periode.empty or periode.iloc[0].isna().any():
        return np.nan                                  # un actif n'existait pas encore
    perf = periode.iloc[-1] / periode.iloc[0] - 1
    return sum(POIDS[a] * perf[a] for a in POIDS) * NOTIONNEL

def pnl_hypothetique(chocs):
    """P&L instantané ; les actifs en dollars subissent aussi le choc de change."""
    pnl = 0
    for actif, poids in POIDS.items():
        r = chocs[actif]
        if actif in ACTIFS_USD:
            r = (1 + r) / (1 + chocs["EUR/USD"]) - 1
        pnl += poids * NOTIONNEL * r
    return pnl

if __name__ == "__main__":
    pnl = pnl_portefeuille(rendements(prix_en_eur(get_prices())))
    var10 = var_es_historique(pnl, 0.99)[0] * np.sqrt(10)

    prices_eur = prix_en_eur(prix_longs())
    lignes = []
    for nom, (debut, fin) in HISTORIQUES.items():
        lignes.append({"Scénario": nom, "Type": "Historique", "P&L (€)": pnl_historique(prices_eur, debut, fin)})
    for nom, chocs in HYPOTHETIQUES.items():
        lignes.append({"Scénario": nom, "Type": "Hypothétique", "P&L (€)": pnl_hypothetique(chocs)})

    res = pd.DataFrame(lignes).set_index("Scénario")
    res["% du portefeuille"] = (res["P&L (€)"] / NOTIONNEL * 100).round(1)
    res["× VaR 10 j"] = (-res["P&L (€)"] / var10).round(1)
    res["P&L (€)"] = res["P&L (€)"].round()
    print(res.to_string())
    print(f"\nVaR 99 % à 10 jours (historique) : {var10:,.0f} €")
    if res["P&L (€)"].isna().any():
        print("NaN = un actif n'avait pas encore de données sur cette période.")
    res.to_csv("reports/stress.csv")

    valeurs = res["P&L (€)"].fillna(0)
    plt.figure(figsize=(10, 5))
    plt.barh(res.index, valeurs, color=["C3" if v < 0 else "C2" for v in valeurs])
    plt.axvline(-var10, color="black", linestyle="--", label="−VaR 99 % à 10 jours")
    plt.title("Stress tests : P&L du portefeuille de 10 M€ par scénario")
    plt.xlabel("P&L (€)"); plt.legend(); plt.tight_layout()
    plt.savefig("reports/stress.png", dpi=150)
    print("Graphique enregistré : reports/stress.png")