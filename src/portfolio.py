"""Module 1 — Portefeuille : valorisation en EUR, rendements, P&L, volatilité, corrélations."""
import numpy as np
import matplotlib.pyplot as plt
from data import get_prices

NOTIONNEL = 10_000_000  # 10 M€
POIDS = {"CAC 40": 0.30, "S&P 500": 0.30, "Or": 0.15, "Bund (ETF)": 0.25}
ACTIFS_USD = ["S&P 500", "Or"]

def prix_en_eur(prices):
    """Convertit les actifs cotés en USD en EUR (prix USD / taux EUR/USD)."""
    p = prices.copy()
    for actif in ACTIFS_USD:
        p[actif] = p[actif] / p["EUR/USD"]
    return p[list(POIDS)]

def rendements(prices_eur):
    """Rendements logarithmiques quotidiens."""
    return np.log(prices_eur / prices_eur.shift(1)).dropna()

def pnl_portefeuille(rets):
    """P&L quotidien en euros d'un portefeuille à poids constants."""
    poids = np.array(list(POIDS.values()))
    rets_simples = np.exp(rets) - 1
    return (rets_simples @ poids) * NOTIONNEL

if __name__ == "__main__":
    prices_eur = prix_en_eur(get_prices())
    rets = rendements(prices_eur)
    pnl = pnl_portefeuille(rets)

    vol_annuelle = rets.std() * np.sqrt(252)
    print("Volatilité annualisée par actif :\n", vol_annuelle.round(3))
    print(f"\nVolatilité du portefeuille : {pnl.std() / NOTIONNEL * np.sqrt(252):.2%}")
    print(f"Pire journée : {pnl.min():,.0f} €  le {pnl.idxmin().date()}")
    print("\nCorrélations :\n", rets.corr().round(2))

    fig, ax = plt.subplots(figsize=(10, 4))
    pnl.cumsum().plot(ax=ax, title="P&L cumulé du portefeuille (EUR)")
    plt.tight_layout()
    plt.savefig("reports/pnl_cumule.png", dpi=150)
    print("\nGraphique enregistré dans reports/pnl_cumule.png")