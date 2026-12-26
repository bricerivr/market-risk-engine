"""Module 2b — Couverture par put sur le CAC 40 et VaR en réévaluation complète."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from data import get_prices
from portfolio import prix_en_eur, rendements, pnl_portefeuille, POIDS, NOTIONNEL
from pricing import black_scholes
from risk import var_es_historique

T, R, MONEYNESS = 0.5, 0.025, 0.95   # put 6 mois, taux 2,5 %, strike à 95 % du spot

if __name__ == "__main__":
    prices_eur = prix_en_eur(get_prices())
    rets = rendements(prices_eur)
    pnl = pnl_portefeuille(rets)

    # Paramètres du put
    S0 = prices_eur["CAC 40"].iloc[-1]
    K = MONEYNESS * S0
    sigma = rets["CAC 40"].std() * np.sqrt(252)
    quantite = POIDS["CAC 40"] * NOTIONNEL / S0        # couvre les 3 M€ investis sur le CAC
    put0 = black_scholes(S0, K, T, R, sigma, "put")
    prime = quantite * put0["prix"]

    # Réévaluation complète : on revalorise le put dans chaque scénario historique
    S_scen = S0 * np.exp(rets["CAC 40"].values)
    put_scen = black_scholes(S_scen, K, T - 1 / 252, R, sigma, "put")["prix"]
    pnl_put = pd.Series(quantite * (put_scen - put0["prix"]), index=pnl.index)
    pnl_couvert = pnl + pnl_put

    # Comparaison
    lignes = []
    for nom, p in [("Sans couverture", pnl), ("Avec put", pnl_couvert)]:
        var99, _ = var_es_historique(p, 0.99)
        _, es975 = var_es_historique(p, 0.975)
        lignes.append({"Portefeuille": nom, "VaR 99% (€)": round(var99),
                       "ES 97,5% (€)": round(es975), "Pire jour (€)": round(p.min())})
    resultats = pd.DataFrame(lignes).set_index("Portefeuille")
    print(resultats.to_string())

    print(f"\nPrime payée : {prime:,.0f} € ({prime / NOTIONNEL:.2%} du portefeuille)")
    print(f"Coût du temps (thêta) : {quantite * put0['theta (par jour)']:,.0f} € par jour")
    print(f"Exposition CAC : 3 000 000 € → {3_000_000 + quantite * put0['delta'] * S0:,.0f} € après couverture (delta)")

    # Graphique des distributions de P&L
    plt.figure(figsize=(10, 5))
    plt.hist(pnl, bins=150, alpha=0.5, label="Sans couverture")
    plt.hist(pnl_couvert, bins=150, alpha=0.5, label="Avec put")
    plt.axvline(-resultats.iloc[0, 0], color="C0", linestyle="--")
    plt.axvline(-resultats.iloc[1, 0], color="C1", linestyle="--")
    plt.title("Distribution du P&L quotidien : effet de la couverture (VaR 99 % en pointillés)")
    plt.xlabel("P&L (€)"); plt.legend(); plt.tight_layout()
    plt.savefig("reports/couverture.png", dpi=150)
    print("\nGraphique enregistré : reports/couverture.png")