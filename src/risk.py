"""Module 3 — Mesures de risque : VaR et Expected Shortfall (historique, paramétrique, Monte-Carlo)."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from data import get_prices
from portfolio import prix_en_eur, rendements, pnl_portefeuille, POIDS, NOTIONNEL

def var_es_historique(pnl, alpha):
    """VaR et ES à partir de la distribution réelle des P&L passés."""
    var = -np.percentile(pnl, (1 - alpha) * 100)
    es = -pnl[pnl <= -var].mean()
    return var, es

def var_es_parametrique(pnl, alpha):
    """VaR et ES en supposant des P&L de loi normale."""
    mu, sigma = pnl.mean(), pnl.std()
    z = norm.ppf(1 - alpha)
    var = -(mu + z * sigma)
    es = -(mu - sigma * norm.pdf(z) / (1 - alpha))
    return var, es

def var_es_monte_carlo(rets, alpha, n_sim=100_000, seed=42):
    """VaR et ES en simulant des scénarios corrélés (loi normale multivariée)."""
    rng = np.random.default_rng(seed)
    sims = rng.multivariate_normal(rets.mean(), rets.cov(), size=n_sim)
    poids = np.array(list(POIDS.values()))
    pnl_sim = ((np.exp(sims) - 1) @ poids) * NOTIONNEL
    return var_es_historique(pd.Series(pnl_sim), alpha)

if __name__ == "__main__":
    rets = rendements(prix_en_eur(get_prices()))
    pnl = pnl_portefeuille(rets)

    lignes = []
    for nom, f in [("Historique", lambda a: var_es_historique(pnl, a)),
                   ("Paramétrique", lambda a: var_es_parametrique(pnl, a)),
                   ("Monte-Carlo", lambda a: var_es_monte_carlo(rets, a))]:
        var99, _ = f(0.99)
        _, es975 = f(0.975)
        lignes.append({"Méthode": nom, "VaR 99% 1j (€)": round(var99), "ES 97,5% 1j (€)": round(es975)})

    resultats = pd.DataFrame(lignes).set_index("Méthode")
    resultats["VaR 99% 10j (€)"] = (resultats["VaR 99% 1j (€)"] * np.sqrt(10)).round()
    print(resultats.to_string())
    resultats.to_csv("reports/var_es.csv")