"""Module 4 — Backtesting de la VaR : dépassements, tests de Kupiec et Christoffersen, feux tricolores de Bâle."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, chi2
from scipy.special import xlogy
from data import get_prices
from portfolio import prix_en_eur, rendements, pnl_portefeuille

ALPHA, FENETRE = 0.99, 250

def var_glissante(pnl, methode):
    """VaR 99 % calculée chaque jour sur les 250 jours précédents (shift : on ne regarde jamais le jour testé)."""
    fen = pnl.rolling(FENETRE)
    if methode == "historique":
        var = -fen.quantile(1 - ALPHA)
    else:
        var = -(fen.mean() + norm.ppf(1 - ALPHA) * fen.std())
    return var.shift(1).dropna()

LAMBDA = 0.94

def vol_ewma(pnl):
    """Volatilité EWMA (RiskMetrics) : celle du jour t est estimée avec les données jusqu'à t-1."""
    variance = pnl.pow(2).ewm(alpha=1 - LAMBDA, adjust=False).mean()
    return np.sqrt(variance).shift(1)

def var_filtree(pnl):
    """Simulation historique filtrée : chocs standardisés × volatilité actuelle."""
    sigma = vol_ewma(pnl)
    z = pnl / sigma                                   # chocs standardisés
    q = z.rolling(FENETRE).quantile(1 - ALPHA)        # 1 % pire des chocs
    return (-(q.shift(1) * sigma)).dropna()           # rien après t-1

def test_kupiec(exceptions, p=1 - ALPHA):
    """Le nombre de dépassements est-il cohérent avec 1 % ? (rapport de vraisemblance, loi du khi-deux à 1 degré de liberté)"""
    n, x = len(exceptions), exceptions.sum()
    lr = -2 * (xlogy(n - x, 1 - p) + xlogy(x, p) - xlogy(n - x, 1 - x / n) - xlogy(x, x / n))
    return lr, 1 - chi2.cdf(lr, 1)

def test_christoffersen(exceptions):
    """Les dépassements sont-ils indépendants, ou arrivent-ils en grappes ?"""
    e = exceptions.astype(int).values
    prev, cur = e[:-1], e[1:]
    n00 = np.sum((prev == 0) & (cur == 0)); n01 = np.sum((prev == 0) & (cur == 1))
    n10 = np.sum((prev == 1) & (cur == 0)); n11 = np.sum((prev == 1) & (cur == 1))
    pi0 = n01 / (n00 + n01)
    pi1 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    log_l0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    log_l1 = xlogy(n00, 1 - pi0) + xlogy(n01, pi0) + xlogy(n10, 1 - pi1) + xlogy(n11, pi1)
    lr = -2 * (log_l0 - log_l1)
    return lr, 1 - chi2.cdf(lr, 1)

def feu_bale(nb):
    return "VERT" if nb <= 4 else ("JAUNE" if nb <= 9 else "ROUGE")

if __name__ == "__main__":
    pnl = pnl_portefeuille(rendements(prix_en_eur(get_prices())))

    lignes, vars_ = [], {}
        for methode in ["historique", "paramétrique", "filtrée (EWMA)"]:
        var = var_filtree(pnl) if methode.startswith("filtrée") else var_glissante(pnl, methode)
        vars_[methode] = var
        p = pnl.loc[var.index]
        exc = p < -var
        _, pv_k = test_kupiec(exc)
        _, pv_c = test_christoffersen(exc)
        glissant = exc.rolling(FENETRE).sum()
        lignes.append({"Méthode": methode,
                       "Jours testés": len(exc),
                       "Dépassements": int(exc.sum()),
                       "Attendus (1 %)": round(len(exc) * (1 - ALPHA), 1),
                       "Kupiec p-value": round(pv_k, 3),
                       "Christoffersen p-value": round(pv_c, 3),
                       "250 derniers jours": int(exc.iloc[-FENETRE:].sum()),
                       "Feu Bâle actuel": feu_bale(exc.iloc[-FENETRE:].sum()),
                       "Pire fenêtre 250 j": int(glissant.max()),
                       "Fin pire fenêtre": glissant.idxmax().date()})
    res = pd.DataFrame(lignes).set_index("Méthode")
    print(res.T.to_string())
    res.to_csv("reports/backtest.csv")

    # Graphique : P&L, VaR et dépassements
    var_h = vars_["historique"]
    p = pnl.loc[var_h.index]
    exc = p < -var_h
    plt.figure(figsize=(12, 5))
    plt.plot(p.index, p, lw=0.5, color="grey", label="P&L quotidien")
    plt.plot(var_h.index, -var_h, color="C3", label="−VaR 99 % historique")
    plt.plot(vars_["paramétrique"].index, -vars_["paramétrique"], color="C0", label="−VaR 99 % paramétrique")
    plt.plot(vars_["filtrée (EWMA)"].index, -vars_["filtrée (EWMA)"], color="C2", label="−VaR 99 % filtrée (EWMA)")
    plt.scatter(p.index[exc], p[exc], color="red", s=12, zorder=3, label="Dépassements (historique)")
    plt.title("Backtesting de la VaR 99 % à 1 jour (fenêtre glissante de 250 jours)")
    plt.ylabel("€"); plt.legend(); plt.tight_layout()
    plt.savefig("reports/backtest.png", dpi=150)
    print("\nGraphique enregistré : reports/backtest.png")