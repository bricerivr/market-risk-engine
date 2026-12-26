"""Module 2 — Valorisation : obligations (prix, duration, convexité) et options (Black-Scholes, grecques)."""
import numpy as np
from scipy.stats import norm

# ---------- Obligations ----------
def prix_obligation(nominal, coupon, taux, maturite, freq=1):
    """Prix = somme des flux actualisés (coupons + remboursement du nominal)."""
    t = np.arange(1, int(maturite * freq) + 1) / freq
    flux = np.full(len(t), nominal * coupon / freq)
    flux[-1] += nominal
    return np.sum(flux / (1 + taux / freq) ** (t * freq))

def duration_convexite(nominal, coupon, taux, maturite, freq=1, h=0.0001):
    """Duration modifiée et convexité par différences finies (choc de taux de 1 point de base)."""
    p0 = prix_obligation(nominal, coupon, taux, maturite, freq)
    p_up = prix_obligation(nominal, coupon, taux + h, maturite, freq)
    p_down = prix_obligation(nominal, coupon, taux - h, maturite, freq)
    duration = (p_down - p_up) / (2 * p0 * h)
    convexite = (p_up + p_down - 2 * p0) / (p0 * h ** 2)
    return duration, convexite

# ---------- Options (Black-Scholes) ----------
def black_scholes(S, K, T, r, sigma, type_="call"):
    """Prix et grecques d'une option européenne."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if type_ == "call":
        prix = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    else:
        prix = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100  # pour +1 point de volatilité
    return {"prix": prix, "delta": delta, "gamma": gamma, "vega": vega, "theta (par jour)": theta}

if __name__ == "__main__":
    # OAT 10 ans, coupon 3 %, taux de marché 3,2 %, nominal 1 M€
    p = prix_obligation(1_000_000, 0.03, 0.032, 10)
    d, c = duration_convexite(1_000_000, 0.03, 0.032, 10)
    print(f"OAT 10 ans — prix : {p:,.0f} €  |  duration modifiée : {d:.2f}  |  convexité : {c:.1f}")
    choc = 0.01
    approx = p * (-d * choc + 0.5 * c * choc ** 2)
    reel = prix_obligation(1_000_000, 0.03, 0.032 + choc, 10) - p
    print(f"Taux +100 pb → variation estimée (duration + convexité) : {approx:,.0f} €  |  réelle : {reel:,.0f} €")

    # Put de protection sur le CAC 40 : spot 8 000, strike 7 600, 6 mois, vol 18 %, taux 2,5 %
    put = black_scholes(S=8000, K=7600, T=0.5, r=0.025, sigma=0.18, type_="put")
    print("\nPut CAC 40 (K=7 600, 6 mois) :")
    for k, v in put.items():
        print(f"  {k:<16} {v:,.4f}")