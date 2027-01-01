"""Tests automatiques : on vérifie le moteur sur des résultats connus à l'avance."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from pricing import prix_obligation, duration_convexite, black_scholes
from risk import var_es_historique, var_es_parametrique
from backtest import var_glissante, feu_bale
from backtest import test_kupiec as kupiec

# ---------- Valorisation ----------
def test_obligation_au_pair():
    """Coupon = taux de marché → le prix est égal au nominal."""
    assert prix_obligation(1_000_000, 0.03, 0.03, 10) == pytest.approx(1_000_000)

def test_duration_zero_coupon():
    """La duration modifiée d'un zéro-coupon vaut T / (1 + taux)."""
    d, _ = duration_convexite(100, 0.0, 0.03, 10)
    assert d == pytest.approx(10 / 1.03, rel=1e-4)

def test_parite_call_put():
    """Parité call-put : C − P = S − K·e^(−rT)."""
    S, K, T, r, s = 8000, 7600, 0.5, 0.025, 0.18
    c = black_scholes(S, K, T, r, s, "call")["prix"]
    p = black_scholes(S, K, T, r, s, "put")["prix"]
    assert c - p == pytest.approx(S - K * np.exp(-r * T))

def test_deltas():
    """Le delta d'un call est entre 0 et 1, celui d'un put entre −1 et 0."""
    assert 0 < black_scholes(8000, 7600, 0.5, 0.025, 0.18, "call")["delta"] < 1
    assert -1 < black_scholes(8000, 7600, 0.5, 0.025, 0.18, "put")["delta"] < 0

# ---------- VaR et ES ----------
@pytest.fixture
def pnl_normal():
    """Un million de P&L de loi normale centrée réduite : on connaît la vraie VaR."""
    return pd.Series(np.random.default_rng(0).standard_normal(1_000_000))

def test_var_historique_loi_normale(pnl_normal):
    var, _ = var_es_historique(pnl_normal, 0.99)
    assert var == pytest.approx(norm.ppf(0.99), abs=0.02)        # ≈ 2,326

def test_es_parametrique_loi_normale(pnl_normal):
    _, es = var_es_parametrique(pnl_normal, 0.975)
    assert es == pytest.approx(norm.pdf(norm.ppf(0.025)) / 0.025, abs=0.01)   # ≈ 2,338

def test_es_superieure_a_var(pnl_normal):
    var, es = var_es_historique(pnl_normal, 0.99)
    assert es > var

# ---------- Backtesting ----------
def test_kupiec_exactement_1_pourcent():
    """10 dépassements sur 1 000 jours = exactement 1 % → le modèle n'est pas rejeté."""
    exc = pd.Series([True] * 10 + [False] * 990)
    _, p_value = kupiec(exc)
    assert p_value == pytest.approx(1.0)

def test_feux_bale():
    assert feu_bale(4) == "VERT" and feu_bale(5) == "JAUNE" and feu_bale(10) == "ROUGE"

def test_pas_de_biais_d_anticipation():
    """La VaR du dernier jour ne doit pas changer si on modifie la perte de ce même jour."""
    pnl = pd.Series(np.random.default_rng(1).standard_normal(500))
    var_avant = var_glissante(pnl, "historique").iloc[-1]
    pnl.iloc[-1] = -1_000                      # on invente une perte énorme le dernier jour
    var_apres = var_glissante(pnl, "historique").iloc[-1]
    assert var_avant == var_apres