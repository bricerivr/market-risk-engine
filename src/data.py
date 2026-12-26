"""Module 1 — Données de marché : téléchargement et préparation des prix."""
import yfinance as yf

# Portefeuille multi-actifs : actions, change, matière première, obligations (via ETF)
TICKERS = {
    "CAC 40": "^FCHI",
    "S&P 500": "^GSPC",
    "EUR/USD": "EURUSD=X",
    "Or": "GC=F",
    "Bund (ETF)": "EXX6.DE",
}

def get_prices(start="2015-01-01"):
    """Télécharge les prix de clôture ajustés (lignes = dates, colonnes = actifs)."""
    data = yf.download(list(TICKERS.values()), start=start, auto_adjust=True, progress=False)["Close"]
    data = data.rename(columns={v: k for k, v in TICKERS.items()})
    return data.ffill().dropna()

if __name__ == "__main__":
    prices = get_prices()
    print(prices.tail())
    print(f"\n{len(prices)} jours de données, du {prices.index[0].date()} au {prices.index[-1].date()}")
