"""Bot configuration with all tunable parameters."""
from dataclasses import dataclass, field


@dataclass
class BotConfig:
    # ── API Credentials (Polymarket) ──────────────────────────────────────────
    api_key: str = ""
    api_secret: str = ""
    api_passphrase: str = ""
    private_key: str = ""

    # ── Mode ──────────────────────────────────────────────────────────────────
    paper_trading: bool = True  # ALWAYS start with paper trading!

    # ── LMSR Parameters (Doc 1) ───────────────────────────────────────────────
    liquidity_param: float = 100_000
    inefficiency_threshold: float = 0.04

    # ── Bayesian Parameters (Doc 2) ───────────────────────────────────────────
    kelly_fraction: float = 0.25   # NEVER use 1.0 on 5-min markets (Doc 2)

    # ── Trading Limits ────────────────────────────────────────────────────────
    min_ev_threshold: float = 0.05
    max_position_usd: float = 500.0
    min_trade_usd: float = 10.0
    initial_bankroll: float = 10_000.0

    # ── Market Filters ────────────────────────────────────────────────────────
    market_category: str = "all"
    min_liquidity: float = 5_000.0

    # ── Timing ────────────────────────────────────────────────────────────────
    scan_interval_seconds: int = 30

    # ── Signal API Keys ───────────────────────────────────────────────────────

    # NewsAPI (newsapi.org) — free: 100 req/day
    news_api_key: str = ""
    news_enabled: bool = False      # Auto-enabled when key is set in main.py

    # API-Sports (api-sports.io) — free: 100 req/day
    sports_api_key: str = ""
    sports_signal_enabled: bool = False  # Auto-enabled when key is set

    # CoinGecko — no API key needed, always available
    crypto_signal_enabled: bool = True

    # Reddit — no API key needed, always available
    social_signal_enabled: bool = True
