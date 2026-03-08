"""
Signal Aggregator
==================
Combines all external signals (news, crypto, sports, social)
into a single weighted prior probability for the Bayesian engine.

Each signal returns 0.0-1.0:
  0.5 = neutral (no information)
  >0.5 = favours YES
  <0.5 = favours NO

The aggregator weights signals by:
1. Signal type relevance (crypto signal useless for political market)
2. Signal confidence (how far from 0.5 it is)
3. Configured weights in .env

Final output: a single prior float fed into BayesianEngine.update_belief()
instead of the default 0.5.
"""

import asyncio
from typing import Dict, Optional
from loguru import logger

from signals.news_signal import NewsSignal
from signals.crypto_signal import CryptoSignal
from signals.sports_signal import SportsSignal
from signals.social_signal import SocialSignal


# Keywords for auto-detecting market type
CRYPTO_KEYWORDS = {
    "bitcoin", "btc", "ethereum", "eth", "crypto", "solana", "sol",
    "dogecoin", "doge", "xrp", "ripple", "bnb", "binance", "polygon",
    "matic", "chainlink", "link", "avalanche", "avax", "defi", "nft",
    "blockchain", "coinbase", "altcoin", "stablecoin"
}

SPORTS_KEYWORDS = {
    "nba", "nfl", "nhl", "mlb", "soccer", "football", "basketball",
    "baseball", "hockey", "tennis", "wimbledon", "super bowl", "playoffs",
    "championship", "world series", "stanley cup", "premier league",
    "champions league", "world cup", "olympic"
}

POLITICAL_KEYWORDS = {
    "trump", "biden", "election", "president", "congress", "senate",
    "democrat", "republican", "vote", "bill", "law", "policy", "supreme court",
    "fed", "federal reserve", "interest rate", "inflation", "recession",
    "war", "ukraine", "russia", "china", "tariff", "sanction"
}


class SignalAggregator:
    """
    Orchestrates all signal sources and produces a combined prior.

    Usage:
        aggregator = SignalAggregator(config)
        prior = await aggregator.get_prior(question, current_ev)
        # Use prior in BayesianEngine instead of 0.5
    """

    def __init__(self, config):
        self.config = config

        # Initialise all signal sources
        self.news    = NewsSignal(
            api_key=getattr(config, "news_api_key", ""),
            enabled=getattr(config, "news_enabled", False)
        )
        self.crypto  = CryptoSignal(
            enabled=getattr(config, "crypto_signal_enabled", True)
        )
        self.sports  = SportsSignal(
            api_key=getattr(config, "sports_api_key", ""),
            enabled=getattr(config, "sports_signal_enabled", False)
        )
        self.social  = SocialSignal(
            enabled=getattr(config, "social_signal_enabled", True)
        )

        logger.info("SignalAggregator ready | Sources: "
                   f"News={'✅' if self.news.enabled else '❌'} | "
                   f"Crypto={'✅' if self.crypto.enabled else '❌'} | "
                   f"Sports={'✅' if self.sports.enabled else '❌'} | "
                   f"Social={'✅' if self.social.enabled else '❌'}")

    async def get_prior(self, question: str, current_ev: float = 0.0) -> float:
        """
        Get combined prior probability for a market question.

        Fetches relevant signals concurrently, weights them by
        relevance and confidence, returns a single float.

        Args:
            question: The market question text
            current_ev: Current EV (used by news signal to decide if worth fetching)

        Returns:
            Prior probability 0.0-1.0 (0.5 = no information)
        """
        market_type = self._detect_market_type(question)

        # Run relevant signals concurrently for speed
        tasks = {}

        # News: always try if enabled (for any market type)
        if self.news.enabled:
            tasks["news"] = self.news.get_signal(question, current_ev)

        # Crypto: only for crypto markets
        if self.crypto.enabled and market_type == "crypto":
            tasks["crypto"] = self.crypto.get_signal(question)

        # Sports: only for sports markets
        if self.sports.enabled and market_type == "sports":
            tasks["sports"] = self.sports.get_signal(question)

        # Social: for any market with recognised keywords
        if self.social.enabled and market_type in ("crypto", "politics", "sports"):
            tasks["social"] = self.social.get_signal(question)

        if not tasks:
            return 0.5

        # Fetch all signals concurrently with timeout safety
        results = {}
        try:
            gathered = await asyncio.gather(
                *tasks.values(),
                return_exceptions=True
            )
            for name, result in zip(tasks.keys(), gathered):
                if isinstance(result, Exception):
                    logger.debug(f"Signal {name} failed: {result}")
                    results[name] = 0.5
                else:
                    results[name] = float(result)
        except Exception as e:
            logger.debug(f"Signal aggregation error: {e}")
            return 0.5

        # Combine signals into weighted prior
        prior = self._combine_signals(results, market_type, question)

        if prior != 0.5:
            logger.debug(f"Prior: {prior:.3f} | signals={results} | type={market_type}")

        return prior

    def _combine_signals(self, signals: Dict[str, float],
                          market_type: str, question: str) -> float:
        """
        Weighted combination of all signals.

        Weights by signal type and confidence (distance from 0.5).
        Neutral signals (0.5) contribute zero weight.
        """
        # Base weights per signal type
        WEIGHTS = {
            "news":   1.5,   # News is most directly relevant
            "crypto": 2.0,   # Crypto price data is very precise
            "sports": 2.0,   # Sports stats are objective
            "social": 0.8,   # Social sentiment is noisy
        }

        weighted_sum = 0.0
        total_weight = 0.0

        for name, value in signals.items():
            confidence = abs(value - 0.5)  # 0 = neutral, 0.5 = max confidence
            if confidence < 0.01:          # Ignore near-neutral signals
                continue

            base_weight = WEIGHTS.get(name, 1.0)
            effective_weight = base_weight * confidence

            weighted_sum += value * effective_weight
            total_weight += effective_weight

        if total_weight == 0:
            return 0.5

        combined = weighted_sum / total_weight

        # Final dampening: external signals shift the prior by max ±15%
        # This keeps the Bayesian update in the driver's seat
        max_shift = 0.15
        prior = 0.5 + max(min(combined - 0.5, max_shift), -max_shift)

        return round(float(prior), 4)

    def _detect_market_type(self, question: str) -> str:
        """Classify market into crypto / sports / politics / general."""
        q = question.lower()

        crypto_hits   = sum(1 for k in CRYPTO_KEYWORDS if k in q)
        sports_hits   = sum(1 for k in SPORTS_KEYWORDS if k in q)
        politics_hits = sum(1 for k in POLITICAL_KEYWORDS if k in q)

        if crypto_hits >= sports_hits and crypto_hits >= politics_hits and crypto_hits > 0:
            return "crypto"
        if sports_hits >= politics_hits and sports_hits > 0:
            return "sports"
        if politics_hits > 0:
            return "politics"
        return "general"

    def status(self) -> Dict:
        """Return current status of all signal sources."""
        return {
            "news_enabled": self.news.enabled,
            "news_requests_remaining": self.news.get_requests_remaining(),
            "crypto_enabled": self.crypto.enabled,
            "sports_enabled": self.sports.enabled,
            "social_enabled": self.social.enabled,
        }
