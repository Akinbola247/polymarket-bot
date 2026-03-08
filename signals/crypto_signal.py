"""
Crypto Signal — CoinGecko Integration
=======================================
No API key required for basic use.
Free tier: ~30 requests/minute, no daily cap.

Detects bullish/bearish momentum for crypto prediction markets.
Caches prices for 5 minutes to avoid hammering the API.

Graceful degradation: returns 0.5 (neutral) on any error.
"""

import asyncio
import time
from typing import Dict, Optional
from loguru import logger

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

CACHE_TTL = 300  # 5 minutes

# Map common names/tickers to CoinGecko IDs
COIN_ID_MAP = {
    "bitcoin": "bitcoin", "btc": "bitcoin",
    "ethereum": "ethereum", "eth": "ethereum",
    "solana": "solana", "sol": "solana",
    "cardano": "cardano", "ada": "cardano",
    "xrp": "ripple", "ripple": "ripple",
    "dogecoin": "dogecoin", "doge": "dogecoin",
    "polygon": "matic-network", "matic": "matic-network",
    "chainlink": "chainlink", "link": "chainlink",
    "avalanche": "avalanche-2", "avax": "avalanche-2",
    "polkadot": "polkadot", "dot": "polkadot",
    "uniswap": "uniswap", "uni": "uniswap",
    "litecoin": "litecoin", "ltc": "litecoin",
    "binance": "binancecoin", "bnb": "binancecoin",
}


class CryptoSignal:
    """
    Fetches price momentum from CoinGecko for crypto markets.

    Signal logic:
    - Strong upward momentum → pushes prior toward YES for "will hit price X" markets
    - Strong downward momentum → pushes prior toward NO
    - Flat/sideways → neutral 0.5
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and HTTPX_AVAILABLE
        self._cache: Dict[str, dict] = {}
        if self.enabled:
            logger.info("CryptoSignal: Enabled (CoinGecko — no API key needed)")
        else:
            logger.info("CryptoSignal: Disabled")

    async def get_signal(self, question: str) -> float:
        """
        Get momentum signal for a crypto market question.

        Returns:
            0.5 = neutral
            >0.5 = bullish momentum (favours YES on price-up questions)
            <0.5 = bearish momentum
        """
        if not self.enabled:
            return 0.5

        coin_id = self._detect_coin(question)
        if not coin_id:
            return 0.5

        data = await self._fetch_price_data(coin_id)
        if not data:
            return 0.5

        signal = self._compute_momentum_signal(data, question)
        logger.info(f"₿  Crypto signal: {coin_id} | "
                   f"price=${data.get('current_price', 0):,.0f} "
                   f"24h={data.get('price_change_24h', 0):+.1f}% → signal={signal:.3f}")
        return signal

    async def get_price(self, coin: str) -> Optional[float]:
        """Get current price for a coin. Returns None on error."""
        coin_id = COIN_ID_MAP.get(coin.lower())
        if not coin_id:
            return None
        data = await self._fetch_price_data(coin_id)
        return data.get("current_price") if data else None

    # ── Internal ──────────────────────────────────────────────────────────────

    async def _fetch_price_data(self, coin_id: str) -> Optional[Dict]:
        """Fetch price data with 5-minute cache."""
        # Check cache
        cached = self._cache.get(coin_id)
        if cached and time.time() - cached["timestamp"] < CACHE_TTL:
            return cached["data"]

        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                response = await client.get(
                    "https://api.coingecko.com/api/v3/coins/markets",
                    params={
                        "vs_currency": "usd",
                        "ids": coin_id,
                        "price_change_percentage": "1h,24h,7d",
                    }
                )

                if response.status_code == 429:
                    logger.debug("CoinGecko rate limited — returning neutral")
                    return None

                if response.status_code != 200:
                    return None

                coins = response.json()
                if not coins:
                    return None

                coin = coins[0]
                data = {
                    "current_price": coin.get("current_price", 0),
                    "price_change_1h":  coin.get("price_change_percentage_1h_in_currency", 0) or 0,
                    "price_change_24h": coin.get("price_change_percentage_24h", 0) or 0,
                    "price_change_7d":  coin.get("price_change_percentage_7d_in_currency", 0) or 0,
                    "volume_24h": coin.get("total_volume", 0) or 0,
                    "market_cap": coin.get("market_cap", 0) or 0,
                }

                self._cache[coin_id] = {"data": data, "timestamp": time.time()}
                return data

        except asyncio.TimeoutError:
            logger.debug(f"CoinGecko timeout for {coin_id}")
            return None
        except Exception as e:
            logger.debug(f"CoinGecko error: {e}")
            return None

    def _compute_momentum_signal(self, data: Dict, question: str) -> float:
        """
        Convert price momentum into a directional signal.

        Combines 1h, 24h, 7d momentum with decreasing weights.
        Adjusts direction based on whether question asks about price going UP or DOWN.
        """
        ch_1h  = float(data.get("price_change_1h", 0))
        ch_24h = float(data.get("price_change_24h", 0))
        ch_7d  = float(data.get("price_change_7d", 0))

        # Weighted momentum score: recent matters more
        momentum = (ch_1h * 0.5) + (ch_24h * 0.35) + (ch_7d * 0.15)

        # Normalize: ±20% change maps to ±0.15 signal shift
        normalized = momentum / 20.0
        normalized = max(-0.15, min(0.15, normalized))

        # Detect if market is bearish question ("will X drop below Y?")
        question_lower = question.lower()
        bearish_question = any(w in question_lower for w in
                               ["below", "drop", "fall", "crash", "under", "less than"])

        if bearish_question:
            normalized = -normalized  # Flip: bearish momentum = YES for drop questions

        signal = 0.5 + normalized
        return round(float(signal), 4)

    def _detect_coin(self, question: str) -> Optional[str]:
        """Detect which cryptocurrency a market question is about."""
        question_lower = question.lower()
        for keyword, coin_id in COIN_ID_MAP.items():
            if keyword in question_lower:
                return coin_id

        # Check for price patterns like "$50k", "$100,000"
        import re
        if re.search(r'\$[\d,]+[km]?', question_lower):
            # Generic crypto price question without clear coin — try Bitcoin as default
            if "crypto" in question_lower or "coin" in question_lower:
                return "bitcoin"

        return None
