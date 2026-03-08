"""
Polymarket Market Scanner
Fetches active markets and prices from Polymarket's CLOB API.
Update cycle latency target: ~828ms avg, ~1776ms p99 (Doc 2, Table)
"""

import asyncio
import httpx
import time
from typing import List, Dict, Optional
from loguru import logger
from utils.config import BotConfig


POLYMARKET_GAMMA_API = "https://gamma-api.polymarket.com"
POLYMARKET_CLOB_API = "https://clob.polymarket.com"

CATEGORY_TAGS = {
    "politics": ["Politics", "Elections", "Government"],
    "crypto": ["Crypto", "Bitcoin", "Ethereum", "DeFi"],
    "sports": ["Sports", "NBA", "NFL", "Soccer", "Tennis"],
    "all": []
}


class MarketScanner:
    """
    Fetches and filters Polymarket markets.
    Targets the latency budget from Doc 2:
      - Data ingestion (API/websocket): avg 120ms, p99 340ms
    """

    def __init__(self, config: BotConfig):
        self.config = config
        self.client = httpx.AsyncClient(timeout=10.0)
        self._market_cache: List[Dict] = []
        self._cache_time: float = 0
        self._cache_ttl: int = 60  # Refresh markets every 60s

    async def fetch_active_markets(self, limit: int = 100) -> List[Dict]:
        """
        Fetch active markets from Polymarket Gamma API.
        Filters by category, liquidity, and close date.
        """
        # Use cache if fresh
        if time.time() - self._cache_time < self._cache_ttl and self._market_cache:
            return self._market_cache

        start_ms = time.time() * 1000

        try:
            params = {
                "active": "true",
                "closed": "false",
                "limit": limit,
                "order": "volume24hr",
                "ascending": "false",
            }

            # Add category filter if specified
            category = self.config.market_category
            if category and category != "all":
                tags = CATEGORY_TAGS.get(category, [])
                if tags:
                    params["tag_slug"] = tags[0].lower()

            response = await self.client.get(
                f"{POLYMARKET_GAMMA_API}/markets",
                params=params
            )
            response.raise_for_status()
            markets = response.json()

            # Filter by minimum liquidity
            filtered = []
            for m in markets:
                try:
                    liquidity = float(m.get("liquidityNum", m.get("liquidity", 0)) or 0)
                    if liquidity >= self.config.min_liquidity:
                        filtered.append(m)
                except (ValueError, TypeError):
                    continue

            elapsed_ms = (time.time() * 1000) - start_ms
            logger.debug(f"Fetched {len(filtered)} markets (liquidity≥${self.config.min_liquidity:,.0f}) "
                        f"in {elapsed_ms:.0f}ms")

            self._market_cache = filtered
            self._cache_time = time.time()
            return filtered

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching markets: {e.response.status_code}")
            return self._market_cache  # Return stale cache on error
        except Exception as e:
            logger.error(f"Error fetching markets: {e}")
            return self._market_cache

    async def get_market_prices(self, condition_id: str) -> Optional[Dict[str, float]]:
        """
        Get current YES/NO prices for a market from CLOB.
        Target: <120ms avg (Doc 2 data ingestion target)
        """
        try:
            start_ms = time.time() * 1000

            response = await self.client.get(
                f"{POLYMARKET_CLOB_API}/book",
                params={"token_id": condition_id}
            )

            if response.status_code == 404:
                return None
            response.raise_for_status()

            book = response.json()
            elapsed_ms = (time.time() * 1000) - start_ms

            # Parse order book for mid prices
            bids = book.get("bids", [])
            asks = book.get("asks", [])

            if not bids and not asks:
                return None

            best_bid = float(bids[0]["price"]) if bids else 0.01
            best_ask = float(asks[0]["price"]) if asks else 0.99
            mid_price = (best_bid + best_ask) / 2

            # Clamp to valid probability range
            yes_price = max(0.01, min(0.99, mid_price))
            no_price = 1.0 - yes_price

            logger.debug(f"Price fetch {condition_id[:12]} | "
                        f"YES={yes_price:.3f} NO={no_price:.3f} | {elapsed_ms:.0f}ms")

            return {"YES": yes_price, "NO": no_price, "bid": best_bid, "ask": best_ask}

        except Exception as e:
            logger.debug(f"Price fetch failed for {condition_id[:12]}: {e}")
            return None

    async def get_market_by_id(self, condition_id: str) -> Optional[Dict]:
        """Fetch a single market by condition ID."""
        try:
            response = await self.client.get(
                f"{POLYMARKET_GAMMA_API}/markets",
                params={"condition_id": condition_id}
            )
            response.raise_for_status()
            markets = response.json()
            return markets[0] if markets else None
        except Exception as e:
            logger.debug(f"Market fetch failed: {e}")
            return None

    async def check_market_resolved(self, condition_id: str) -> Optional[str]:
        """
        Check if a market has resolved.
        Returns 'YES', 'NO', or None if still open.
        """
        market = await self.get_market_by_id(condition_id)
        if not market:
            return None

        if market.get("closed") or market.get("resolved"):
            # Try to get resolution outcome
            outcome = market.get("outcome", "")
            if outcome:
                return outcome.upper()

        return None

    async def get_top_volume_markets(self, n: int = 20) -> List[Dict]:
        """Get top N markets by 24hr volume."""
        markets = await self.fetch_active_markets(limit=200)
        return sorted(
            markets,
            key=lambda m: float(m.get("volume24hr", 0) or 0),
            reverse=True
        )[:n]

    async def close(self):
        """Close HTTP client."""
        await self.client.aclose()
