"""
Social Sentiment Signal — Reddit via PRAW
==========================================
No API key required — uses Reddit's public JSON API.
Rate limit: ~60 requests/minute (very generous).
Cache: 30 minutes per subreddit search.

Searches relevant subreddits for market keywords,
scores post titles by sentiment and upvote momentum.

Graceful degradation: returns 0.5 on any error.
"""

import asyncio
import time
import hashlib
from typing import Dict, Optional
from loguru import logger

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

CACHE_TTL = 1800  # 30 minutes

# Market keyword → subreddits to search
SUBREDDIT_MAP = {
    # Crypto
    "bitcoin": ["Bitcoin", "CryptoCurrency", "CryptoMarkets"],
    "btc": ["Bitcoin", "CryptoCurrency"],
    "ethereum": ["ethereum", "CryptoCurrency"],
    "eth": ["ethereum", "CryptoCurrency"],
    "crypto": ["CryptoCurrency", "CryptoMarkets"],
    "solana": ["solana", "CryptoCurrency"],

    # Politics
    "trump": ["politics", "Conservative", "worldnews"],
    "biden": ["politics", "worldnews"],
    "election": ["politics", "PoliticalDiscussion", "worldnews"],
    "congress": ["politics", "PoliticalDiscussion"],
    "senate": ["politics"],
    "democrat": ["politics", "Liberal"],
    "republican": ["politics", "Conservative"],

    # Sports
    "nba": ["nba"],
    "nfl": ["nfl"],
    "soccer": ["soccer", "football"],
    "premier league": ["PremierLeague", "soccer"],
    "tennis": ["tennis"],

    # General
    "fed": ["economics", "investing"],
    "interest rate": ["investing", "economics"],
    "recession": ["economics", "investing"],
    "inflation": ["economics", "investing"],
}


class SocialSignal:
    """
    Scrapes Reddit for social sentiment around prediction market topics.

    Uses Reddit's public .json API — no authentication required.
    Searches hot/new posts in relevant subreddits and scores
    sentiment + upvote momentum.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and HTTPX_AVAILABLE
        self._cache: Dict[str, dict] = {}

        if self.enabled:
            logger.info("SocialSignal: Enabled (Reddit public API — no key needed)")
        else:
            logger.info("SocialSignal: Disabled")

    async def get_signal(self, question: str) -> float:
        """
        Get social sentiment signal for a market question.

        Returns:
            0.5 = neutral
            >0.5 = positive social sentiment (favours YES)
            <0.5 = negative social sentiment (favours NO)
        """
        if not self.enabled:
            return 0.5

        keyword, subreddits = self._detect_subreddits(question)
        if not subreddits:
            return 0.5

        cache_key = hashlib.md5(f"{keyword}:{subreddits[0]}".encode()).hexdigest()[:12]

        # Check cache
        cached = self._get_cached(cache_key)
        if cached is not None:
            logger.debug(f"Social cache hit: {keyword} → {cached:.3f}")
            return cached

        # Fetch from Reddit
        signal = await self._fetch_reddit_sentiment(keyword, subreddits[0], cache_key)
        return signal

    async def _fetch_reddit_sentiment(self, keyword: str, subreddit: str,
                                       cache_key: str) -> float:
        """Fetch posts from Reddit and compute sentiment."""
        try:
            async with httpx.AsyncClient(
                timeout=8.0,
                headers={"User-Agent": "polymarket-bot/2.0 (research)"}
            ) as client:
                response = await client.get(
                    f"https://www.reddit.com/r/{subreddit}/search.json",
                    params={
                        "q": keyword,
                        "sort": "hot",
                        "limit": 15,
                        "t": "day",        # Last 24 hours only
                        "restrict_sr": "true",
                    }
                )

                if response.status_code == 429:
                    logger.debug("Reddit rate limited — returning neutral")
                    return 0.5

                if response.status_code != 200:
                    return 0.5

                data = response.json()
                posts = data.get("data", {}).get("children", [])

                if not posts:
                    return 0.5

                signal = self._score_posts(posts, keyword)
                self._set_cache(cache_key, signal)

                logger.info(f"💬 Social signal: r/{subreddit} '{keyword}' | "
                           f"{len(posts)} posts → sentiment={signal:.3f}")
                return signal

        except asyncio.TimeoutError:
            logger.debug(f"Reddit timeout for {keyword}")
            return 0.5
        except Exception as e:
            logger.debug(f"Reddit error: {e}")
            return 0.5

    def _score_posts(self, posts: list, keyword: str) -> float:
        """
        Score Reddit posts by title sentiment and upvote ratio.

        Factors:
        1. Title keyword sentiment (positive/negative words)
        2. Upvote ratio (high upvotes = community agrees)
        3. Post score (viral posts = strong signal)
        """
        POSITIVE = {
            "bullish", "moon", "surge", "win", "wins", "victory", "up", "high",
            "gains", "pumping", "buy", "breakout", "ath", "record", "green",
            "rally", "recover", "strong", "passes", "approved", "yes", "confirmed"
        }
        NEGATIVE = {
            "bearish", "crash", "dump", "lose", "loss", "down", "low", "panic",
            "sell", "breakdown", "correction", "red", "fail", "failed", "no",
            "denied", "rejected", "crisis", "fear", "drop", "falling", "rekt"
        }

        scores = []
        for post in posts:
            post_data = post.get("data", {})
            title = (post_data.get("title") or "").lower()
            upvote_ratio = float(post_data.get("upvote_ratio", 0.5))
            score = int(post_data.get("score", 0))

            words = set(title.split())
            pos = len(words & POSITIVE)
            neg = len(words & NEGATIVE)

            if pos + neg > 0:
                sentiment = pos / (pos + neg)
            else:
                sentiment = 0.5

            # Weight by upvote ratio and post score
            post_weight = upvote_ratio * min(1.0, score / 1000)
            if post_weight < 0.1:
                post_weight = 0.1

            scores.append((sentiment, post_weight))

        if not scores:
            return 0.5

        total_weight = sum(w for _, w in scores)
        weighted = sum(s * w for s, w in scores) / total_weight

        # Dampen toward neutral — social sentiment is noisy
        dampened = 0.5 + (weighted - 0.5) * 0.25
        return round(float(dampened), 4)

    def _detect_subreddits(self, question: str):
        """Detect relevant subreddits for a market question."""
        q = question.lower()
        for keyword, subreddits in SUBREDDIT_MAP.items():
            if keyword in q:
                return keyword, subreddits
        return None, []

    def _get_cached(self, key: str) -> Optional[float]:
        entry = self._cache.get(key)
        if not entry:
            return None
        if time.time() - entry["timestamp"] > CACHE_TTL:
            del self._cache[key]
            return None
        return entry["signal"]

    def _set_cache(self, key: str, signal: float):
        self._cache[key] = {"signal": signal, "timestamp": time.time()}
