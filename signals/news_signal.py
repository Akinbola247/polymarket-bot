"""
News Signal — NewsAPI Integration
===================================
Budget: 100 requests/day (free tier)

Strategy to make 100 requests last:
- Cache every result for 2 hours minimum
- Only fetch news for markets with >3% current EV (don't waste on weak signals)
- Batch similar market topics (e.g. two Bitcoin markets = one search)
- Track daily usage and stop fetching at 90 requests (10 buffer)
- If limit exceeded → return neutral signal (0.5), bot continues normally
- Reset counter at midnight UTC daily

Never breaks the bot. Always degrades gracefully.
"""

import json
import time
import hashlib
import asyncio
from pathlib import Path
from typing import Dict, Optional, Tuple
from loguru import logger

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

CACHE_FILE = "logs/news_cache.json"
USAGE_FILE = "logs/news_usage.json"
DAILY_LIMIT = 100
SAFE_LIMIT  = 90        # Stop at 90, keep 10 as buffer
CACHE_TTL   = 7200      # Cache results for 2 hours (seconds)
MIN_EV_FOR_NEWS = 0.03  # Only fetch news if current EV > 3%


class NewsSignal:
    """
    Fetches and caches news sentiment for prediction market questions.

    Designed to survive gracefully when:
    - API key is not set
    - Daily limit is exceeded
    - Network is down
    - NewsAPI returns an error

    In all failure cases returns neutral signal (0.5) so the bot
    continues trading on market price signals alone.
    """

    def __init__(self, api_key: str = "", enabled: bool = True):
        self.api_key = api_key
        self.enabled = enabled and bool(api_key) and HTTPX_AVAILABLE
        self.cache: Dict[str, dict] = {}
        self.usage: dict = {"date": "", "count": 0}
        self._load_cache()
        self._load_usage()

        if not api_key:
            logger.info("NewsSignal: No API key set — running without news signals")
        elif not self.enabled:
            logger.warning("NewsSignal: Disabled")
        else:
            remaining = SAFE_LIMIT - self.usage.get("count", 0)
            logger.info(f"NewsSignal: Enabled | {remaining} requests remaining today")

    # ── Public API ────────────────────────────────────────────────────────────

    async def get_signal(self, question: str, current_ev: float = 0.0) -> float:
        """
        Get news sentiment signal for a market question.

        Args:
            question: The market question text
            current_ev: Current expected value (skip news if EV too low)

        Returns:
            Float 0.0-1.0 where:
              0.5 = neutral (no signal or error)
              >0.5 = positive sentiment (pushes toward YES)
              <0.5 = negative sentiment (pushes toward NO)
        """
        if not self.enabled:
            return 0.5

        # Don't waste requests on weak signals
        if abs(current_ev) < MIN_EV_FOR_NEWS:
            logger.debug(f"News skipped (EV {current_ev:.3f} < {MIN_EV_FOR_NEWS}): {question[:40]}")
            return 0.5

        # Check daily limit
        if not self._check_quota():
            return 0.5

        # Build search query from question
        query = self._extract_keywords(question)
        cache_key = self._cache_key(query)

        # Check cache first
        cached = self._get_cached(cache_key)
        if cached is not None:
            logger.debug(f"News cache hit: {query[:30]} → sentiment={cached:.3f}")
            return cached

        # Fetch from API
        sentiment = await self._fetch_sentiment(query, cache_key)
        return sentiment

    def get_requests_remaining(self) -> int:
        """How many API requests are left today."""
        self._reset_if_new_day()
        return max(0, SAFE_LIMIT - self.usage.get("count", 0))

    # ── Internal Methods ──────────────────────────────────────────────────────

    async def _fetch_sentiment(self, query: str, cache_key: str) -> float:
        """Fetch news from NewsAPI and compute sentiment score."""
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                response = await client.get(
                    "https://newsapi.org/v2/everything",
                    params={
                        "q": query,
                        "sortBy": "publishedAt",
                        "pageSize": 10,          # Only 10 articles per request
                        "language": "en",
                        "apiKey": self.api_key,
                    }
                )

                # Increment usage counter regardless of result
                self._increment_usage()

                if response.status_code == 429:
                    logger.warning("NewsAPI: Rate limit hit (429) — switching to neutral signals")
                    self.enabled = False  # Disable for rest of session
                    return 0.5

                if response.status_code == 401:
                    logger.warning("NewsAPI: Invalid API key — disabling news signals")
                    self.enabled = False
                    return 0.5

                if response.status_code != 200:
                    logger.debug(f"NewsAPI error {response.status_code} — returning neutral")
                    return 0.5

                data = response.json()

                if data.get("status") == "error":
                    code = data.get("code", "")
                    if code in ("rateLimited", "maximumResultsReached"):
                        logger.warning(f"NewsAPI quota exceeded ({code}) — disabling for today")
                        self.usage["count"] = SAFE_LIMIT  # Mark as exhausted
                        self._save_usage()
                        return 0.5
                    logger.debug(f"NewsAPI error: {data.get('message', 'unknown')}")
                    return 0.5

                articles = data.get("articles", [])
                sentiment = self._score_sentiment(articles, query)

                # Cache the result
                self._set_cache(cache_key, sentiment)

                remaining = self.get_requests_remaining()
                logger.info(f"📰 News: '{query[:30]}' → sentiment={sentiment:.3f} "
                           f"({len(articles)} articles | {remaining} requests left today)")
                return sentiment

        except asyncio.TimeoutError:
            logger.debug(f"NewsAPI timeout for '{query[:30]}' — returning neutral")
            return 0.5
        except Exception as e:
            logger.debug(f"NewsAPI error: {e} — returning neutral")
            return 0.5

    def _score_sentiment(self, articles: list, query: str) -> float:
        """
        Score sentiment from article titles and descriptions.

        Simple keyword-based scoring:
        - Positive words push score toward 1.0
        - Negative words push score toward 0.0
        - No articles = neutral 0.5

        Returns float 0.0-1.0
        """
        if not articles:
            return 0.5

        POSITIVE = {
            "win", "wins", "won", "victory", "passes", "passed", "signs", "signed",
            "approves", "approved", "rises", "surges", "jumps", "beats", "confirms",
            "confirmed", "announces", "yes", "gains", "advances", "leads", "ahead",
            "bullish", "rally", "up", "high", "record", "success", "achieves"
        }
        NEGATIVE = {
            "lose", "loses", "lost", "defeat", "fails", "failed", "rejects", "rejected",
            "falls", "drops", "crashes", "misses", "denies", "denied", "cancels",
            "cancelled", "no", "declines", "behind", "bearish", "down", "low",
            "collapse", "crisis", "scandal", "indicted", "arrested", "resigns"
        }

        scores = []
        for article in articles[:10]:
            text = " ".join([
                (article.get("title") or ""),
                (article.get("description") or "")
            ]).lower()

            words = set(text.split())
            pos = len(words & POSITIVE)
            neg = len(words & NEGATIVE)

            if pos + neg == 0:
                scores.append(0.5)
            else:
                scores.append(pos / (pos + neg))

        if not scores:
            return 0.5

        # Weight recent articles more (first = most recent from sortBy publishedAt)
        weights = [1.0 / (i + 1) for i in range(len(scores))]
        total_weight = sum(weights)
        weighted = sum(s * w for s, w in zip(scores, weights)) / total_weight

        # Dampen toward 0.5 — news is one signal, not gospel
        # Keeps sentiment in range 0.35-0.65 maximum influence
        dampened = 0.5 + (weighted - 0.5) * 0.3
        return round(float(dampened), 4)

    def _extract_keywords(self, question: str) -> str:
        """
        Extract search keywords from a market question.
        Removes common filler words to improve search relevance.
        """
        STOP_WORDS = {
            "will", "the", "a", "an", "be", "is", "are", "was", "were",
            "in", "on", "at", "to", "for", "of", "and", "or", "by", "this",
            "that", "it", "by", "end", "before", "after", "than", "more",
            "least", "most", "any", "have", "has", "had", "what", "when",
            "how", "who", "which", "where", "does", "do", "did"
        }
        words = question.lower().replace("?", "").replace(",", "").split()
        keywords = [w for w in words if w not in STOP_WORDS and len(w) > 2]

        # Take top 4 most meaningful words
        query = " ".join(keywords[:4])
        return query or question[:50]

    def _cache_key(self, query: str) -> str:
        return hashlib.md5(query.lower().encode()).hexdigest()[:12]

    def _get_cached(self, key: str) -> Optional[float]:
        entry = self.cache.get(key)
        if not entry:
            return None
        if time.time() - entry["timestamp"] > CACHE_TTL:
            del self.cache[key]
            return None
        return entry["sentiment"]

    def _set_cache(self, key: str, sentiment: float):
        self.cache[key] = {"sentiment": sentiment, "timestamp": time.time()}
        self._save_cache()

    def _check_quota(self) -> bool:
        """Returns True if we have requests remaining today."""
        self._reset_if_new_day()
        count = self.usage.get("count", 0)
        if count >= SAFE_LIMIT:
            if count == SAFE_LIMIT:  # Log only once
                logger.warning(f"NewsAPI: Daily limit reached ({SAFE_LIMIT} requests) — "
                               f"neutral signals until midnight UTC")
            return False
        return True

    def _increment_usage(self):
        self._reset_if_new_day()
        self.usage["count"] = self.usage.get("count", 0) + 1
        self._save_usage()
        remaining = SAFE_LIMIT - self.usage["count"]
        if remaining <= 20:
            logger.warning(f"NewsAPI: Only {remaining} requests left today — conserving")

    def _reset_if_new_day(self):
        import datetime
        today = datetime.datetime.utcnow().strftime("%Y-%m-%d")
        if self.usage.get("date") != today:
            self.usage = {"date": today, "count": 0}
            self._save_usage()
            logger.info(f"NewsAPI: Daily counter reset — {SAFE_LIMIT} requests available")

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load_cache(self):
        try:
            if Path(CACHE_FILE).exists():
                with open(CACHE_FILE) as f:
                    self.cache = json.load(f)
                # Purge expired entries on load
                now = time.time()
                self.cache = {k: v for k, v in self.cache.items()
                             if now - v.get("timestamp", 0) < CACHE_TTL}
        except Exception:
            self.cache = {}

    def _save_cache(self):
        try:
            Path("logs").mkdir(exist_ok=True)
            with open(CACHE_FILE, "w") as f:
                json.dump(self.cache, f)
        except Exception:
            pass

    def _load_usage(self):
        try:
            if Path(USAGE_FILE).exists():
                with open(USAGE_FILE) as f:
                    self.usage = json.load(f)
                self._reset_if_new_day()
        except Exception:
            self.usage = {"date": "", "count": 0}

    def _save_usage(self):
        try:
            Path("logs").mkdir(exist_ok=True)
            with open(USAGE_FILE, "w") as f:
                json.dump(self.usage, f)
        except Exception:
            pass
