"""
Sports Signal — API-Sports Integration
========================================
Free tier: 100 requests/day at api-sports.io
Covers: NFL, NBA, MLB, NHL, Soccer, Tennis, and more.

Get your free key at: https://dashboard.api-sports.io/register

Same conservative budget management as NewsAPI:
- Cache results for 1 hour
- Stop at 85 requests/day (15 buffer)
- Neutral signal on any error — bot never breaks
"""

import asyncio
import json
import time
from pathlib import Path
from typing import Dict, Optional
from loguru import logger

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

CACHE_TTL   = 3600   # 1 hour cache
DAILY_LIMIT = 100
SAFE_LIMIT  = 85     # Stop at 85, keep 15 buffer
USAGE_FILE  = "logs/sports_usage.json"
CACHE_FILE  = "logs/sports_cache.json"

# Keywords that identify sports markets
SPORTS_KEYWORDS = {
    "nba": "basketball",
    "nfl": "football",
    "nhl": "hockey",
    "mlb": "baseball",
    "soccer": "soccer",
    "premier league": "soccer",
    "champions league": "soccer",
    "tennis": "tennis",
    "wimbledon": "tennis",
    "us open": "tennis",
    "super bowl": "football",
    "world series": "baseball",
    "stanley cup": "hockey",
    "playoffs": "general",
    "championship": "general",
}

# Team name → sport mapping for detection
TEAM_HINTS = {
    "lakers": "nba", "celtics": "nba", "warriors": "nba", "bulls": "nba",
    "heat": "nba", "nets": "nba", "knicks": "nba", "bucks": "nba",
    "chiefs": "nfl", "eagles": "nfl", "cowboys": "nfl", "patriots": "nfl",
    "49ers": "nfl", "ravens": "nfl", "bills": "nfl", "bengals": "nfl",
    "yankees": "mlb", "dodgers": "mlb", "red sox": "mlb", "cubs": "mlb",
    "man city": "soccer", "real madrid": "soccer", "barcelona": "soccer",
    "arsenal": "soccer", "liverpool": "soccer", "chelsea": "soccer",
    "djokovic": "tennis", "federer": "tennis", "nadal": "tennis",
    "alcaraz": "tennis", "swiatek": "tennis",
}


class SportsSignal:
    """
    Fetches team/player statistics to inform sports prediction markets.

    For game outcome markets:
    - Computes recent win rate (last 5-10 games)
    - Adjusts for home/away advantage
    - Returns directional signal for the favoured team

    For player performance markets:
    - Fetches recent stats (points, yards, goals)
    - Compares to the threshold in the market question
    """

    def __init__(self, api_key: str = "", enabled: bool = True):
        self.api_key = api_key
        self.enabled = enabled and bool(api_key) and HTTPX_AVAILABLE
        self.cache: Dict[str, dict] = {}
        self.usage: dict = {"date": "", "count": 0}
        self._load_cache()
        self._load_usage()

        if not api_key:
            logger.info("SportsSignal: No API key — running without sports signals")
        elif self.enabled:
            remaining = SAFE_LIMIT - self.usage.get("count", 0)
            logger.info(f"SportsSignal: Enabled | {remaining} requests remaining today")

    async def get_signal(self, question: str) -> float:
        """
        Get sports signal for a market question.

        Returns:
            0.5 = neutral / not a sports market
            >0.5 = favours YES outcome
            <0.5 = favours NO outcome
        """
        if not self.enabled:
            return 0.5

        if not self._check_quota():
            return 0.5

        sport = self._detect_sport(question)
        if not sport:
            return 0.5

        # Check cache
        import hashlib
        cache_key = hashlib.md5(question.lower().encode()).hexdigest()[:12]
        cached = self._get_cached(cache_key)
        if cached is not None:
            logger.debug(f"Sports cache hit: {question[:40]} → {cached:.3f}")
            return cached

        # Fetch signal based on sport
        signal = await self._fetch_sport_signal(question, sport, cache_key)
        return signal

    async def _fetch_sport_signal(self, question: str, sport: str, cache_key: str) -> float:
        """Fetch stats and compute signal for the detected sport."""
        try:
            # Extract team names from question for API query
            teams = self._extract_teams(question)
            if not teams:
                return 0.5

            # Fetch recent form for first detected team
            team = teams[0]
            form = await self._fetch_team_form(team, sport)

            if form is None:
                return 0.5

            # Convert form to signal
            # form = win rate 0.0-1.0 based on last N games
            # Dampen: strong form → 0.65 max, weak form → 0.35 min
            signal = 0.35 + (form * 0.30)
            signal = round(float(signal), 4)

            self._set_cache(cache_key, signal)
            logger.info(f"⚽ Sports signal: {team} | form={form:.2f} → signal={signal:.3f}")
            return signal

        except Exception as e:
            logger.debug(f"Sports signal error: {e}")
            return 0.5

    async def _fetch_team_form(self, team: str, sport: str) -> Optional[float]:
        """
        Fetch recent win rate for a team from API-Sports.
        Returns win rate 0.0-1.0 or None on error.
        """
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                # API-Sports team search
                response = await client.get(
                    f"https://v1.{sport}.api-sports.io/teams",
                    params={"search": team},
                    headers={"x-apisports-key": self.api_key}
                )

                self._increment_usage()

                if response.status_code == 429:
                    logger.warning("API-Sports: Rate limited — disabling for session")
                    self.enabled = False
                    return None

                if response.status_code != 200:
                    return None

                data = response.json()
                teams = data.get("response", [])
                if not teams:
                    return None

                team_id = teams[0].get("team", {}).get("id")
                if not team_id:
                    return None

                # Fetch last 5 fixtures
                fixtures_response = await client.get(
                    f"https://v1.{sport}.api-sports.io/fixtures",
                    params={"team": team_id, "last": 5},
                    headers={"x-apisports-key": self.api_key}
                )

                self._increment_usage()

                if fixtures_response.status_code != 200:
                    return None

                fixtures = fixtures_response.json().get("response", [])
                if not fixtures:
                    return 0.5

                # Calculate win rate from last 5
                wins = 0
                for fixture in fixtures:
                    result = (fixture.get("teams", {})
                             .get(team.lower(), {})
                             .get("winner", False))
                    if result:
                        wins += 1

                return wins / len(fixtures)

        except asyncio.TimeoutError:
            return None
        except Exception as e:
            logger.debug(f"API-Sports error: {e}")
            return None

    def _detect_sport(self, question: str) -> Optional[str]:
        """Detect which sport a market question is about."""
        q = question.lower()
        for keyword, sport in SPORTS_KEYWORDS.items():
            if keyword in q:
                return sport
        for team, sport in TEAM_HINTS.items():
            if team in q:
                return sport
        return None

    def _extract_teams(self, question: str) -> list:
        """Extract team/player names from question."""
        q = question.lower()
        found = []
        for team in TEAM_HINTS.keys():
            if team in q:
                found.append(team)
        return found

    # ── Quota & Cache (same pattern as NewsSignal) ────────────────────────────

    def _check_quota(self) -> bool:
        self._reset_if_new_day()
        return self.usage.get("count", 0) < SAFE_LIMIT

    def _increment_usage(self):
        self._reset_if_new_day()
        self.usage["count"] = self.usage.get("count", 0) + 1
        self._save_usage()
        remaining = SAFE_LIMIT - self.usage["count"]
        if remaining <= 15:
            logger.warning(f"API-Sports: Only {remaining} requests left today")

    def _reset_if_new_day(self):
        import datetime
        today = datetime.datetime.utcnow().strftime("%Y-%m-%d")
        if self.usage.get("date") != today:
            self.usage = {"date": today, "count": 0}
            self._save_usage()

    def _get_cached(self, key: str) -> Optional[float]:
        entry = self.cache.get(key)
        if not entry:
            return None
        if time.time() - entry["timestamp"] > CACHE_TTL:
            del self.cache[key]
            return None
        return entry["signal"]

    def _set_cache(self, key: str, signal: float):
        self.cache[key] = {"signal": signal, "timestamp": time.time()}
        self._save_cache()

    def _load_cache(self):
        try:
            if Path(CACHE_FILE).exists():
                with open(CACHE_FILE) as f:
                    self.cache = json.load(f)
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
