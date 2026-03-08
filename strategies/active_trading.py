"""
Active Trading Strategies
Adds 4 new trading modes on top of the base bot:

1. Spread Scalper     — Buy cheap, sell when price recovers 2–5 cents
2. Short-Duration Filter — Only trade markets resolving within N hours
3. Take-Profit Manager   — Auto-exit when position hits target price
4. Stop-Loss / Cut Early — Exit fast if market moves hard against you
"""

import asyncio
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from loguru import logger
from core.lmsr_pricer import LMSRPricer


# ─── Strategy Config ──────────────────────────────────────────────────────────

@dataclass
class ActiveTradingConfig:
    """Configuration for all 4 active trading strategies."""

    # ── Spread Scalper ──────────────────────────────────────────
    scalp_enabled: bool = True
    scalp_target_cents: float = 0.04      # Exit when price up 4 cents (e.g. 0.42 → 0.46)
    scalp_min_spread: float = 0.03        # Only enter if bid/ask spread ≥ 3 cents
    scalp_max_hold_minutes: int = 120     # Force-exit after 2 hours regardless

    # ── Short-Duration Filter ────────────────────────────────────
    short_duration_enabled: bool = True
    max_hours_to_resolve: int = 72        # Only trade markets resolving within 72hrs
    prefer_hours_to_resolve: int = 24     # Prefer markets resolving within 24hrs

    # ── Take-Profit ──────────────────────────────────────────────
    take_profit_enabled: bool = True
    take_profit_pct: float = 0.15         # Exit when up 15% on position
    take_profit_price_move: float = 0.08  # OR when price moves 8 cents toward model

    # ── Stop Loss / Cut Early ────────────────────────────────────
    stop_loss_enabled: bool = True
    stop_loss_pct: float = 0.25           # Cut if position down 25%
    stop_loss_price_move: float = 0.10   # OR if price moves 10 cents AWAY from entry
    stop_loss_ev_flip: bool = True        # Also cut if EV turns negative


# ─── Strategy 1: Spread Scalper ──────────────────────────────────────────────

class SpreadScalper:
    """
    Finds markets where the bid/ask spread is abnormally wide and
    enters to capture the spread as it tightens.

    Logic:
        - Market shows bid=0.40, ask=0.47 (spread = 7 cents)
        - We buy YES at 0.43 (mid + tiny premium)
        - Target exit: 0.47 (ask price) → profit = 4 cents per share
        - Max hold: 2 hours, then exit at market

    Best on: liquid markets with temporary spread widening from large orders
    """

    def __init__(self, config: ActiveTradingConfig):
        self.config = config

    def should_scalp(self, market_prices: Dict) -> Tuple[bool, Dict]:
        """
        Determine if current spread is worth scalping.

        Args:
            market_prices: Dict with bid, ask, YES, NO prices

        Returns:
            (should_enter, signal_details)
        """
        bid = market_prices.get("bid", 0)
        ask = market_prices.get("ask", 1)
        spread = ask - bid
        mid = (bid + ask) / 2

        if spread < self.config.scalp_min_spread:
            return False, {"reason": f"Spread too tight: {spread:.3f} < {self.config.scalp_min_spread}"}

        # Entry: buy slightly above mid (aggressive limit order)
        entry_price = round(mid + 0.005, 3)
        target_price = round(entry_price + self.config.scalp_target_cents, 3)
        expected_profit_pct = self.config.scalp_target_cents / entry_price

        signal = {
            "bid": bid,
            "ask": ask,
            "spread": spread,
            "entry_price": entry_price,
            "target_price": target_price,
            "stop_price": round(bid - 0.01, 3),    # Cut just below bid
            "expected_profit_pct": expected_profit_pct,
            "max_hold_minutes": self.config.scalp_max_hold_minutes,
            "strategy": "SPREAD_SCALP",
        }

        logger.info(f"📊 SPREAD SCALP SIGNAL | bid={bid:.3f} ask={ask:.3f} "
                   f"spread={spread:.3f} | entry={entry_price:.3f} target={target_price:.3f}")

        return True, signal

    def should_exit_scalp(self, position, current_price: float, elapsed_minutes: float) -> Tuple[bool, str]:
        """
        Check if we should exit a scalp position.

        Returns:
            (should_exit, reason)
        """
        entry = position.entry_price

        # Hit target
        if current_price >= position.scalp_target:
            return True, f"TARGET_HIT (entry={entry:.3f} → current={current_price:.3f})"

        # Time limit
        if elapsed_minutes >= self.config.scalp_max_hold_minutes:
            return True, f"TIME_LIMIT ({elapsed_minutes:.0f}min > {self.config.scalp_max_hold_minutes}min)"

        # Stop loss
        if current_price <= position.scalp_stop:
            return True, f"STOP_LOSS (entry={entry:.3f} current={current_price:.3f})"

        return False, ""


# ─── Strategy 2: Short-Duration Filter ───────────────────────────────────────

class ShortDurationFilter:
    """
    Filters markets to only those resolving within a time window.
    Shorter duration = faster capital recycling = higher annualized returns.

    Example: Instead of holding a position for 90 days,
    target markets resolving in <24hrs for rapid turnover.
    """

    def __init__(self, config: ActiveTradingConfig):
        self.config = config

    def passes_duration_filter(self, market: Dict) -> Tuple[bool, Dict]:
        """
        Check if market resolves soon enough to trade.

        Args:
            market: Market dict from Polymarket API

        Returns:
            (passes, details)
        """
        import datetime

        end_date_str = market.get("endDate") or market.get("end_date_iso") or ""
        if not end_date_str:
            # No date info — skip if short duration mode is strict
            return not self.config.short_duration_enabled, {"reason": "No end date"}

        try:
            # Parse ISO 8601 date
            end_date_str = end_date_str.replace("Z", "+00:00")
            end_date = datetime.datetime.fromisoformat(end_date_str)
            now = datetime.datetime.now(datetime.timezone.utc)
            hours_remaining = (end_date - now).total_seconds() / 3600

            if hours_remaining < 0:
                return False, {"reason": "Market already closed", "hours_remaining": 0}

            passes = hours_remaining <= self.config.max_hours_to_resolve
            preferred = hours_remaining <= self.config.prefer_hours_to_resolve

            # Score: closer to resolution = higher urgency score
            urgency_score = max(0, 1 - (hours_remaining / self.config.max_hours_to_resolve))

            details = {
                "hours_remaining": round(hours_remaining, 1),
                "passes": passes,
                "preferred": preferred,
                "urgency_score": round(urgency_score, 3),
                "end_date": end_date_str[:10],
            }

            if passes:
                flag = "⭐ PREFERRED" if preferred else "✅ PASSES"
                logger.debug(f"{flag} Duration filter | {hours_remaining:.1f}hrs remaining")

            return passes, details

        except Exception as e:
            logger.debug(f"Duration filter parse error: {e}")
            return True, {"reason": "Parse error — allowing through", "error": str(e)}

    def rank_markets_by_duration(self, markets: List[Dict]) -> List[Dict]:
        """Sort markets by time-to-resolution (soonest first)."""
        def get_hours(m):
            _, details = self.passes_duration_filter(m)
            return details.get("hours_remaining", 9999)

        return sorted(markets, key=get_hours)


# ─── Strategy 3: Take-Profit Manager ─────────────────────────────────────────

class TakeProfitManager:
    """
    Monitors open positions and exits when profit targets are hit.

    Two exit triggers (whichever comes first):
        1. Percentage gain on position (e.g. up 15%)
        2. Price moved X cents toward model price (e.g. +8 cents)

    Why exit early? On Polymarket, a 60-day market might hit full value
    in 3 days after a key event. No need to hold 57 more days with capital tied up.
    """

    def __init__(self, config: ActiveTradingConfig):
        self.config = config

    def check_take_profit(self, position, current_price: float) -> Tuple[bool, str, float]:
        """
        Check if position should be exited for profit.

        Args:
            position: Position object
            current_price: Current market price

        Returns:
            (should_exit, reason, suggested_exit_price)
        """
        entry = position.entry_price
        side = position.side

        # Calculate current P&L
        if side == "YES":
            price_move = current_price - entry
            pnl_pct = price_move / entry
        else:  # NO position
            price_move = entry - current_price  # NO profits when YES price falls
            pnl_pct = price_move / entry

        # Trigger 1: Percentage gain
        if pnl_pct >= self.config.take_profit_pct:
            reason = (f"TAKE_PROFIT_PCT | entry={entry:.3f} current={current_price:.3f} "
                     f"gain={pnl_pct:.1%} ≥ target={self.config.take_profit_pct:.1%}")
            return True, reason, current_price

        # Trigger 2: Price moved toward model
        if price_move >= self.config.take_profit_price_move:
            reason = (f"TAKE_PROFIT_PRICE | entry={entry:.3f} current={current_price:.3f} "
                     f"move={price_move:.3f} ≥ target={self.config.take_profit_price_move:.3f}")
            return True, reason, current_price

        return False, "", current_price

    def get_all_targets(self, position) -> Dict:
        """Return all take-profit levels for a position."""
        entry = position.entry_price
        return {
            "entry": entry,
            "target_pct": round(entry * (1 + self.config.take_profit_pct), 3),
            "target_price_move": round(entry + self.config.take_profit_price_move, 3),
            "stop_loss_pct": round(entry * (1 - self.config.stop_loss_pct), 3),
            "stop_loss_price": round(entry - self.config.stop_loss_price_move, 3),
        }


# ─── Strategy 4: Stop Loss / Cut Early ───────────────────────────────────────

class StopLossManager:
    """
    Cuts losing positions early before they go to zero.

    Three cut triggers:
        1. Position down X% (e.g. -25%)
        2. Price moved X cents AWAY from our thesis (e.g. -10 cents)
        3. EV has flipped negative (market has moved past our model price)

    The EV flip is the most important: if the market now implies
    a HIGHER probability than our model, we were wrong — get out.
    """

    def __init__(self, config: ActiveTradingConfig):
        self.config = config

    def check_stop_loss(self, position, current_price: float,
                        current_model_prob: Optional[float] = None) -> Tuple[bool, str]:
        """
        Check if position should be cut for protection.

        Args:
            position: Position object
            current_price: Current market price
            current_model_prob: Latest Bayesian model estimate (optional)

        Returns:
            (should_cut, reason)
        """
        entry = position.entry_price
        side = position.side

        # Calculate loss
        if side == "YES":
            price_move = current_price - entry  # Negative = loss
            pnl_pct = price_move / entry
            adverse_move = entry - current_price  # How far against us
        else:
            price_move = entry - current_price
            pnl_pct = price_move / entry
            adverse_move = current_price - entry

        # Trigger 1: Percentage loss
        if pnl_pct <= -self.config.stop_loss_pct:
            reason = (f"STOP_LOSS_PCT | entry={entry:.3f} current={current_price:.3f} "
                     f"loss={pnl_pct:.1%} ≤ limit={-self.config.stop_loss_pct:.1%}")
            return True, reason

        # Trigger 2: Adverse price move
        if adverse_move >= self.config.stop_loss_price_move:
            reason = (f"STOP_LOSS_PRICE | entry={entry:.3f} current={current_price:.3f} "
                     f"adverse_move={adverse_move:.3f} ≥ limit={self.config.stop_loss_price_move:.3f}")
            return True, reason

        # Trigger 3: EV has flipped (model says we're now wrong side)
        if self.config.stop_loss_ev_flip and current_model_prob is not None:
            if side == "YES":
                current_ev = current_model_prob - current_price
            else:
                current_ev = (1 - current_model_prob) - (1 - current_price)

            if current_ev < -0.03:  # EV flipped negative by more than 3%
                reason = (f"EV_FLIP | model={current_model_prob:.3f} market={current_price:.3f} "
                         f"EV={current_ev:+.3f} (flipped negative)")
                return True, reason

        return False, ""

    def suggest_partial_exit(self, position, current_price: float) -> Optional[float]:
        """
        Instead of full exit, suggest partial exit size.
        Scales exit size with how bad the loss is.

        Returns:
            Fraction of position to exit (0.0 to 1.0), or None
        """
        entry = position.entry_price
        side = position.side

        if side == "YES":
            pnl_pct = (current_price - entry) / entry
        else:
            pnl_pct = (entry - current_price) / entry

        if pnl_pct > -0.10:
            return None  # Not bad enough for partial exit

        # Partial exit scales from 25% at -10% loss to 100% at -25% loss
        severity = min(abs(pnl_pct + 0.10) / 0.15, 1.0)
        exit_fraction = 0.25 + 0.75 * severity

        logger.debug(f"Partial exit suggested: {exit_fraction:.0%} of position "
                    f"(loss={pnl_pct:.1%})")
        return round(exit_fraction, 2)


# ─── Active Trade Monitor ─────────────────────────────────────────────────────

class ActiveTradeMonitor:
    """
    Runs the monitoring loop that checks all 4 strategies on open positions.
    Called from main.py on a tight loop (every 5–10 seconds).
    """

    def __init__(self, active_config: ActiveTradingConfig):
        self.cfg = active_config
        self.scalper = SpreadScalper(active_config)
        self.duration_filter = ShortDurationFilter(active_config)
        self.take_profit = TakeProfitManager(active_config)
        self.stop_loss = StopLossManager(active_config)

        logger.info("🎯 ActiveTradeMonitor initialized")
        logger.info(f"   Scalper: {'ON' if active_config.scalp_enabled else 'OFF'} | "
                   f"Target +{active_config.scalp_target_cents*100:.0f}¢")
        logger.info(f"   Duration: {'ON' if active_config.short_duration_enabled else 'OFF'} | "
                   f"Max {active_config.max_hours_to_resolve}hrs")
        logger.info(f"   Take Profit: {'ON' if active_config.take_profit_enabled else 'OFF'} | "
                   f"+{active_config.take_profit_pct:.0%}")
        logger.info(f"   Stop Loss: {'ON' if active_config.stop_loss_enabled else 'OFF'} | "
                   f"-{active_config.stop_loss_pct:.0%}")

    async def monitor_positions(self, positions: Dict, scanner, executor) -> List[Dict]:
        """
        Check all open positions against all 4 exit strategies.
        Returns list of exit actions taken.
        """
        actions = []

        for pos_id, position in list(positions.items()):
            if position.status != "open":
                continue

            # Fetch current price
            prices = await scanner.get_market_prices(position.market_id)
            if not prices:
                continue

            current_price = prices.get(position.side, position.entry_price)
            elapsed_minutes = (time.time() - position.timestamp) / 60

            exit_triggered = False
            exit_reason = ""

            # ── Check Stop Loss (highest priority) ──
            if self.cfg.stop_loss_enabled:
                should_cut, reason = self.stop_loss.check_stop_loss(
                    position, current_price,
                    getattr(position, 'latest_model_prob', None)
                )
                if should_cut:
                    exit_triggered = True
                    exit_reason = f"🛑 STOP LOSS: {reason}"

            # ── Check Take Profit ──
            if not exit_triggered and self.cfg.take_profit_enabled:
                should_tp, reason, _ = self.take_profit.check_take_profit(
                    position, current_price
                )
                if should_tp:
                    exit_triggered = True
                    exit_reason = f"💰 TAKE PROFIT: {reason}"

            # ── Check Scalp Time Limit ──
            if not exit_triggered and self.cfg.scalp_enabled:
                if (getattr(position, 'strategy', '') == 'SPREAD_SCALP' and
                        elapsed_minutes >= self.cfg.scalp_max_hold_minutes):
                    exit_triggered = True
                    exit_reason = f"⏱️ SCALP TIME LIMIT: {elapsed_minutes:.0f}min"

            # ── Execute Exit ──
            if exit_triggered:
                logger.info(f"EXIT TRIGGERED | {pos_id} | {exit_reason}")
                logger.info(f"   {position.side} {position.question[:40]} | "
                           f"entry={position.entry_price:.3f} → exit={current_price:.3f}")

                # Calculate P&L
                if position.side == "YES":
                    pnl = (current_price - position.entry_price) * position.shares
                else:
                    pnl = (position.entry_price - current_price) * position.shares

                sign = "+" if pnl >= 0 else ""
                logger.info(f"   P&L: {sign}${pnl:.2f}")

                # Place exit order
                exit_trade = {
                    "market_id": position.market_id,
                    "question": position.question,
                    "side": "NO" if position.side == "YES" else "YES",  # Close position
                    "price": current_price,
                    "size": position.size_usd,
                    "ev": 0,
                    "true_prob": current_price,
                }

                result = await executor.place_order(exit_trade)
                actions.append({
                    "position_id": pos_id,
                    "exit_reason": exit_reason,
                    "entry_price": position.entry_price,
                    "exit_price": current_price,
                    "pnl": pnl,
                    "result": result,
                })

                # Update position status
                position.status = "closed"
                position.exit_price = current_price
                position.pnl = pnl

        return actions

    def filter_markets_for_active_trading(self, markets: List[Dict]) -> List[Dict]:
        """
        Filter and rank markets for active trading:
        - Apply short-duration filter
        - Sort by urgency (soonest resolving first)
        - Return top candidates
        """
        if not self.cfg.short_duration_enabled:
            return markets

        passing = []
        for market in markets:
            passes, details = self.duration_filter.passes_duration_filter(market)
            if passes:
                market["_duration_details"] = details
                passing.append(market)

        # Sort by urgency (soonest first)
        passing.sort(
            key=lambda m: m.get("_duration_details", {}).get("hours_remaining", 9999)
        )

        logger.debug(f"Duration filter: {len(passing)}/{len(markets)} markets pass "
                    f"({self.cfg.max_hours_to_resolve}hr window)")
        return passing
