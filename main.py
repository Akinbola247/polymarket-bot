"""
Polymarket LMSR Trading Bot — v2 (Active Trading Edition)
QR-PM-2026-0041 | Quantitative Research Division

NEW in v2:
  ✅ Strategy 1: Spread Scalper     — buy cheap, exit when spread tightens
  ✅ Strategy 2: Short-Duration     — only trade markets resolving in <72hrs
  ✅ Strategy 3: Take-Profit        — auto-exit at +15% gain or +8¢ price move
  ✅ Strategy 4: Stop Loss          — cut at -25% loss, -10¢ adverse move, or EV flip
"""

import asyncio
import os
import signal
import sys
from loguru import logger
from dotenv import load_dotenv

from core.market_scanner import MarketScanner
from core.bayesian_engine import BayesianEngine
from core.lmsr_pricer import LMSRPricer
from core.order_executor import OrderExecutor
from core.position_manager import PositionManager
from strategies.active_trading import (
    ActiveTradingConfig,
    ActiveTradeMonitor,
    SpreadScalper,
)
from utils.config import BotConfig
from utils.display import Dashboard
from signals.aggregator import SignalAggregator

load_dotenv()

logger.remove()
logger.add(
    "logs/bot_{time:YYYY-MM-DD}.log",
    rotation="1 day", retention="30 days",
    level="DEBUG",
    format="{time:HH:mm:ss.SSS} | {level:<8} | {name}:{line} | {message}"
)
logger.add(sys.stdout, level="INFO", colorize=True,
           format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")


class PolymarketBot:
    def __init__(self, config: BotConfig, active_config: ActiveTradingConfig):
        self.config = config
        self.active_config = active_config
        self.running = False

        # Core engines
        self.lmsr = LMSRPricer(b=config.liquidity_param)
        self.bayesian = BayesianEngine(kelly_fraction=config.kelly_fraction)
        self.scanner = MarketScanner(config)
        self.executor = OrderExecutor(config)
        self.position_mgr = PositionManager(config)
        self.dashboard = Dashboard()

        # Signal aggregator — feeds external data into Bayesian engine
        self.signals = SignalAggregator(config)

        # Active trading strategies
        self.active_monitor = ActiveTradeMonitor(active_config)
        self.scalper = SpreadScalper(active_config)

        logger.info("=" * 60)
        logger.info("🤖 PolymarketBot v2 — Active Trading Edition")
        logger.info(f"   Mode:        {'📝 PAPER' if config.paper_trading else '💰 LIVE'}")
        logger.info(f"   Bankroll:    ${config.initial_bankroll:,.0f}")
        logger.info(f"   Min EV:      {config.min_ev_threshold:.0%}")
        logger.info(f"   Kelly:       {config.kelly_fraction}x (NEVER full Kelly!)")
        logger.info(f"   Duration:    <= {active_config.max_hours_to_resolve}hrs to resolve")
        logger.info(f"   Take Profit: +{active_config.take_profit_pct:.0%}")
        logger.info(f"   Stop Loss:   -{active_config.stop_loss_pct:.0%}")
        logger.info(f"   Scalping:    {'ON' if active_config.scalp_enabled else 'OFF'}")
        logger.info("=" * 60)

    async def run(self):
        self.running = True
        loop = asyncio.get_event_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self._shutdown)

        try:
            await asyncio.gather(
                self._scan_loop(),             # Entry signals every 30s
                self._active_monitor_loop(),   # Exit checks every 8s (FAST)
                self._scalp_loop(),            # Spread scalp every 15s
                self._position_resolve_loop(), # Resolution checks every 60s
                self._stats_loop(),            # Stats every 5min
            )
        except asyncio.CancelledError:
            logger.info("Shutdown complete.")
        finally:
            self._print_summary()

    # ── Entry Loop ─────────────────────────────────────────────────────────────

    async def _scan_loop(self):
        """Main entry signal scanner. Applies short-duration filter first."""
        while self.running:
            try:
                all_markets = await self.scanner.fetch_active_markets()

                # Strategy 2: Filter to short-duration markets
                markets = self.active_monitor.filter_markets_for_active_trading(all_markets)

                if not markets:
                    logger.debug("No short-duration markets found — using top volume fallback")
                    markets = all_markets[:20]

                logger.debug(f"Scanning {len(markets)} markets")

                for market in markets[:50]:
                    await self._process_market(market)

                await asyncio.sleep(self.config.scan_interval_seconds)

            except Exception as e:
                logger.error(f"Scan loop error: {e}")
                await asyncio.sleep(5)

    async def _process_market(self, market: dict):
        """Full pipeline: price -> Bayesian update -> LMSR check -> EV -> order."""
        market_id = market.get("condition_id", "")
        question = market.get("question", "Unknown")
        if not market_id:
            return

        prices = await self.scanner.get_market_prices(market_id)
        if not prices:
            return

        yes_price = prices.get("YES", 0.5)
        no_price = prices.get("NO", 0.5)

        # Get external prior from signal aggregator (news, crypto, sports, social)
        # Falls back to 0.5 (neutral) if all signals unavailable
        ev_estimate = abs(yes_price - 0.5)  # Rough EV estimate before full calc
        external_prior = await self.signals.get_prior(question, ev_estimate)

        # Bayesian update (Doc 2, Eq. 1) — now seeded with real external signals
        true_prob = self.bayesian.update_belief(
            prior=0.5, market_price=yes_price, market_id=market_id,
            external_prior=external_prior
        )

        # EV calculation (Doc 2, Eq. 4): EV = p^ - p
        ev_yes = true_prob - yes_price
        ev_no = (1 - true_prob) - no_price

        # LMSR inefficiency check (Doc 1, Sec. 4)
        inefficiency = self.lmsr.detect_inefficiency(
            market_price=yes_price,
            model_price=true_prob,
            threshold=self.config.inefficiency_threshold
        )

        if inefficiency["is_inefficient"]:
            dur = market.get("_duration_details", {})
            hrs_str = f" | {dur.get('hours_remaining', '?'):.0f}hrs left" if dur else ""
            logger.info(f"INEFFICIENCY | {question[:55]}{hrs_str}")
            logger.info(f"   Market={yes_price:.3f} Model={true_prob:.3f} "
                       f"EV(YES)={ev_yes:+.3f} EV(NO)={ev_no:+.3f}")

        # Trade if EV meets threshold
        best_ev = max(ev_yes, ev_no)
        best_side = "YES" if ev_yes >= ev_no else "NO"
        best_price = yes_price if best_side == "YES" else no_price

        if best_ev >= self.config.min_ev_threshold:
            size = self.position_mgr.calculate_position_size(
                ev=best_ev,
                price=best_price,
                bankroll=self.position_mgr.current_bankroll
            )
            if size >= self.config.min_trade_usd and self.position_mgr.can_trade:
                await self._place_entry(
                    market_id=market_id, question=question,
                    side=best_side, price=best_price,
                    size=size, ev=best_ev, true_prob=true_prob,
                    strategy="BAYESIAN_EV",
                    duration_details=market.get("_duration_details", {})
                )

    # ── Spread Scalp Loop ──────────────────────────────────────────────────────

    async def _scalp_loop(self):
        """Strategy 1: Check top-volume markets for wide spreads every 15s."""
        if not self.active_config.scalp_enabled:
            return

        while self.running:
            try:
                top_markets = await self.scanner.get_top_volume_markets(n=15)

                for market in top_markets:
                    market_id = market.get("condition_id", "")
                    if not market_id:
                        continue

                    prices = await self.scanner.get_market_prices(market_id)
                    if not prices:
                        continue

                    should_scalp, signal = self.scalper.should_scalp(prices)

                    if should_scalp:
                        size = min(
                            self.config.max_position_usd * 0.5,
                            self.position_mgr.current_bankroll * 0.02
                        )
                        if size >= self.config.min_trade_usd and self.position_mgr.can_trade:
                            await self._place_entry(
                                market_id=market_id,
                                question=market.get("question", "")[:60],
                                side="YES",
                                price=signal["entry_price"],
                                size=size,
                                ev=signal["expected_profit_pct"],
                                true_prob=signal["entry_price"] + self.active_config.scalp_target_cents,
                                strategy="SPREAD_SCALP",
                                scalp_target=signal["target_price"],
                                scalp_stop=signal["stop_price"]
                            )

                await asyncio.sleep(15)

            except Exception as e:
                logger.error(f"Scalp loop error: {e}")
                await asyncio.sleep(10)

    # ── Active Exit Monitor ────────────────────────────────────────────────────

    async def _active_monitor_loop(self):
        """Strategies 3 & 4: Take-Profit + Stop-Loss. Checks every 8 seconds."""
        while self.running:
            try:
                if self.position_mgr.positions:
                    actions = await self.active_monitor.monitor_positions(
                        positions=self.position_mgr.positions,
                        scanner=self.scanner,
                        executor=self.executor
                    )

                    for action in actions:
                        pos_id = action["position_id"]
                        if pos_id in self.position_mgr.positions:
                            pos = self.position_mgr.positions[pos_id]
                            pnl = action.get("pnl", 0)
                            self.position_mgr.current_bankroll += pos.size_usd + pnl
                            self.position_mgr.closed_positions.append(pos)
                            del self.position_mgr.positions[pos_id]

                            icon = "✅" if pnl >= 0 else "🔴"
                            sign = "+" if pnl >= 0 else ""
                            logger.success(f"{icon} EXIT | {pos.side} {pos.question[:38]} | "
                                          f"P&L: {sign}${pnl:.2f}")

                await asyncio.sleep(8)

            except Exception as e:
                logger.error(f"Monitor loop error: {e}")
                await asyncio.sleep(5)

    # ── Resolution & Stats Loops ───────────────────────────────────────────────

    async def _position_resolve_loop(self):
        while self.running:
            try:
                await self.position_mgr.check_resolved_positions(self.scanner)
                await asyncio.sleep(60)
            except Exception as e:
                logger.error(f"Resolve loop error: {e}")
                await asyncio.sleep(30)

    async def _stats_loop(self):
        while self.running:
            await asyncio.sleep(300)
            self.dashboard.print_stats(self.position_mgr.get_stats())

    # ── Order Placement ────────────────────────────────────────────────────────

    async def _place_entry(self, market_id, question, side, price, size,
                           ev, true_prob, strategy="BAYESIAN_EV",
                           scalp_target=None, scalp_stop=None,
                           duration_details=None):
        trade = {
            "market_id": market_id, "question": question,
            "side": side, "price": price,
            "size": size, "ev": ev, "true_prob": true_prob,
        }

        result = await self.executor._paper_execute(trade) \
            if self.config.paper_trading else \
            await self.executor.place_order(trade)

        if result["success"]:
            pos = self.position_mgr.record_paper_trade(trade) \
                if self.config.paper_trading else \
                self.position_mgr.record_live_trade(trade, result)

            pos.strategy = strategy
            pos.latest_model_prob = true_prob
            if scalp_target:
                pos.scalp_target = scalp_target
            if scalp_stop:
                pos.scalp_stop = scalp_stop

            mode = "PAPER" if self.config.paper_trading else "LIVE"
            tp = price + self.active_config.take_profit_price_move
            sl = price - self.active_config.stop_loss_price_move
            dur_str = ""
            if duration_details:
                dur_str = f" | {duration_details.get('hours_remaining', '?'):.0f}hrs"

            logger.success(
                f"[{mode}][{strategy}] {side} {question[:40]}{dur_str}\n"
                f"   Entry={price:.3f} Size=${size:.2f} EV={ev:+.3f} | "
                f"TP={tp:.3f} SL={sl:.3f}"
            )

    def _shutdown(self):
        logger.info("Shutdown signal received...")
        self.running = False

        # Save open positions to disk so exit_all.py can find them
        self.position_mgr.graceful_shutdown_save()

        n_open = len([p for p in self.position_mgr.positions.values() if p.status == "open"])
        if n_open > 0:
            print(f"\n{'='*60}")
            print(f"  ⚠️  You have {n_open} open position(s)!")
            print(f"  Run: python exit_all.py --status   (to view)")
            print(f"  Run: python exit_all.py            (to close all)")
            print(f"  Run: python exit_all.py --force    (to close without prompt)")
            print(f"{'='*60}\n")

        for task in asyncio.all_tasks():
            task.cancel()

    def _print_summary(self):
        self.dashboard.print_final_summary(self.position_mgr.get_stats())


def main():
    config = BotConfig(
        api_key=os.getenv("POLYMARKET_API_KEY", ""),
        api_secret=os.getenv("POLYMARKET_API_SECRET", ""),
        api_passphrase=os.getenv("POLYMARKET_PASSPHRASE", ""),
        private_key=os.getenv("POLYMARKET_PRIVATE_KEY", ""),
        paper_trading=os.getenv("PAPER_TRADING", "true").lower() == "true",
        liquidity_param=float(os.getenv("LIQUIDITY_PARAM", "100000")),
        min_ev_threshold=float(os.getenv("MIN_EV_THRESHOLD", "0.05")),
        inefficiency_threshold=float(os.getenv("INEFFICIENCY_THRESHOLD", "0.04")),
        max_position_usd=float(os.getenv("MAX_POSITION_USD", "500")),
        min_trade_usd=float(os.getenv("MIN_TRADE_USD", "10")),
        initial_bankroll=float(os.getenv("INITIAL_BANKROLL", "10000")),
        scan_interval_seconds=int(os.getenv("SCAN_INTERVAL", "30")),
        market_category=os.getenv("MARKET_CATEGORY", "all"),
        min_liquidity=float(os.getenv("MIN_MARKET_LIQUIDITY", "5000")),
        kelly_fraction=float(os.getenv("KELLY_FRACTION", "0.25")),
        news_api_key=os.getenv("NEWS_API_KEY", ""),
        sports_api_key=os.getenv("SPORTS_API_KEY", ""),
    )

    active_config = ActiveTradingConfig(
        scalp_enabled=os.getenv("SCALP_ENABLED", "true").lower() == "true",
        scalp_target_cents=float(os.getenv("SCALP_TARGET_CENTS", "0.04")),
        scalp_min_spread=float(os.getenv("SCALP_MIN_SPREAD", "0.03")),
        scalp_max_hold_minutes=int(os.getenv("SCALP_MAX_HOLD_MINUTES", "120")),
        short_duration_enabled=os.getenv("SHORT_DURATION_ENABLED", "true").lower() == "true",
        max_hours_to_resolve=int(os.getenv("MAX_HOURS_TO_RESOLVE", "72")),
        prefer_hours_to_resolve=int(os.getenv("PREFER_HOURS_TO_RESOLVE", "24")),
        take_profit_enabled=os.getenv("TAKE_PROFIT_ENABLED", "true").lower() == "true",
        take_profit_pct=float(os.getenv("TAKE_PROFIT_PCT", "0.15")),
        take_profit_price_move=float(os.getenv("TAKE_PROFIT_PRICE_MOVE", "0.08")),
        stop_loss_enabled=os.getenv("STOP_LOSS_ENABLED", "true").lower() == "true",
        stop_loss_pct=float(os.getenv("STOP_LOSS_PCT", "0.25")),
        stop_loss_price_move=float(os.getenv("STOP_LOSS_PRICE_MOVE", "0.10")),
        stop_loss_ev_flip=os.getenv("STOP_LOSS_EV_FLIP", "true").lower() == "true",
    )

    # Auto-enable signal sources based on whether API keys are present
    config.news_enabled = bool(config.news_api_key)
    config.sports_signal_enabled = bool(config.sports_api_key)
    # CoinGecko and Reddit need no keys — always enabled unless user turns off
    config.crypto_signal_enabled = os.getenv("CRYPTO_SIGNAL_ENABLED", "true").lower() == "true"
    config.social_signal_enabled = os.getenv("SOCIAL_SIGNAL_ENABLED", "true").lower() == "true"

    bot = PolymarketBot(config, active_config)
    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
