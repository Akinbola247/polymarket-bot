"""
Position Manager
Tracks open positions, P&L, bankroll management.
Implements EV-based sizing from Doc 2, Equation 4: EV = p̂ - p

v2 additions:
- Saves all open positions to disk (logs/open_positions.json) after every trade
- exit_all.py reads this file to know what to close
- Graceful shutdown hook saves final state before exit
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict
from loguru import logger
from utils.config import BotConfig

POSITIONS_FILE = "logs/open_positions.json"


@dataclass
class Position:
    """Represents an open or closed position."""
    position_id: str
    market_id: str
    question: str
    side: str           # YES or NO
    entry_price: float
    size_usd: float
    shares: float
    ev_at_entry: float
    true_prob_at_entry: float
    timestamp: float = field(default_factory=time.time)
    status: str = "open"    # open, closed, resolved
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    resolved_outcome: Optional[str] = None
    strategy: str = "BAYESIAN_EV"
    latest_model_prob: Optional[float] = None
    scalp_target: Optional[float] = None
    scalp_stop: Optional[float] = None


class PositionManager:
    """
    Manages portfolio of prediction market positions.

    Key functions:
    - EV-based position sizing (Doc 2, Eq. 4)
    - Kelly-fractional bet sizing
    - Portfolio risk management
    - P&L tracking
    """

    def __init__(self, config: BotConfig):
        self.config = config
        self.current_bankroll = config.initial_bankroll
        self.initial_bankroll = config.initial_bankroll
        self.positions: Dict[str, Position] = {}
        self.closed_positions: List[Position] = []
        self._position_counter = 0

        logger.info(f"PositionManager | Bankroll: ${self.current_bankroll:,.2f} | "
                   f"Max per trade: ${config.max_position_usd}")

    def calculate_position_size(self, ev: float, price: float, bankroll: float) -> float:
        """
        Calculate position size using fractional Kelly criterion.

        Based on EV formula from Doc 2, Eq. 4: EV = p̂ - p
        Kelly fraction: f* = EV / (1 - price) for YES positions

        Args:
            ev: Expected value (p̂ - p), must be positive
            price: Current market price
            bankroll: Available capital

        Returns:
            Recommended position size in USD
        """
        if ev <= 0:
            return 0.0

        # Kelly formula for binary prediction markets
        # For YES: f = (p̂ - p) / (1 - p)
        # This is the fraction of bankroll to bet
        kelly_denom = max(1.0 - price, 0.01)
        full_kelly_fraction = ev / kelly_denom

        # Apply Kelly multiplier (0.25x default - Doc 2 warns NEVER full Kelly)
        kelly_fraction = getattr(self.config, 'kelly_fraction', 0.25)
        adjusted_fraction = kelly_fraction * full_kelly_fraction

        # Hard caps
        max_fraction = 0.05  # Max 5% of bankroll per single trade
        position_fraction = min(adjusted_fraction, max_fraction)

        raw_size = bankroll * position_fraction

        # Apply absolute dollar limits
        size = min(raw_size, self.config.max_position_usd)
        size = max(size, 0.0)

        logger.debug(f"Position sizing | EV={ev:.3f} | price={price:.3f} | "
                    f"Kelly={full_kelly_fraction:.3f} | adj={adjusted_fraction:.3f} | "
                    f"size=${size:.2f}")

        return round(size, 2)

    def record_paper_trade(self, trade: Dict) -> Position:
        """Record a paper trade as an open position."""
        self._position_counter += 1
        pos_id = f"POS-{self._position_counter:06d}"

        shares = trade["size"] / trade["price"] if trade["price"] > 0 else 0

        position = Position(
            position_id=pos_id,
            market_id=trade["market_id"],
            question=trade["question"],
            side=trade["side"],
            entry_price=trade["price"],
            size_usd=trade["size"],
            shares=shares,
            ev_at_entry=trade["ev"],
            true_prob_at_entry=trade["true_prob"],
        )

        self.positions[pos_id] = position
        self.current_bankroll -= trade["size"]

        logger.debug(f"Position opened: {pos_id} | {trade['side']} {trade['question'][:30]} | "
                    f"${trade['size']:.2f} @ {trade['price']:.3f}")
        self.save_to_disk()  # Persist to disk for exit_all.py
        return position

    def record_live_trade(self, trade: Dict, execution_result: Dict) -> Position:
        """Record a live executed trade."""
        self._position_counter += 1
        pos_id = f"LIVE-{self._position_counter:06d}"

        fill_price = execution_result.get("filled_price", trade["price"])
        fill_size = execution_result.get("filled_size", trade["size"])
        shares = fill_size / fill_price if fill_price > 0 else 0

        position = Position(
            position_id=pos_id,
            market_id=trade["market_id"],
            question=trade["question"],
            side=trade["side"],
            entry_price=fill_price,
            size_usd=fill_size,
            shares=shares,
            ev_at_entry=trade["ev"],
            true_prob_at_entry=trade["true_prob"],
        )

        self.positions[pos_id] = position
        self.current_bankroll -= fill_size
        self.save_to_disk()  # Persist to disk for exit_all.py
        return position

    async def check_resolved_positions(self, scanner) -> List[Position]:
        """
        Check open positions for resolution.
        Called periodically to update P&L.
        """
        resolved = []
        for pos_id, pos in list(self.positions.items()):
            if pos.status != "open":
                continue

            # Check if market resolved
            outcome = await scanner.check_market_resolved(pos.market_id)
            if outcome:
                won = (outcome == pos.side)
                exit_price = 1.0 if won else 0.0
                pnl = pos.shares - pos.size_usd if won else -pos.size_usd

                pos.status = "resolved"
                pos.exit_price = exit_price
                pos.pnl = pnl
                pos.resolved_outcome = outcome

                self.current_bankroll += (pos.size_usd + pnl)
                self.closed_positions.append(pos)
                del self.positions[pos_id]

                emoji = "✅" if won else "❌"
                logger.info(f"{emoji} Position resolved: {pos_id} | {outcome} | "
                           f"P&L: ${pnl:+.2f} | Q: {pos.question[:40]}")
                resolved.append(pos)

        return resolved

    def get_stats(self) -> Dict:
        """Compute comprehensive performance statistics."""
        closed = self.closed_positions
        open_positions = list(self.positions.values())

        total_trades = len(closed)
        wins = [p for p in closed if p.pnl and p.pnl > 0]
        losses = [p for p in closed if p.pnl and p.pnl < 0]

        total_pnl = sum(p.pnl for p in closed if p.pnl is not None)
        total_invested = sum(p.size_usd for p in closed)
        roi = (total_pnl / total_invested * 100) if total_invested > 0 else 0

        win_rate = len(wins) / max(total_trades, 1)
        avg_win = (sum(p.pnl for p in wins) / len(wins)) if wins else 0
        avg_loss = (sum(p.pnl for p in losses) / len(losses)) if losses else 0
        profit_factor = (sum(p.pnl for p in wins) / abs(sum(p.pnl for p in losses))
                        if losses and wins else float('inf'))

        # Open position value
        open_value = sum(p.size_usd for p in open_positions)
        avg_ev = (sum(p.ev_at_entry for p in open_positions) / len(open_positions)
                 if open_positions else 0)

        return {
            "bankroll_current": self.current_bankroll,
            "bankroll_initial": self.initial_bankroll,
            "total_pnl": total_pnl,
            "roi_pct": roi,
            "total_trades": total_trades,
            "open_positions": len(open_positions),
            "open_value_usd": open_value,
            "win_rate": win_rate,
            "wins": len(wins),
            "losses": len(losses),
            "avg_win_usd": avg_win,
            "avg_loss_usd": avg_loss,
            "profit_factor": profit_factor,
            "avg_entry_ev": avg_ev,
        }

    @property
    def total_exposure(self) -> float:
        """Total USD currently at risk."""
        return sum(p.size_usd for p in self.positions.values())

    @property
    def can_trade(self) -> bool:
        """Whether we have sufficient capital and haven't hit risk limits."""
        return (self.current_bankroll >= self.config.min_trade_usd and
                self.total_exposure < self.current_bankroll * 0.5)  # Max 50% exposed

    # ── Disk Persistence ──────────────────────────────────────────────────────

    def save_to_disk(self):
        """
        Save all open positions to disk after every trade.
        exit_all.py reads this file to know what positions exist.
        """
        try:
            Path("logs").mkdir(exist_ok=True)
            data = {
                "saved_at": time.time(),
                "bankroll": self.current_bankroll,
                "open_positions": [
                    {
                        "position_id": p.position_id,
                        "market_id": p.market_id,
                        "question": p.question,
                        "side": p.side,
                        "entry_price": p.entry_price,
                        "size_usd": p.size_usd,
                        "shares": p.shares,
                        "ev_at_entry": p.ev_at_entry,
                        "true_prob_at_entry": p.true_prob_at_entry,
                        "timestamp": p.timestamp,
                        "strategy": getattr(p, "strategy", "BAYESIAN_EV"),
                        "latest_model_prob": getattr(p, "latest_model_prob", None),
                        "scalp_target": getattr(p, "scalp_target", None),
                        "scalp_stop": getattr(p, "scalp_stop", None),
                    }
                    for p in self.positions.values()
                    if p.status == "open"
                ]
            }
            with open(POSITIONS_FILE, "w") as f:
                json.dump(data, f, indent=2)
            logger.debug(f"State saved: {len(data['open_positions'])} open position(s)")
        except Exception as e:
            logger.error(f"Failed to save positions to disk: {e}")

    def graceful_shutdown_save(self):
        """Call this on Ctrl+C / SIGTERM to ensure state is persisted."""
        self.save_to_disk()
        n = len([p for p in self.positions.values() if p.status == "open"])
        if n > 0:
            logger.warning(f"⚠️  Bot stopped with {n} open position(s)!")
            logger.warning(f"   Run 'python exit_all.py' to close them all.")
            logger.warning(f"   Run 'python exit_all.py --status' to see them.")
        else:
            logger.info("✅ No open positions. Clean shutdown.")
