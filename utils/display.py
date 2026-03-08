"""Terminal dashboard for bot performance display."""
from loguru import logger


class Dashboard:
    def print_stats(self, stats: dict):
        roi = stats.get('roi_pct', 0)
        pnl = stats.get('total_pnl', 0)
        pf = stats.get('profit_factor', 0)
        pf_str = f"{pf:.2f}" if pf != float('inf') else "∞"
        sign = "+" if pnl >= 0 else ""

        logger.info("─" * 60)
        logger.info("📊 PERFORMANCE SNAPSHOT")
        logger.info(f"   Bankroll:  ${stats.get('bankroll_current', 0):>10,.2f}  "
                   f"({sign}${pnl:,.2f} | {sign}{roi:.1f}% ROI)")
        logger.info(f"   Trades:    {stats.get('total_trades', 0)} closed | "
                   f"{stats.get('open_positions', 0)} open (${stats.get('open_value_usd', 0):.0f} exposed)")
        logger.info(f"   Win Rate:  {stats.get('win_rate', 0):.1%}  "
                   f"W:{stats.get('wins', 0)} L:{stats.get('losses', 0)}  "
                   f"Profit Factor: {pf_str}")
        logger.info("─" * 60)

    def print_final_summary(self, stats: dict):
        logger.info("=" * 60)
        logger.info("🏁 BOT SESSION SUMMARY")
        self.print_stats(stats)
        logger.info("=" * 60)
