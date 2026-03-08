"""
Emergency Exit Script — exit_all.py
=====================================
Run this anytime to immediately close ALL open positions at market price.

Usage:
    python exit_all.py                  # Interactive confirmation
    python exit_all.py --force          # No confirmation, just exit everything
    python exit_all.py --dry-run        # Show what would be closed, no orders placed
    python exit_all.py --status         # Just show open positions, do nothing

This script works INDEPENDENTLY of the main bot.
You can run it while the bot is running OR after stopping it.
"""

import asyncio
import argparse
import json
import os
import sys
import time
from pathlib import Path
from loguru import logger
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

load_dotenv()

from core.market_scanner import MarketScanner
from core.order_executor import OrderExecutor
from utils.config import BotConfig

# ── Simple coloured logger for standalone script ──────────────────────────────
logger.remove()
logger.add(
    sys.stdout,
    colorize=True,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}"
)
logger.add(
    "logs/exit_all_{time:YYYY-MM-DD}.log",
    level="DEBUG",
    rotation="1 day"
)

POSITIONS_FILE = "logs/open_positions.json"


async def load_open_positions() -> list:
    """
    Load open positions from the positions state file.
    The bot saves state to logs/open_positions.json on every trade.
    """
    if not Path(POSITIONS_FILE).exists():
        logger.warning(f"No positions file found at {POSITIONS_FILE}")
        logger.info("Either no trades have been made, or the file was deleted.")
        return []

    try:
        with open(POSITIONS_FILE, "r") as f:
            data = json.load(f)
        positions = data.get("open_positions", [])
        logger.info(f"Loaded {len(positions)} open position(s) from state file")
        return positions
    except Exception as e:
        logger.error(f"Failed to load positions file: {e}")
        return []


def display_positions(positions: list):
    """Print a clean table of all open positions."""
    if not positions:
        print("\n  ✅ No open positions found.\n")
        return

    print("\n" + "═" * 70)
    print("  📋 OPEN POSITIONS")
    print("═" * 70)
    print(f"  {'#':<4} {'Side':<5} {'Entry':>6} {'Size':>8} {'Question':<35}")
    print("─" * 70)

    total_exposed = 0
    for i, pos in enumerate(positions, 1):
        question = pos.get("question", "Unknown")[:34]
        side = pos.get("side", "?")
        entry = pos.get("entry_price", 0)
        size = pos.get("size_usd", 0)
        total_exposed += size
        age_mins = (time.time() - pos.get("timestamp", time.time())) / 60

        print(f"  {i:<4} {side:<5} {entry:>6.3f} ${size:>7.2f}  {question}")
        print(f"       Strategy: {pos.get('strategy', 'N/A')} | "
              f"Age: {age_mins:.0f}min | ID: {pos.get('position_id', '?')}")

    print("─" * 70)
    print(f"  Total exposed: ${total_exposed:.2f} across {len(positions)} position(s)")
    print("═" * 70 + "\n")


async def close_position(pos: dict, scanner: MarketScanner,
                          executor: OrderExecutor, dry_run: bool) -> dict:
    """
    Close a single position at current market price.

    For YES positions → sell YES (or equivalently buy NO to offset)
    For NO positions  → sell NO
    """
    market_id = pos.get("market_id", "")
    question = pos.get("question", "Unknown")
    side = pos.get("side", "YES")
    entry_price = pos.get("entry_price", 0.5)
    size_usd = pos.get("size_usd", 0)
    shares = pos.get("shares", 0)

    # Fetch current price
    prices = await scanner.get_market_prices(market_id)
    if not prices:
        logger.warning(f"  ⚠️  Could not fetch price for {question[:40]} — SKIPPING")
        return {"success": False, "reason": "price_fetch_failed", "position": pos}

    current_price = prices.get(side, entry_price)

    # Calculate P&L
    if side == "YES":
        pnl = (current_price - entry_price) * shares
    else:
        pnl = (entry_price - current_price) * shares

    sign = "+" if pnl >= 0 else ""
    icon = "✅" if pnl >= 0 else "🔴"

    logger.info(f"  {icon} CLOSING: {side} {question[:42]}")
    logger.info(f"     Entry={entry_price:.3f} | Current={current_price:.3f} | "
               f"P&L={sign}${pnl:.2f}")

    if dry_run:
        logger.info(f"     [DRY RUN] Would place exit order — no actual order sent")
        return {"success": True, "dry_run": True, "pnl": pnl, "position": pos}

    # Place the closing order
    # Closing a YES position = sell YES back into the market
    exit_trade = {
        "market_id": market_id,
        "question": question,
        "side": side,
        "price": current_price,
        "size": size_usd,
        "ev": 0,
        "true_prob": current_price,
    }

    result = await executor.place_order(exit_trade)

    if result["success"]:
        logger.success(f"     Order placed: {result.get('order_id', 'N/A')} | "
                      f"Fill={result.get('filled_price', current_price):.3f}")
    else:
        logger.error(f"     Order FAILED: {result.get('error', 'Unknown error')}")

    return {
        "success": result["success"],
        "pnl": pnl,
        "current_price": current_price,
        "order_id": result.get("order_id"),
        "position": pos,
        "error": result.get("error"),
    }


def clear_positions_file():
    """Clear the positions state file after all exits."""
    try:
        with open(POSITIONS_FILE, "w") as f:
            json.dump({"open_positions": [], "last_cleared": time.time()}, f)
        logger.debug("Positions state file cleared")
    except Exception as e:
        logger.warning(f"Could not clear positions file: {e}")


async def exit_all(force: bool = False, dry_run: bool = False, status_only: bool = False):
    """Main exit-all logic."""

    print("\n" + "🚨 " * 20)
    print("  POLYMARKET EMERGENCY EXIT")
    print("🚨 " * 20 + "\n")

    # Load positions
    positions = await load_open_positions()

    if status_only:
        display_positions(positions)
        return

    if not positions:
        logger.info("Nothing to close. Exiting.")
        return

    # Show what we're about to close
    display_positions(positions)

    if dry_run:
        logger.info("DRY RUN MODE — no real orders will be placed\n")

    # Confirmation prompt (unless --force)
    if not force and not dry_run:
        print("  ⚠️  This will close ALL positions at current market prices.")
        print("  ⚠️  You may receive less than your entry price.\n")
        confirm = input("  Type 'EXIT ALL' to confirm, or anything else to cancel: ").strip()
        if confirm != "EXIT ALL":
            print("\n  Cancelled. No positions were closed.\n")
            return

    # Build config from env
    config = BotConfig(
        api_key=os.getenv("POLYMARKET_API_KEY", ""),
        api_secret=os.getenv("POLYMARKET_API_SECRET", ""),
        api_passphrase=os.getenv("POLYMARKET_PASSPHRASE", ""),
        private_key=os.getenv("POLYMARKET_PRIVATE_KEY", ""),
        paper_trading=os.getenv("PAPER_TRADING", "true").lower() == "true",
        initial_bankroll=0,
        min_trade_usd=0,
        max_position_usd=999999,
        min_liquidity=0,
    )

    scanner = MarketScanner(config)
    executor = OrderExecutor(config)

    if config.paper_trading:
        logger.info("📝 PAPER MODE — simulating exits (no real orders)")
    else:
        logger.warning("💰 LIVE MODE — placing REAL exit orders!")

    # Close all positions
    print(f"\n  Closing {len(positions)} position(s)...\n")
    results = []
    total_pnl = 0

    for pos in positions:
        result = await close_position(pos, scanner, executor, dry_run)
        results.append(result)
        if result.get("pnl"):
            total_pnl += result["pnl"]
        await asyncio.sleep(0.5)  # Small delay between orders

    # Summary
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    sign = "+" if total_pnl >= 0 else ""

    print("\n" + "═" * 70)
    print("  📊 EXIT SUMMARY")
    print("═" * 70)
    print(f"  Positions closed:  {len(successful)}/{len(positions)}")
    print(f"  Total P&L:         {sign}${total_pnl:.2f}")
    if failed:
        print(f"  Failed to close:   {len(failed)} (check logs!)")
        for r in failed:
            q = r["position"].get("question", "?")[:40]
            print(f"    ✗ {q} — {r.get('reason', r.get('error', 'unknown'))}")
    print("═" * 70 + "\n")

    # Clear state file if all closed successfully
    if not dry_run and not failed:
        clear_positions_file()
        logger.info("State file cleared — all positions closed.")
    elif not dry_run and failed:
        logger.warning(f"{len(failed)} position(s) failed to close. Check logs and retry.")

    await scanner.close()
    await executor.close()


def main():
    parser = argparse.ArgumentParser(
        description="Emergency exit — close all open Polymarket positions"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Skip confirmation prompt and exit everything immediately"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be closed without placing any orders"
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Just show open positions, do nothing"
    )
    args = parser.parse_args()

    asyncio.run(exit_all(
        force=args.force,
        dry_run=args.dry_run,
        status_only=args.status,
    ))


if __name__ == "__main__":
    main()
