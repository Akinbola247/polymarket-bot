"""
Polymarket Order Executor
Handles order placement via Polymarket CLOB API.
Target order execution latency: 690ms avg, 1400ms p99 (Doc 2, Table)
"""

import asyncio
import time
import hmac
import hashlib
import json
from typing import Dict, Optional
import httpx
from loguru import logger
from utils.config import BotConfig


CLOB_API = "https://clob.polymarket.com"


class OrderExecutor:
    """
    Executes orders on Polymarket CLOB.

    Supports:
    - Market orders (immediate fill)
    - Limit orders (GTC - Good Till Cancelled)
    - Paper trading mode (no real orders, full simulation)

    Latency budget (Doc 2): Order execution avg 690ms, p99 1400ms
    Total cycle: 828ms avg → we're competing for alpha against ~1s latency traders.
    """

    def __init__(self, config: BotConfig):
        self.config = config
        self.client = httpx.AsyncClient(timeout=15.0)
        self.paper_trades: list = []
        self._order_count = 0

        if config.paper_trading:
            logger.info("📝 OrderExecutor: PAPER TRADING MODE (no real money)")
        else:
            if not config.api_key:
                logger.warning("⚠️  No API key set! Live trading will fail.")
            logger.warning("💰 OrderExecutor: LIVE TRADING MODE — real money at risk!")

    async def place_order(self, trade: Dict) -> Dict:
        """
        Place an order. Routes to paper or live execution.

        Args:
            trade: Dict with market_id, side, price, size, question

        Returns:
            Result dict with success, order_id, filled_price, error
        """
        start_ms = time.time() * 1000

        if self.config.paper_trading:
            result = await self._paper_execute(trade)
        else:
            result = await self._live_execute(trade)

        elapsed_ms = (time.time() * 1000) - start_ms
        result["latency_ms"] = elapsed_ms

        if elapsed_ms > 1400:
            logger.warning(f"⚠️ Slow execution: {elapsed_ms:.0f}ms > p99 target (1400ms)")

        return result

    async def _paper_execute(self, trade: Dict) -> Dict:
        """
        Simulate order execution for paper trading.
        Adds realistic slippage simulation.
        """
        await asyncio.sleep(0.05)  # Simulate 50ms network delay

        # Simulate slippage: fills are slightly worse than quoted
        slippage = 0.001  # 0.1% slippage
        side = trade["side"]
        quoted_price = trade["price"]

        if side == "YES":
            fill_price = min(quoted_price + slippage, 0.99)
        else:
            fill_price = max(quoted_price - slippage, 0.01)

        self._order_count += 1
        order_id = f"PAPER-{self._order_count:06d}"

        self.paper_trades.append({
            **trade,
            "fill_price": fill_price,
            "order_id": order_id,
            "timestamp": time.time(),
            "mode": "paper"
        })

        logger.debug(f"Paper order: {order_id} | {side} @ {fill_price:.4f} (quoted {quoted_price:.4f})")

        return {
            "success": True,
            "order_id": order_id,
            "filled_price": fill_price,
            "filled_size": trade["size"],
            "slippage": abs(fill_price - quoted_price),
            "mode": "paper"
        }

    async def _live_execute(self, trade: Dict) -> Dict:
        """
        Execute a real order on Polymarket CLOB.

        Requires valid API credentials in .env:
        - POLYMARKET_API_KEY
        - POLYMARKET_API_SECRET
        - POLYMARKET_PASSPHRASE
        - POLYMARKET_PRIVATE_KEY (for EIP-712 signing)
        """
        try:
            # Build order payload
            # Polymarket CLOB uses EIP-712 signed orders
            timestamp = str(int(time.time() * 1000))
            order = {
                "market": trade["market_id"],
                "side": trade["side"],
                "type": "LIMIT",
                "price": str(round(trade["price"], 4)),
                "size": str(round(trade["size"], 2)),
                "timeInForce": "GTC",
            }

            # Generate HMAC signature
            message = timestamp + "POST" + "/order" + json.dumps(order)
            signature = hmac.new(
                self.config.api_secret.encode(),
                message.encode(),
                hashlib.sha256
            ).hexdigest()

            headers = {
                "POLY-API-KEY": self.config.api_key,
                "POLY-SIGNATURE": signature,
                "POLY-TIMESTAMP": timestamp,
                "POLY-PASSPHRASE": self.config.api_passphrase,
                "Content-Type": "application/json",
            }

            response = await self.client.post(
                f"{CLOB_API}/order",
                json=order,
                headers=headers
            )
            response.raise_for_status()

            data = response.json()
            order_id = data.get("orderID", data.get("id", "unknown"))

            logger.info(f"✅ Live order placed: {order_id} | "
                       f"{trade['side']} ${trade['size']:.2f} @ {trade['price']:.4f}")

            return {
                "success": True,
                "order_id": order_id,
                "filled_price": float(data.get("price", trade["price"])),
                "filled_size": float(data.get("size", trade["size"])),
                "raw_response": data,
                "mode": "live"
            }

        except httpx.HTTPStatusError as e:
            error_msg = f"HTTP {e.response.status_code}: {e.response.text[:200]}"
            logger.error(f"Order failed: {error_msg}")
            return {"success": False, "error": error_msg, "mode": "live"}

        except Exception as e:
            logger.error(f"Order execution error: {e}")
            return {"success": False, "error": str(e), "mode": "live"}

    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order."""
        if self.config.paper_trading:
            logger.debug(f"Paper cancel: {order_id}")
            return True
        try:
            response = await self.client.delete(
                f"{CLOB_API}/order/{order_id}",
                headers=self._auth_headers("DELETE", f"/order/{order_id}", "")
            )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Cancel order failed: {e}")
            return False

    def _auth_headers(self, method: str, path: str, body: str) -> Dict[str, str]:
        """Generate authentication headers for CLOB API."""
        timestamp = str(int(time.time() * 1000))
        message = timestamp + method + path + body
        signature = hmac.new(
            self.config.api_secret.encode(),
            message.encode(),
            hashlib.sha256
        ).hexdigest()
        return {
            "POLY-API-KEY": self.config.api_key,
            "POLY-SIGNATURE": signature,
            "POLY-TIMESTAMP": timestamp,
            "POLY-PASSPHRASE": self.config.api_passphrase,
        }

    async def close(self):
        await self.client.aclose()
