"""
LMSR Pricing Engine
Implements: QR-PM-2026-0041 Doc 1 - Logarithmic Market Scoring Rule
Formulas: Cost Function (Eq.1), Price/Softmax (Eq.3), Trade Cost (Eq.4), Inefficiency Signal (Sec.4)
"""

import numpy as np
from typing import List, Tuple, Dict
from loguru import logger


class LMSRPricer:
    """
    Implements the LMSR cost function and pricing mechanism.

    The LMSR is a proper scoring rule used as a market maker mechanism.
    Key property: prices = softmax(q/b), identical to neural network classifiers.

    Reference: Doc 1 (QR-PM-2026-0041), Sections 1-4
    """

    def __init__(self, b: float = 100_000):
        """
        Args:
            b: Liquidity parameter. Controls market depth.
               Larger b → more liquidity, tighter spreads, higher max loss.
               Max market maker loss = b * ln(n)   [Doc 1, Eq. 2]
        """
        self.b = b
        logger.debug(f"LMSRPricer initialized | b={b:,.0f} | "
                    f"Max loss (binary): ${b * np.log(2):,.0f}")

    # ─── Core Cost Function ────────────────────────────────────────────────────

    def cost(self, quantities: List[float]) -> float:
        """
        LMSR Cost Function — C(q) = b · ln(Σ e^(q_i/b))
        [Doc 1, Equation 1]

        Args:
            quantities: Vector of outstanding shares q = (q1, q2, ..., qn)

        Returns:
            Market cost function value C(q)
        """
        q = np.array(quantities, dtype=float)
        # Use log-sum-exp trick for numerical stability
        max_q = np.max(q / self.b)
        log_sum = max_q + np.log(np.sum(np.exp(q / self.b - max_q)))
        return self.b * log_sum

    def prices(self, quantities: List[float]) -> np.ndarray:
        """
        Instantaneous price vector — p_i(q) = e^(q_i/b) / Σ e^(q_j/b)
        This is the softmax function. [Doc 1, Equation 3]

        Args:
            quantities: Outstanding quantity vector

        Returns:
            Price vector where Σ p_i = 1 and p_i ∈ (0, 1) ∀ i
        """
        q = np.array(quantities, dtype=float)
        # Numerically stable softmax
        shifted = q / self.b - np.max(q / self.b)
        exp_q = np.exp(shifted)
        return exp_q / np.sum(exp_q)

    def price_outcome(self, quantities: List[float], outcome_idx: int) -> float:
        """Price of a single outcome i. [Doc 1, Eq. 3]"""
        return float(self.prices(quantities)[outcome_idx])

    # ─── Trade Cost ────────────────────────────────────────────────────────────

    def trade_cost(self, quantities: List[float], outcome_idx: int, delta: float) -> float:
        """
        Cost to move outcome i from q_i to q_i + δ.
        Cost = C(q1,...,q_i+δ,...,qn) - C(q1,...,q_i,...,qn)
        [Doc 1, Equation 4]

        Args:
            quantities: Current quantity vector
            outcome_idx: Index of outcome being traded
            delta: Quantity change (positive = buy, negative = sell)

        Returns:
            Cost of the trade in dollars
        """
        q_before = list(quantities)
        q_after = list(quantities)
        q_after[outcome_idx] += delta

        cost_before = self.cost(q_before)
        cost_after = self.cost(q_after)
        return cost_after - cost_before

    def shares_for_cost(self, quantities: List[float], outcome_idx: int,
                        budget: float, tol: float = 0.01) -> float:
        """
        Inverse: how many shares can I buy for a given dollar budget?
        Uses binary search on the trade_cost function.

        Args:
            quantities: Current quantity vector
            outcome_idx: Outcome to buy
            budget: Dollar amount to spend
            tol: Tolerance for binary search

        Returns:
            Number of shares purchasable
        """
        lo, hi = 0.0, budget * 100  # Upper bound: can't buy more shares than 100x budget
        for _ in range(50):
            mid = (lo + hi) / 2
            cost = self.trade_cost(quantities, outcome_idx, mid)
            if abs(cost - budget) < tol:
                return mid
            elif cost < budget:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    # ─── Maximum Market Maker Loss ─────────────────────────────────────────────

    def max_loss(self, n_outcomes: int) -> float:
        """
        Maximum possible market maker loss: L_max = b · ln(n)
        [Doc 1, Equation 2]

        Args:
            n_outcomes: Number of mutually exclusive outcomes

        Returns:
            Maximum dollar loss for the market maker
        """
        return self.b * np.log(n_outcomes)

    # ─── Inefficiency Detection ────────────────────────────────────────────────

    def detect_inefficiency(self, market_price: float, model_price: float,
                             threshold: float = 0.04) -> Dict:
        """
        Entry Condition — Detect market pricing inefficiency.
        [Doc 1, Section 4]

        An inefficiency exists when |market_price - model_price| > threshold.
        The larger the gap, the stronger the signal.

        Args:
            market_price: Current market-implied probability
            model_price: Our Bayesian model's true probability estimate
            threshold: Minimum gap to consider actionable (default 4%)

        Returns:
            Dict with is_inefficient, gap, direction, signal_strength
        """
        gap = model_price - market_price
        abs_gap = abs(gap)

        # Signal strength: 0 = no edge, 1 = maximum edge (market at 0 or 1)
        signal_strength = abs_gap / max(threshold, 0.001)

        return {
            "is_inefficient": abs_gap > threshold,
            "gap": gap,
            "abs_gap": abs_gap,
            "direction": "UNDERPRICED" if gap > 0 else "OVERPRICED",
            "signal_strength": signal_strength,
            "market_price": market_price,
            "model_price": model_price,
            "recommended_action": "BUY YES" if gap > 0 else "BUY NO",
        }

    def implied_quantities(self, prices: List[float]) -> np.ndarray:
        """
        Recover implied quantities from observed prices.
        Inverse of the softmax: q_i = b · ln(p_i) + constant
        (Constant cancels in price ratios)

        Args:
            prices: Observed probability vector (must sum to 1)

        Returns:
            Implied quantity vector (relative, not absolute)
        """
        p = np.array(prices, dtype=float)
        p = np.clip(p, 1e-10, 1 - 1e-10)  # Avoid log(0)
        return self.b * np.log(p)

    # ─── Analytics ────────────────────────────────────────────────────────────

    def price_impact(self, quantities: List[float], outcome_idx: int,
                     delta: float) -> float:
        """
        How much does buying delta shares move the price?

        Returns:
            Price impact in probability points
        """
        p_before = self.price_outcome(quantities, outcome_idx)
        q_after = list(quantities)
        q_after[outcome_idx] += delta
        p_after = self.price_outcome(q_after, outcome_idx)
        return p_after - p_before

    def optimal_trade_size(self, quantities: List[float], outcome_idx: int,
                           model_price: float, max_budget: float) -> Tuple[float, float]:
        """
        Find optimal trade size that maximizes EV without excessive price impact.

        Heuristic: buy until market price reaches ~80% of the way to model price.

        Returns:
            (optimal_delta_shares, optimal_cost_usd)
        """
        market_p = self.price_outcome(quantities, outcome_idx)
        target_p = market_p + 0.8 * (model_price - market_p)

        # Find delta that gets us to target price
        # p_i(q + δ·e_i) = target_p
        # This requires numerical search
        lo, hi = 0.0, max_budget * 10
        for _ in range(50):
            mid = (lo + hi) / 2
            q_test = list(quantities)
            q_test[outcome_idx] += mid
            p_test = self.price_outcome(q_test, outcome_idx)
            if abs(p_test - target_p) < 0.001:
                break
            elif p_test < target_p:
                lo = mid
            else:
                hi = mid

        optimal_delta = (lo + hi) / 2
        optimal_cost = self.trade_cost(quantities, outcome_idx, optimal_delta)

        # Cap at budget
        if optimal_cost > max_budget:
            optimal_delta = self.shares_for_cost(quantities, outcome_idx, max_budget)
            optimal_cost = max_budget

        return optimal_delta, optimal_cost
