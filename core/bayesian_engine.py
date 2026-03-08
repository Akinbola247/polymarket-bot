"""
Real-Time Bayesian Signal Processing Engine
Implements: QR-PM-2026-0041 Doc 2 - Agent Decision Architecture
Formulas: Bayes' Theorem (Eq.1), Sequential Updating in log-space (Eq.2-3), EV (Eq.4)
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from loguru import logger
import time


@dataclass
class BeliefState:
    """Tracks belief state for a single market."""
    market_id: str
    prior: float = 0.5
    posterior: float = 0.5
    log_posterior: float = 0.0       # log P(H | D) for numerical stability
    update_count: int = 0
    last_updated: float = field(default_factory=time.time)
    data_history: List[float] = field(default_factory=list)
    confidence: float = 0.5          # How confident we are in our estimate


class BayesianEngine:
    """
    Implements real-time Bayesian belief updating for prediction markets.

    Core insight (Doc 2): "The traders who update fastest and most accurately win."

    Uses log-space computation for numerical stability when combining
    many likelihood terms (Doc 2, Eq. 3):
        log P(H|D) = log P(H) + Σ log P(D_k|H) - log Z

    WARNING: NEVER use full Kelly on 5-min markets! (Doc 2, annotation near Eq. 2)
    Use fractional Kelly (0.25x) for fast markets.
    """

    def __init__(self, kelly_fraction: float = 0.25):
        """
        Args:
            kelly_fraction: Fraction of Kelly criterion to use.
                           Doc 2 warns NEVER full Kelly on 5-min markets.
                           Default 0.25 (quarter-Kelly) is safer.
        """
        self.kelly_fraction = kelly_fraction
        self.beliefs: Dict[str, BeliefState] = {}
        logger.debug(f"BayesianEngine initialized | Kelly fraction: {kelly_fraction}x "
                    f"({'⚠️ NEVER full Kelly on 5min markets!' if kelly_fraction >= 1.0 else '✅ Safe'})")

    # ─── Core Bayesian Update ─────────────────────────────────────────────────

    def update_belief(self, prior: float, market_price: float,
                      market_id: str = "", new_data: Optional[Dict] = None,
                      external_prior: float = 0.5) -> float:
        """
        Update belief using Bayes' theorem: P(H|D) = P(D|H)·P(H) / P(D)
        [Doc 2, Equation 1]

        This combines:
        - External prior from signal aggregator (news, crypto, sports, social)
        - Market price as a signal (efficient market hypothesis)
        - Any additional signals (news, volume, historical accuracy)

        Args:
            prior: Prior probability P(H) - our pre-market belief
            market_price: Current market price (treated as evidence)
            market_id: Used to retrieve/store belief state
            new_data: Additional signals dict
            external_prior: Combined prior from SignalAggregator (default 0.5 = neutral)

        Returns:
            Updated posterior probability P(H|D)
        """
        # Retrieve or create belief state
        if market_id not in self.beliefs:
            self.beliefs[market_id] = BeliefState(
                market_id=market_id,
                prior=prior,
                posterior=prior,
                log_posterior=np.log(prior / (1 - prior + 1e-10))  # log-odds
            )

        state = self.beliefs[market_id]

        # Compute likelihood: P(price|true_prob=H)
        # Intuition: if market shows 0.7 and we believe H=true,
        # the market price is strong evidence (high likelihood)
        likelihood = self._compute_likelihood(market_price, state.posterior)

        # Bayesian update in log-space for stability [Doc 2, Eq. 3]
        # log P(H|D) = log P(H) + log P(D|H) - log Z
        log_likelihood = np.log(likelihood + 1e-10)
        log_prior = np.log(state.posterior + 1e-10)

        # Unnormalized log-posterior
        log_unnorm = log_prior + log_likelihood

        # Convert back to probability (normalize)
        posterior = self._sigmoid(log_unnorm)

        # Adaptive prior: blend market price with our model + external signals
        # Markets are informative but not perfectly calibrated
        market_weight = min(0.4 + 0.1 * state.update_count, 0.7)
        model_posterior = (1 - market_weight) * posterior + market_weight * market_price

        # Blend in external prior from signal aggregator
        # external_prior=0.5 means no signal → no change
        # external_prior=0.65 means signals say YES → nudge model toward YES
        signal_strength = abs(external_prior - 0.5)  # 0 = neutral, 0.15 = max
        signal_weight = min(signal_strength * 2.0, 0.25)  # Max 25% influence

        blended_posterior = (1 - signal_weight) * model_posterior + signal_weight * external_prior

        if external_prior != 0.5:
            logger.debug(f"External prior applied: {external_prior:.3f} "
                        f"(weight={signal_weight:.2f}) → "
                        f"model={model_posterior:.3f} blended={blended_posterior:.3f}")

        # Update state
        state.posterior = float(np.clip(blended_posterior, 0.01, 0.99))
        state.log_posterior = float(log_unnorm)
        state.update_count += 1
        state.last_updated = time.time()
        state.data_history.append(market_price)
        state.confidence = self._compute_confidence(state)

        return state.posterior

    def sequential_update(self, market_id: str, data_stream: List[float],
                          prior: float = 0.5) -> float:
        """
        Sequential Bayesian updating for a stream of observations.
        P(H|D1,...,Dt) ∝ P(H) · ∏ P(Dk|H)    [Doc 2, Equation 2]

        In log-space: log P(H|D) = log P(H) + Σ log P(Dk|H) - log Z
        [Doc 2, Equation 3]

        Args:
            market_id: Market identifier
            data_stream: Sequence of price observations D1, D2, ..., Dt
            prior: Initial prior P(H)

        Returns:
            Final posterior after processing all data
        """
        if market_id not in self.beliefs:
            self.beliefs[market_id] = BeliefState(
                market_id=market_id,
                prior=prior,
                posterior=prior,
                log_posterior=np.log(prior + 1e-10)
            )

        state = self.beliefs[market_id]

        # Log-space accumulation for numerical stability [Doc 2, Eq. 3]
        log_posterior = np.log(prior + 1e-10)

        for k, d_k in enumerate(data_stream):
            # P(D_k | H) - likelihood of observing this price given hypothesis
            likelihood_h = self._compute_likelihood(d_k, prior)
            log_posterior += np.log(likelihood_h + 1e-10)

            # Periodic normalization to prevent underflow
            if k % 10 == 9:
                log_posterior = np.clip(log_posterior, -50, 50)

        # Normalize: subtract log Z (normalizing constant)
        # Z = P(D) ensures the posterior integrates to 1
        posterior = self._sigmoid(log_posterior)

        state.posterior = float(np.clip(posterior, 0.01, 0.99))
        state.update_count += len(data_stream)
        state.data_history.extend(data_stream[-20:])  # Keep last 20

        logger.debug(f"Sequential update [{market_id[:12]}]: "
                    f"prior={prior:.3f} → posterior={state.posterior:.3f} "
                    f"({len(data_stream)} observations)")

        return state.posterior

    # ─── Expected Value & Position Sizing ─────────────────────────────────────

    def expected_value(self, true_prob: float, market_price: float) -> float:
        """
        Expected value of a YES position.
        EV = p̂·(1-p) - (1-p̂)·p = p̂ - p     [Doc 2, Equation 4]

        Where:
            p̂ = our true probability estimate (model)
            p  = current market price

        Args:
            true_prob: Our model's probability estimate p̂
            market_price: Current market price p

        Returns:
            Expected value per dollar invested (positive = favorable)
        """
        # Direct formula from Doc 2, Eq. 4
        ev = true_prob - market_price
        return ev

    def kelly_position_size(self, ev: float, market_price: float,
                            bankroll: float) -> float:
        """
        Kelly Criterion position sizing with fraction.

        Kelly formula for binary bet:
            f* = (p̂ - p) / (1 - p)    for YES positions
            f* = ((1-p̂) - (1-p)) / p  for NO positions

        ⚠️ WARNING: NEVER use full Kelly (fraction=1.0) on fast 5-min markets!
        [Doc 2, annotation near Equation 2]
        This implementation uses fractional Kelly (default 0.25x).

        Args:
            ev: Expected value (p̂ - p)
            market_price: Current price p
            bankroll: Total available capital

        Returns:
            Recommended position size in dollars
        """
        if ev <= 0:
            return 0.0

        # Avoid division by zero at extremes
        denominator = max(1 - market_price, 0.01)

        # Full Kelly fraction
        full_kelly = ev / denominator

        # Apply Kelly fraction (NEVER full Kelly per Doc 2)
        adjusted_kelly = self.kelly_fraction * full_kelly

        # Cap at reasonable fraction of bankroll
        max_fraction = 0.10  # Never risk more than 10% on single trade
        position_fraction = min(adjusted_kelly, max_fraction)

        position_size = bankroll * position_fraction

        if self.kelly_fraction >= 1.0:
            logger.warning("⚠️ Full Kelly detected! Doc 2 warns against this on 5-min markets.")

        return max(0.0, position_size)

    def get_belief_state(self, market_id: str) -> Optional[BeliefState]:
        """Retrieve current belief state for a market."""
        return self.beliefs.get(market_id)

    def get_all_beliefs(self) -> Dict[str, BeliefState]:
        """Get all current belief states."""
        return self.beliefs.copy()

    def reset_belief(self, market_id: str, new_prior: float = 0.5):
        """Reset belief for a market (e.g., after major news)."""
        if market_id in self.beliefs:
            self.beliefs[market_id].posterior = new_prior
            self.beliefs[market_id].update_count = 0
            self.beliefs[market_id].data_history = []
            logger.info(f"Belief reset for {market_id[:16]} → {new_prior:.3f}")

    # ─── Internal Helpers ─────────────────────────────────────────────────────

    def _compute_likelihood(self, observed_price: float, hypothesis_prob: float) -> float:
        """
        P(observed_price | true_prob = hypothesis_prob)

        Models: if the true probability is hypothesis_prob,
        how likely is it that we'd observe this market price?

        Uses a Beta distribution kernel - prices cluster near true value
        with spread determined by market efficiency.
        """
        # Market efficiency parameter: 0 = random, 1 = perfectly efficient
        market_efficiency = 0.6  # Polymarket is reasonably efficient

        # Gaussian likelihood centered on hypothesis
        sigma = 0.15 * (1 - market_efficiency)  # Tighter for efficient markets
        diff = observed_price - hypothesis_prob
        likelihood = np.exp(-0.5 * (diff / sigma) ** 2)

        return max(likelihood, 1e-10)

    def _sigmoid(self, x: float) -> float:
        """Numerically stable sigmoid for log-odds conversion."""
        x = np.clip(x, -50, 50)
        return 1.0 / (1.0 + np.exp(-x))

    def _compute_confidence(self, state: BeliefState) -> float:
        """
        Confidence in our belief estimate.
        Increases with more data, decreases with high variance.
        """
        if len(state.data_history) < 2:
            return 0.3

        variance = np.var(state.data_history[-10:]) if len(state.data_history) >= 10 else \
                   np.var(state.data_history)

        # More data + lower variance = higher confidence
        data_factor = min(state.update_count / 20.0, 1.0)  # Saturates at 20 updates
        variance_factor = max(0, 1 - variance * 10)

        return float(0.3 + 0.7 * data_factor * variance_factor)

    def summary(self) -> Dict:
        """Summary statistics of all beliefs."""
        if not self.beliefs:
            return {"total_markets": 0}

        posteriors = [s.posterior for s in self.beliefs.values()]
        return {
            "total_markets_tracked": len(self.beliefs),
            "avg_posterior": np.mean(posteriors),
            "high_conviction": sum(1 for p in posteriors if abs(p - 0.5) > 0.2),
            "kelly_fraction": self.kelly_fraction,
        }
