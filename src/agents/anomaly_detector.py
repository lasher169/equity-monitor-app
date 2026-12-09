"""Anomaly detector for identifying high volume or high fluctuation events."""

import statistics
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta


class VolumeAnalyzer:
    """Analyzes volume using RVOL (Relative Volume) for realistic detection."""

    def __init__(self, storage=None):
        """Initialize the volume analyzer.

        Args:
            storage: Optional Storage instance for fetching historical volume data.
        """
        self.storage = storage
        self.volume_history: Dict[str, List[Tuple[datetime, float]]] = {}

    def record_volume(self, product_id: str, volume: float, timestamp: Optional[datetime] = None) -> None:
        """Record a volume observation.

        Args:
            product_id: The equity symbol identifier.
            volume: The volume value.
            timestamp: Optional timestamp (defaults to current time).
        """
        if timestamp is None:
            timestamp = datetime.utcnow()

        if product_id not in self.volume_history:
            self.volume_history[product_id] = []

        self.volume_history[product_id].append((timestamp, volume))

        cutoff = timestamp - timedelta(hours=1)
        self.volume_history[product_id] = [
            (t, v) for t, v in self.volume_history[product_id] if t >= cutoff
        ]

    def calculate_rvol(self, product_id: str, current_volume: float, 
                       historical_avg_volume: float) -> float:
        """Calculate Relative Volume (RVOL) - current volume vs historical average.

        Args:
            product_id: The equity symbol identifier.
            current_volume: Current volume value.
            historical_avg_volume: Historical average volume from database.

        Returns:
            RVOL ratio (e.g., 2.5 means 250% of historical average).
        """
        if historical_avg_volume <= 0:
            return 0.0

        return current_volume / historical_avg_volume

    def is_high_volume_realistic(self, product_id: str, current_volume: float,
                                 historical_avg_volume: float, ema_9: float, 
                                 ema_13: float, rvol_threshold: float = 1.5) -> Dict[str, any]:
        """Detect high volume realistically using RVOL and EMA confirmation.

        Args:
            product_id: The equity symbol identifier.
            current_volume: Current 24h volume from API.
            historical_avg_volume: Historical average volume.
            ema_9: EMA 9 value.
            ema_13: EMA 13 value.
            rvol_threshold: RVOL multiplier threshold (default 1.5 = 50% above average).

        Returns:
            Dict with keys: is_high_volume (bool), rvol (float), reason (str)
        """
        rvol = self.calculate_rvol(product_id, current_volume, historical_avg_volume)
        
        if historical_avg_volume <= 0:
            return {
                'is_high_volume': False,
                'rvol': 0.0,
                'reason': 'No historical data'
            }

        ema_aligned = ema_9 > ema_13

        if rvol >= rvol_threshold and ema_aligned:
            return {
                'is_high_volume': True,
                'rvol': rvol,
                'reason': f'RVOL {rvol:.2f}x with bullish EMA alignment'
            }
        elif rvol >= rvol_threshold:
            return {
                'is_high_volume': True,
                'rvol': rvol,
                'reason': f'RVOL {rvol:.2f}x (no EMA confirmation)'
            }
        else:
            return {
                'is_high_volume': False,
                'rvol': rvol,
                'reason': f'RVOL {rvol:.2f}x below threshold'
            }


class AnomalyDetector:
    """Detects anomalies in equity price data based on volume and fluctuation."""

    def __init__(self, volume_threshold: float = 1000000.0, fluctuation_threshold: float = 0.05, 
                 storage=None):
        """Initialize the anomaly detector.

        Args:
            volume_threshold: Minimum 24h volume to trigger high-volume alert (legacy).
            fluctuation_threshold: Minimum price change percentage to trigger fluctuation alert.
            storage: Optional Storage instance for RVOL calculations.
        """
        self.volume_threshold = volume_threshold
        self.fluctuation_threshold = fluctuation_threshold
        self.price_history: Dict[str, List[Tuple[datetime, float]]] = {}
        self.volume_analyzer = VolumeAnalyzer(storage)
        self.storage = storage

    def update_price(self, product_id: str, price: float, timestamp: Optional[datetime] = None) -> None:
        """Update the price history for a product.

        Args:
            product_id: The equity symbol identifier.
            price: The current price.
            timestamp: Optional timestamp (defaults to current time).
        """
        if timestamp is None:
            timestamp = datetime.utcnow()

        if product_id not in self.price_history:
            self.price_history[product_id] = []

        self.price_history[product_id].append((timestamp, price))

        cutoff = timestamp - timedelta(hours=2)
        self.price_history[product_id] = [
            (t, p) for t, p in self.price_history[product_id] if t >= cutoff
        ]

    def check_anomalies(self, product_id: str, current_volume: float, 
                        historical_avg_volume: Optional[float] = None,
                        ema_9: Optional[float] = None,
                        ema_13: Optional[float] = None) -> List[str]:
        """Check for anomalies in a product's data.

        Uses RVOL (Relative Volume) for realistic volume detection if historical data available,
        otherwise falls back to simple threshold comparison.

        Args:
            product_id: The equity symbol identifier.
            current_volume: The current 24h volume.
            historical_avg_volume: Historical average volume for RVOL calculation.
            ema_9: EMA 9 value for confirmation.
            ema_13: EMA 13 value for confirmation.

        Returns:
            List of anomaly descriptions.
        """
        anomalies = []

        self.volume_analyzer.record_volume(product_id, current_volume)

        if historical_avg_volume is not None and ema_9 is not None and ema_13 is not None:
            volume_check = self.volume_analyzer.is_high_volume_realistic(
                product_id, current_volume, historical_avg_volume, ema_9, ema_13
            )
            if volume_check['is_high_volume']:
                anomalies.append(
                    f"High volume signal for {product_id}: {volume_check['reason']}"
                )
        elif current_volume >= self.volume_threshold:
            anomalies.append(f"High volume detected for {product_id}: {current_volume:,.2f}")

        if product_id in self.price_history:
            prices = [p for _, p in self.price_history[product_id]]
            if len(prices) >= 2:
                min_price = min(prices)
                max_price = max(prices)
                if min_price > 0:
                    fluctuation = (max_price - min_price) / min_price
                    if fluctuation >= self.fluctuation_threshold:
                        anomalies.append(
                            f"High fluctuation detected for {product_id}: "
                            f"{fluctuation * 100:.2f}% change "
                            f"({min_price:.2f} - {max_price:.2f})"
                        )

        return anomalies

    def get_price_stats(self, product_id: str) -> Optional[Dict[str, float]]:
        """Get statistics for a product's price history.

        Args:
            product_id: The equity symbol identifier.

        Returns:
            Dictionary with min, max, mean, and std of prices, or None if no data.
        """
        if product_id not in self.price_history or not self.price_history[product_id]:
            return None

        prices = [p for _, p in self.price_history[product_id]]
        return {
            "min": min(prices),
            "max": max(prices),
            "mean": statistics.mean(prices),
            "std": statistics.stdev(prices) if len(prices) > 1 else 0.0,
            "count": len(prices)
        }
