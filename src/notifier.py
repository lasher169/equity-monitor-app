"""Push notification module for sending trading signals to Telegram.

Sends BUY/SELL signals to a Telegram chat via the Bot API. Includes a
per-product cooldown so repeated signals on consecutive ticks do not spam
the chat.
"""

import time
import threading
from typing import Dict, Optional

import requests

from logger import get_logger

logger = get_logger("notifier")

TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"


class Notifier:
    """Sends trading signals to a Telegram chat with rate limiting."""

    def __init__(self, bot_token: str, chat_id: str, cooldown_seconds: int = 300):
        """Initialize the notifier.

        Args:
            bot_token: Telegram bot token from @BotFather.
            chat_id: Target chat ID (user or group) to send messages to.
            cooldown_seconds: Minimum seconds between notifications per product.
        """
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.cooldown_seconds = cooldown_seconds
        self._last_sent: Dict[str, float] = {}
        self._lock = threading.Lock()

    def _cooldown_ok(self, product_id: str) -> bool:
        """Check whether a product is past its notification cooldown.

        Args:
            product_id: The equity symbol identifier.

        Returns:
            True if a notification may be sent now.
        """
        now = time.time()
        with self._lock:
            last = self._last_sent.get(product_id, 0.0)
            if now - last < self.cooldown_seconds:
                return False
            self._last_sent[product_id] = now
            return True

    def send_signal(self, signal) -> bool:
        """Send a BUY/SELL signal notification to Telegram.

        Args:
            signal: A strategy.Signal instance (BUY or SELL).

        Returns:
            True if the message was sent, False if skipped or failed.
        """
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram notifier not configured (missing token/chat_id).")
            return False

        if not self._cooldown_ok(signal.product_id):
            logger.debug(f"Cooldown active for {signal.product_id}, skipping notification.")
            return False

        text = self._format_signal(signal)
        return self._send(text)

    def send_signal_async(self, signal) -> bool:
        """Queue a signal notification to be sent on a background thread.

        The cooldown check and message formatting run on the calling thread;
        only the blocking HTTP request is offloaded so the caller (the
        WebSocket callback) is not stalled for up to the request timeout.

        Args:
            signal: A strategy.Signal instance (BUY or SELL).

        Returns:
            True if the send was queued, False if skipped (not configured
            or cooldown active).
        """
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram notifier not configured (missing token/chat_id).")
            return False

        # A SELL closes a position and must always be notified so the user
        # knows to act even while away from the dashboard. The cooldown only
        # throttles repeated BUY signals on the same product.
        is_sell = signal.type.value == "SELL"
        if not is_sell and not self._cooldown_ok(signal.product_id):
            logger.debug(f"Cooldown active for {signal.product_id}, skipping notification.")
            return False

        text = self._format_signal(signal)
        thread = threading.Thread(target=self._send, args=(text,), daemon=True)
        thread.start()
        return True

    def send_test(self, message: Optional[str] = None) -> bool:
        """Send a test message to verify the Telegram wiring works.

        Args:
            message: Optional custom text to send. If omitted, a default
                test message is used.

        Returns:
            True if the test message was sent successfully.
        """
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram notifier not configured (missing token/chat_id).")
            return False

        if message:
            text = message
        else:
            text = (
                "✅ Equity Monitor test notification\n"
                "Your Telegram push notifications are working.\n"
                "You will receive a message here on the next BUY/SELL signal."
            )
        return self._send(text)

    def _send(self, text: str) -> bool:
        """Send a raw message to the configured Telegram chat.

        Args:
            text: Message body to send.

        Returns:
            True if the message was sent successfully.
        """
        url = TELEGRAM_API.format(token=self.bot_token)
        try:
            resp = requests.post(
                url,
                json={
                    "chat_id": self.chat_id,
                    "text": text,
                    "disable_web_page_preview": True,
                },
                timeout=10,
            )
            if resp.status_code == 200:
                logger.info("Telegram notification sent successfully.")
                return True
            logger.error(f"Telegram send failed: {resp.status_code} {resp.text[:200]}")
            return False
        except requests.RequestException as e:
            logger.error(f"Telegram send error: {e}")
            return False

    def _tradingview_url(self, product_id: str) -> str:
        """Build a TradingView chart deep link for a product.

        Converts a Coinbase product id (e.g. 'BTC-USD') to the TradingView
        symbol (e.g. 'COINBASE:BTCUSD') and opens the chart with an EMA study
        pre-applied. Note: TradingView's public URL scheme only supports adding
        studies with their default settings, so custom EMA lengths (13, 50)
        cannot be set via the link. To get the exact EMA-9/13/50 setup, save a
        TradingView layout with those EMAs and it will apply when the chart opens.

        Args:
            product_id: The Coinbase product identifier (e.g. 'BTC-USD').

        Returns:
            A TradingView chart URL with an EMA study loaded.
        """
        symbol = product_id.replace("-", "")
        studies = "STD;EMA@tv-basicstudies-9"
        return (
            f"https://www.tradingview.com/chart/?symbol=COINBASE:{symbol}"
            f"&studies={studies}"
        )

    def _format_signal(self, signal) -> str:
        """Format a signal into a readable Telegram message.

        Args:
            signal: A strategy.Signal instance.

        Returns:
            Formatted message string.
        """
        emoji = "🟢" if signal.type.value == "BUY" else "🔴"
        lines = [
            f"{emoji} {signal.type.value} {signal.product_id} @ {signal.price:,.2f}",
            f"Time: {signal.timestamp}",
        ]
        for reason in signal.reasons:
            lines.append(f"• {reason}")
        if signal.trade_plan:
            plan = signal.trade_plan
            lines.append("")
            lines.append("Trade plan:")
            lines.append(f"  Size: {plan.get('position_size', 0):.4f}")
            lines.append(f"  Stop: {plan.get('stop_loss')}")
            lines.append(f"  Target: {plan.get('take_profit')}")
            lines.append(f"  R:R: {plan.get('risk_reward_ratio', 0):.2f}")
        lines.append("")
        lines.append(f"📈 TradingView: {self._tradingview_url(signal.product_id)}")
        return "\n".join(lines)
