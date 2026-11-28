"""Alerts to Slack / Discord / generic webhooks and Telegram.

Configure any of (in .env):
    QS_NOTIFY_WEBHOOK_URL   Slack or Discord incoming-webhook URL (or any JSON webhook)
    QS_TELEGRAM_BOT_TOKEN   bot token from @BotFather
    QS_TELEGRAM_CHAT_ID     your chat id
Messages are always echoed to the console too.
"""
from __future__ import annotations

import sys

import requests

from .config import Settings

LEVEL_ICON = {"info": "ℹ️", "signal": "📈", "trade": "🧾", "warning": "⚠️", "critical": "🚨"}


class Notifier:
    def __init__(self, settings: Settings, session: requests.Session | None = None, console: bool = True):
        self.s = settings
        self.session = session or requests.Session()
        self.console = console

    @property
    def channels(self) -> list[str]:
        ch = []
        if self.s.notify_webhook_url:
            ch.append("webhook")
        if self.s.telegram_bot_token and self.s.telegram_chat_id:
            ch.append("telegram")
        return ch

    @staticmethod
    def webhook_payload(url: str, text: str) -> dict:
        if "discord.com/api/webhooks" in url or "discordapp.com/api/webhooks" in url:
            return {"content": text[:1990]}
        if "hooks.slack.com" in url:
            return {"text": text}
        return {"text": text, "content": text}

    def send(self, title: str, body: str = "", level: str = "info") -> dict[str, bool]:
        text = f"{LEVEL_ICON.get(level, '')} {title}".strip() + (f"\n{body}" if body else "")
        results: dict[str, bool] = {}
        if self.console:
            print(f"[notify:{level}] {title}" + (f" — {body}" if body else ""), file=sys.stderr)
        if self.s.notify_webhook_url:
            results["webhook"] = self._post(self.s.notify_webhook_url,
                                            self.webhook_payload(self.s.notify_webhook_url, text))
        if self.s.telegram_bot_token and self.s.telegram_chat_id:
            url = f"https://api.telegram.org/bot{self.s.telegram_bot_token}/sendMessage"
            results["telegram"] = self._post(url, {"chat_id": self.s.telegram_chat_id, "text": text[:4000],
                                                   "disable_web_page_preview": True})
        return results

    def _post(self, url: str, payload: dict) -> bool:
        try:
            r = self.session.post(url, json=payload, timeout=10)
            return 200 <= r.status_code < 300
        except requests.RequestException:
            return False
