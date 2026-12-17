"""HTTP error handling for the streamed vision-language model clients."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests


class ModelGatewayThrottled(RuntimeError):
    def __init__(self, retry_after_s: float) -> None:
        super().__init__("HTTP 429 from the model gateway")
        self.retry_after_s = retry_after_s


def check_model_response(response: requests.Response) -> None:
    """Respect the gateway's retry window without logging its credential fingerprint."""
    if response.status_code == 429:
        retry_after = response.headers.get("Retry-After", "").strip()
        if retry_after.isdecimal():
            raise ModelGatewayThrottled(float(retry_after))
        try:
            if retry_after:
                reset = parsedate_to_datetime(retry_after)
            else:
                reset_text = response.text.partition("Limit resets at: ")[2][:23]
                reset = datetime.strptime(reset_text, "%Y-%m-%d %H:%M:%S UTC")
            if reset.tzinfo is None:
                reset = reset.replace(tzinfo=timezone.utc)
            delay_s = max(0.0, (reset - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError):
            delay_s = 0.0
        raise ModelGatewayThrottled(delay_s)
    if response.status_code >= 500:
        raise RuntimeError(f"HTTP {response.status_code} from the model gateway")
    response.raise_for_status()
