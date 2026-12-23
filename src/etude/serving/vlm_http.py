"""HTTP error handling for the streamed vision-language model clients."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import requests


def limit_deepseek_flash_images(messages: list[dict], model: str) -> list[dict]:
    """Keep the initial image and recent images within the gateway's request limit."""
    if model != "deepseek-flash":
        return messages

    image_slots = [
        (message_index, block_index)
        for message_index, message in enumerate(messages)
        if isinstance(message.get("content"), list)
        for block_index, block in enumerate(message["content"])
        if block.get("type") == "image_url"
    ]
    limit = 10
    if len(image_slots) <= limit:
        return messages

    excess = len(image_slots) - limit
    omitted = set(image_slots[1 : 1 + excess])
    request = list(messages)
    for message_index in sorted({index for index, _ in omitted}):
        message = messages[message_index]
        blocks = [
            block for block_index, block in enumerate(message["content"])
            if (message_index, block_index) not in omitted
        ]
        blocks.append({"type": "text", "text": "[Earlier images omitted to fit the model's image limit.]"})
        request[message_index] = {**message, "content": blocks}
    return request


class ModelGatewayError(RuntimeError):
    """One failed API request with a credential-free diagnostic."""

    def __init__(self, status: int, kind: str = "http_error") -> None:
        self.status = status
        self.kind = kind
        super().__init__(f"Model gateway returned {kind} (HTTP {status}).")


class ModelGatewayThrottled(ModelGatewayError):
    def __init__(self, retry_after_s: float, status: int = 429) -> None:
        super().__init__(status, "rate_limit")
        self.retry_after_s = retry_after_s


def _retry_after_seconds(header: str, detail: str) -> float:
    header = header.strip()
    if header.isdecimal():
        return float(header)
    try:
        if header:
            reset = parsedate_to_datetime(header)
        else:
            reset_text = detail.partition("Limit resets at: ")[2][:23]
            reset = datetime.strptime(reset_text, "%Y-%m-%d %H:%M:%S UTC")
        if reset.tzinfo is None:
            reset = reset.replace(tzinfo=timezone.utc)
        return max(0.0, (reset - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, TypeError):
        return 0.0


def check_model_stream_error(error, retry_after: str = "") -> None:
    """Handle a streaming error frame without interpreting provider prose."""
    if isinstance(error, dict):
        fields = {str(error.get(key)).lower() for key in ("status", "code", "type")}
        if fields & {"429", "rate_limit_error", "rate_limit_exceeded"}:
            raise ModelGatewayThrottled(_retry_after_seconds(retry_after, ""), 200)
    raise ModelGatewayError(200, "stream_error")


def check_model_response(response: requests.Response) -> None:
    """Respect the gateway's retry window without logging its credential fingerprint."""
    if response.status_code == 429:
        raise ModelGatewayThrottled(_retry_after_seconds(response.headers.get("Retry-After", ""), response.text))
    if response.status_code >= 500:
        raise ModelGatewayError(response.status_code)
    response.raise_for_status()
