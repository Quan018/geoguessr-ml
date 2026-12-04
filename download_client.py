"""Shared request pacing and rate-limit cooldown for the image collector."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


class DownloadStopped(Exception):
    pass


_LOCK = threading.Lock()
_NEXT_REQUEST = 0.0
_INTERVAL = 4.0
_STOPPED = lambda: False


def configure_requests(interval=4.0, stopped=lambda: False):
    global _INTERVAL, _STOPPED, _NEXT_REQUEST
    _INTERVAL = interval
    _STOPPED = stopped
    _NEXT_REQUEST = 0.0


def retry_delay(headers, fallback=310.0, now=None):
    """Respect Retry-After or a reset header; otherwise allow a full cooldown."""
    delays = []
    now = now or datetime.now(timezone.utc)
    after = headers.get("Retry-After")
    if after:
        try:
            delays.append(float(after))
        except ValueError:
            try:
                date = parsedate_to_datetime(after)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                delays.append((date - now).total_seconds())
            except (ValueError, TypeError, OverflowError):
                pass
    for key in ("RateLimit", "X-RateLimit-Reset", "RateLimit-Reset"):
        value = headers.get(key, "")
        match = re.search(r"(?:^|[;,\s])t\s*=\s*(\d+)", value)
        if match:
            delays.append(float(match.group(1)))
        elif key != "RateLimit" and value:
            try:
                number = float(value)
                delays.append(number - now.timestamp() if number > 1_000_000_000 else number)
            except ValueError:
                pass
    valid = [delay for delay in delays if delay >= 0]
    return max(1.0, max(valid) + 3.0) if valid else fallback


def wait_for_slot():
    global _NEXT_REQUEST
    while True:
        if _STOPPED():
            raise DownloadStopped()
        with _LOCK:
            delay = _NEXT_REQUEST - time.monotonic()
            if delay <= 0:
                _NEXT_REQUEST = time.monotonic() + _INTERVAL
                return
        time.sleep(min(delay, 1.0))


def pause_requests(delay):
    global _NEXT_REQUEST
    with _LOCK:
        _NEXT_REQUEST = max(_NEXT_REQUEST, time.monotonic() + delay)


def fetch_bytes(url, limit):
    failures, throttles = 0, 0
    while True:
        wait_for_slot()
        headers = {"User-Agent": "GeoGuessr-ML-Educational-Project/0.3"}
        # Use a locally configured token if present; never print it or forward it
        # to external asset hosts. A token is not required for this public dataset.
        token = None
        if urllib.parse.urlsplit(url).hostname in {"huggingface.co", "datasets-server.huggingface.co"}:
            from huggingface_hub import get_token
            token = get_token()
        request = urllib.request.Request(url, headers=headers)
        if token:
            request.add_unredirected_header("Authorization", "Bearer " + token)
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                payload = response.read(limit + 1)
                rate = response.headers.get("RateLimit", "")
                if re.search(r"(?:^|[;,\s])r\s*=\s*0(?:\D|$)", rate):
                    delay = retry_delay(response.headers)
                    print(f"Service quota used up; waiting {delay:.0f}s before the next request.", flush=True)
                    pause_requests(delay)
            if len(payload) > limit:
                raise ValueError("Response exceeded the expected size limit.")
            return payload
        except urllib.error.HTTPError as error:
            if error.code == 429:
                throttles += 1
                if throttles > 12:
                    raise RuntimeError("Rate limit persisted after twelve cooldowns. Completed downloads remain saved.") from None
                delay = retry_delay(error.headers, fallback=min(1200.0, 310.0 * 2 ** (throttles - 1)))
                print(f"Rate limited (HTTP 429). Pausing all collector requests for {delay:.0f}s, then retrying the same download. Ctrl+C stops safely.", flush=True)
                pause_requests(delay)
                continue
            failures += 1
            if error.code in {500, 502, 503, 504} and failures <= 4:
                delay = min(30, 2 ** failures)
                print(f"Temporary service error HTTP {error.code}; retrying in {delay}s.", flush=True)
                pause_requests(delay)
                continue
            detail = ""
            try:
                body = json.loads(error.read(4096))
                if isinstance(body, dict):
                    detail = str(body.get("error", body.get("error_code", "")))[:250]
            except (OSError, ValueError):
                pass
            raise RuntimeError(f"HTTP {error.code} from the dataset service" + (": " + detail if detail else "")) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            failures += 1
            if failures <= 4:
                pause_requests(min(30, 2 ** failures))
                continue
            raise RuntimeError("Repeated connection failure; completed downloads remain saved.") from None
