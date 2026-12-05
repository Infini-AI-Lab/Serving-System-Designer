"""Query remaining API key credit (such as OpenRouter's /api/v1/key) for pre-run checks.

Starting a long engagement on an almost-depleted key risks spending wall-clock budget parked while waiting for credit
(agents/_lib/harness.sh, park_for_credit), so the runner checks remaining credit before launch and run_comparison.py
waits for sufficient balance before starting runs.

The key is passed in by the caller and never printed or logged.
"""
import json
import urllib.request

UNLIMITED = float("inf")


def credit_left(base_url, key, timeout=20):
    """Dollars the key has left: a number, UNLIMITED for a key with no limit, or None when the provider has no such endpoint
    or cannot be asked (that is not zero: the caller goes ahead)."""
    if not key or "openrouter.ai" not in str(base_url):
        return None
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + key})
        data = json.load(urllib.request.urlopen(req, timeout=timeout)).get("data") or {}
    except (OSError, ValueError):
        return None
    if data.get("limit") is None:
        return UNLIMITED
    left = data.get("limit_remaining")
    return float(left) if isinstance(left, (int, float)) else None


def short(dollars):
    return "unlimited" if dollars == UNLIMITED else f"${dollars:.2f}"
