"""Reserve campaign model requests and summarize provider-reported token counts."""

import json
from threading import Lock

lock = Lock()
dispatch_lock = Lock()
active = set()


class BudgetExhausted(RuntimeError):
    pass


def records(root):
    return sorted(root.glob("round-*/**/attempt-*.json"))


def summary(root):
    paths = records(root)
    rows = [json.loads(p.read_text()) for p in paths]
    totals = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0)
    missing = 0
    uncertain = 0
    largest_call = {}
    for path, row in zip(paths, rows):
        usage = row.get("usage")
        if usage is None and row["driver"] == "exchange":
            receipt = root / row["request"] / "usage.json"
            if receipt.is_file():
                try:
                    usage = validate_usage(json.loads(receipt.read_text()))
                except (OSError, ValueError, UnicodeError):
                    usage = None
        if usage is None:
            missing += 1
            if row["driver"] == "codex" and path not in active:
                uncertain += 1
            if (
                row["driver"] == "exchange"
                and (root / row["request"] / "reply.json").is_file()
            ):
                uncertain += 1
        else:
            for key in totals:
                totals[key] += usage[key]
            model = row["model"]
            actual = usage["input_tokens"] - usage["cached_input_tokens"] + usage["output_tokens"]
            largest_call[model] = max(largest_call.get(model, 0), actual)
    return {
        "calls": len(rows),
        "prompt_chars": sum(r["prompt_chars"] for r in rows),
        "unmetered": missing,
        "usage_unknown_after_dispatch": uncertain,
        "largest_observed_call_by_model": largest_call,
        **totals,
        "uncached_input_plus_output": totals["input_tokens"]
        - totals["cached_input_tokens"]
        + totals["output_tokens"],
    }


def validate_usage(value):
    if not isinstance(value, dict):
        raise ValueError("Expected token usage object")
    keys = ("input_tokens", "cached_input_tokens", "output_tokens")
    if any(type(value.get(k)) is not int or value[k] < 0 for k in keys):
        raise ValueError(
            "Token receipt needs nonnegative input, cached input and output counts"
        )
    if value["cached_input_tokens"] > value["input_tokens"]:
        raise ValueError("Cached input exceeds input count")
    return {k: value[k] for k in keys}


def reserve(directory, cfg, prompt, role, save):
    root = directory
    while not (root / "config.json").is_file():
        if root == root.parent:
            raise ValueError("Cannot find campaign configuration")
        root = root.parent
    with lock:
        attempts = sorted(directory.glob("attempt-*.json"))
        if cfg["driver"] == "exchange" and attempts:
            return attempts[0]
        usage = summary(root)
        threshold = cfg.get("stop_after_tokens")
        if threshold is not None and usage["usage_unknown_after_dispatch"]:
            raise BudgetExhausted("Token receipt unavailable for an earlier request")
        if threshold is not None and usage["uncached_input_plus_output"] >= threshold:
            raise BudgetExhausted(
                "Observed uncached input plus output reached the token threshold"
            )
        if threshold is not None and cfg["driver"] == "codex":
            expected = usage["largest_observed_call_by_model"].get(cfg[role], 0)
            if usage["uncached_input_plus_output"] + expected > threshold:
                raise BudgetExhausted("Remaining token allowance is below the largest observed call for this model")
        if usage["calls"] >= cfg["max_calls"]:
            raise BudgetExhausted("Campaign model-call limit reached")
        if usage["prompt_chars"] + len(prompt) > cfg["max_prompt_chars"]:
            raise BudgetExhausted("Campaign prompt-character limit reached")
        path = directory / f"attempt-{len(attempts) + 1:03}.json"
        save(
            path,
            {
                "driver": cfg["driver"],
                "model": cfg[role],
                "request": str(directory.relative_to(root)),
                "prompt_chars": len(prompt),
                "usage": None,
            },
        )
        if cfg["driver"] == "codex":
            active.add(path)
        return path


def complete(path, events, save):
    totals = None
    if events.exists():
        with events.open(errors="replace") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict) or event.get("type") != "turn.completed":
                    continue
                try:
                    usage = validate_usage(event.get("usage"))
                except ValueError:
                    totals = None
                    break
                totals = (
                    usage
                    if totals is None
                    else {k: totals[k] + usage[k] for k in usage}
                )
    with lock:
        attempt = json.loads(path.read_text())
        attempt["usage"] = totals
        save(path, attempt)
        active.discard(path)
