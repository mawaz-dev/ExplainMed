"""Strict JSON decoding shared by bounded synthetic research inputs."""
import json
import math


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError("Non-finite JSON constant: " + value)

    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)
        pending = [(value, 0)]
        while pending:
            item, depth = pending.pop()
            if depth > 32:
                raise ValueError("JSON nesting exceeds limit")
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError("Non-finite JSON number")
            if isinstance(item, dict):
                pending.extend((child, depth + 1) for child in item.values())
            elif isinstance(item, list):
                pending.extend((child, depth + 1) for child in item)
        return value
    except (RecursionError, OverflowError) as exc:
        raise ValueError("JSON nesting or numeric input exceeds limits") from exc
