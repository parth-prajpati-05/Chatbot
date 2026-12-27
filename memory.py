import os
import threading
from dotenv import load_dotenv

load_dotenv()


def _parse_max_turns(value, default=10):
    if value is None:
        return default
    try:
        parsed = int(value)
        return max(1, parsed)
    except (TypeError, ValueError):
        return default


MAX_TURNS = _parse_max_turns(os.getenv("MAX_TURNS"), default=10)  # 1 turn = user + reply

_lock = threading.Lock()
_store = {}    # conversation_id -> list of {"role": ..., "parts": [{"text": ...}]}
_dropped = {}  # conversation_id -> number of turns trimmed from the window


def msg(role, text):
    return {"role": role, "parts": [{"text": text}]}


def get_context(cid, new_text):
    """Return the truncated recent history plus the new user message."""
    with _lock:
        recent = list(_store.get(cid, [])[-MAX_TURNS * 2:])
    return recent + [msg("user", new_text)]


def save_turn(cid, user_text, reply):
    """Persist a completed turn and prune older turns beyond MAX_TURNS."""
    with _lock:
        history = _store.setdefault(cid, [])
        history.extend([msg("user", user_text), msg("model", reply)])
        max_messages = MAX_TURNS * 2
        if len(history) > max_messages:
            overflow_messages = len(history) - max_messages
            del history[:overflow_messages]
            _dropped[cid] = _dropped.get(cid, 0) + (overflow_messages // 2)


def get_stats(cid):
    """Return context window metadata for a conversation."""
    with _lock:
        turns = len(_store.get(cid, [])) // 2
        dropped = _dropped.get(cid, 0)
    return {
        "turns": turns,
        "max_turns": MAX_TURNS,
        "dropped_turns": dropped,
        "trimmed": dropped > 0,
    }


def clear_conversation(cid):
    """Delete all stored history and metadata for a conversation."""
    with _lock:
        removed = cid in _store or cid in _dropped
        _store.pop(cid, None)
        _dropped.pop(cid, None)
    return removed
