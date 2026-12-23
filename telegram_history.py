"""Журнал публикаций: исключаем повторные объявления без LLM."""

import json
import re
import fcntl
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


def listing_key(url):
    """Определяет объявление по площадке и ID, игнорируя параметры ссылки."""
    parts = urlsplit(url)
    host = parts.netloc.lower().removeprefix("www.")
    if host == "auto.ru":
        match = re.search(r"/(\d+)-[^/]+/?$", parts.path)
    else:
        match = None
    if match:
        return f"{host}:{match.group(1)}"
    return host + parts.path.rstrip("/")


def read_publications(path):
    """Читает историю; повреждённый файл нельзя заменять пустым журналом."""
    path = Path(path)
    if not path.exists():
        return {}
    history = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(history, dict) or any(
        not isinstance(value, dict) or value.get("status") not in {"pending", "published"}
        for value in history.values()
    ):
        raise ValueError("Некорректный журнал публикаций. Проверьте его перед отправкой.")
    return history


def unpublished_listings(candidates, history):
    """Оставляет объявления, которые ещё не отправляли и не зарезервировали."""
    keys = candidates["url"].map(listing_key)
    return candidates.loc[~keys.isin(history) & ~keys.duplicated()].copy()


def record_publication(path, urls, chat_id, message_ids, status="published"):
    """Атомарно сохраняет отправку или резерв перед обращением к Telegram."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Два ядра не должны одновременно зарезервировать одно объявление.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        history = read_publications(path)
        keys = [listing_key(url) for url in urls]
        if len(keys) != len(set(keys)):
            raise ValueError("В одном сообщении повторяется ID объявления.")
        if status == "pending" and any(key in history for key in keys):
            raise ValueError("Объявление уже опубликовано или его отправка ожидает проверки.")

        for key, url in zip(keys, urls):
            history[key] = {
                "url": url, "chat_id": str(chat_id), "message_ids": list(message_ids),
                "status": status, "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }

        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(path)
        return history
