from src.config import TIME_CHANNELS
from src.logger import LogLevel, stdout_log
from src.s3 import s3_load_json
from src.utils.text_cleaning import get_text_from_post
from src.utils.time_api import fetch_channel_posts_page


def get_all_messages_from_channel(channel_id: str, after: str | None = None) -> list:
    channel = TIME_CHANNELS.get(channel_id, {})
    if after is None:
        after = channel.get("post_after")
    if not after:
        return []

    concat_mode = channel.get("concat_thread_messages_from_author", False)
    if concat_mode:
        return _fetch_thread_posts(channel_id, after)
    return _fetch_root_posts(channel_id, after)


def _fetch_root_posts(channel_id: str, after: str) -> list[dict]:
    records: list[dict] = []
    page = 0
    while True:
        data = fetch_channel_posts_page(channel_id, after, page, skip_fetch_threads=True)
        if not data:
            break

        posts_dict = data.get("posts", {})
        post_ids = data.get("order", [])
        if not post_ids:
            break

        for post_id in post_ids:
            post = posts_dict[post_id]
            if post.get("root_id"):
                continue
            message = get_text_from_post(post)
            if len(message) > 30:
                records.append(
                    {
                        "channel_id": channel_id,
                        "id": post_id,
                        "text": message,
                        "user_id": post.get("user_id", ""),
                    }
                )
        page += 1
        if not data.get("has_next"):
            break
    return records


def _fetch_thread_posts(channel_id: str, after: str) -> list[dict]:
    seen_ids: set[str] = set()
    records: list[dict] = []
    page = 0
    while True:
        data = fetch_channel_posts_page(channel_id, after, page, skip_fetch_threads=False)
        if not data:
            break
        posts_dict = data.get("posts", {}) or {}
        if not data.get("order"):
            break
        ordered = sorted(posts_dict.items(), key=lambda kv: kv[1].get("create_at", 0))
        for pid, p in ordered:
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            records.append(
                {
                    "channel_id": channel_id,
                    "id": pid,
                    "text": get_text_from_post(p),
                    "user_id": p.get("user_id", ""),
                    "root_id": p.get("root_id", "") or "",
                    "create_at": p.get("create_at", 0),
                }
            )
        page += 1
        if not data.get("has_next"):
            break
    return records


def load_messages(path: str) -> tuple[list[str], list[str]]:
    try:
        data = s3_load_json(path)
    except Exception as e:
        stdout_log(f"Ошибка загрузки сообщений из {path}: {e}", LogLevel.WARN)
        return [], []
    messages = [d["text"] for d in data]
    ids = [d["id"] for d in data]
    return messages, ids
