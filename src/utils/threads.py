from src.config import BOTS_IDS, TIME_CHANNELS_GROUPS
from src.utils.text_cleaning import clean_text, get_text_from_post


def compute_bot_ids(channel_cfg: dict) -> set[str]:
    regex_users_ids = channel_cfg.get("regex_users_ids") or []
    return set(BOTS_IDS) | set(regex_users_ids)


def resolve_questioner(thread_posts: list[dict], bot_ids: set[str]) -> str | None:
    ordered = sorted(thread_posts, key=lambda p: p.get("create_at", 0))
    for p in ordered:
        uid = p.get("user_id")
        if uid and uid not in bot_ids:
            return uid
    return None


def group_posts_by_root(posts: list[dict]) -> dict[str, list[dict]]:
    threads: dict[str, list[dict]] = {}
    for p in posts:
        root_key = p.get("root_id") or p.get("id")
        if not root_key:
            continue
        threads.setdefault(root_key, []).append(p)
    return threads


def _group_regex(channel_cfg: dict) -> tuple[list[str], list[str]]:
    group = channel_cfg.get("group", "")
    group_regex = TIME_CHANNELS_GROUPS.get(group, {}).get("regex", {})
    header = group_regex.get("header") or []
    footer = group_regex.get("footer") or []
    return header, footer


def _post_text(post_or_record: dict) -> str:
    if "text" in post_or_record:
        return post_or_record["text"] or ""
    return get_text_from_post(post_or_record)


def build_concat_record(
    thread_posts: list[dict],
    channel_id: str,
    root_id: str,
    channel_cfg: dict,
    bot_ids: set[str],
    min_concat_length: int = 30,
) -> dict | None:
    questioner_id = resolve_questioner(thread_posts, bot_ids)
    if questioner_id is None:
        return None

    header_regex, footer_regex = _group_regex(channel_cfg)

    cleaned_parts: list[str] = []
    for p in sorted(thread_posts, key=lambda x: x.get("create_at", 0)):
        if p.get("user_id") != questioner_id:
            continue
        cleaned = clean_text(
            _post_text(p),
            is_formated_message=False,
            header_regex=header_regex,
            footer_regex=footer_regex,
        )
        if cleaned:
            cleaned_parts.append(cleaned)

    if not cleaned_parts:
        return None
    concat = "\n".join(cleaned_parts)
    if len(concat) < min_concat_length:
        return None

    return {
        "channel_id": channel_id,
        "id": root_id,
        "text": concat,
        "user_id": questioner_id,
    }
