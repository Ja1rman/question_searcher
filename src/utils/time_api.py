import requests

from src.config import TIME_BOT_TOKEN


HEADERS = {
    "Authorization": f"Bearer {TIME_BOT_TOKEN}",
    "Content-Type": "application/json",
}

BASE_URL = "https://api-time.tinkoff.ru/api/v4"


def fetch_channel_posts_page(
    channel_id: str,
    after: str,
    page: int,
    skip_fetch_threads: bool,
) -> dict | None:
    skip_param = "&skipFetchThreads=true" if skip_fetch_threads else ""
    url = (
        f"{BASE_URL}/channels/{channel_id}/posts"
        f"?after={after}{skip_param}&per_page=200&page={page}"
    )
    try:
        response = requests.get(url, headers=HEADERS)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print("Http Error: ", e, url)
        return None


def fetch_thread_posts(post_id: str) -> list[dict]:
    url = f"{BASE_URL}/posts/{post_id}/thread"
    response = requests.get(url, headers=HEADERS)
    response.raise_for_status()
    data = response.json()
    posts_dict = data.get("posts", {}) or {}
    order = data.get("order", []) or list(posts_dict.keys())
    return [posts_dict[pid] for pid in order if pid in posts_dict]
