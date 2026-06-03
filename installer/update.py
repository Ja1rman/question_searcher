from src.config import MODELS_PATH, SOURCE_PATH, TIME_CHANNELS, TIME_CHANNELS_GROUPS, TIME_UPDATE_ID
from src.logger import LogLevel, stdout_log
from src.s3 import s3_load_json, s3_save_json
from src.utils.messages import get_all_messages_from_channel
from src.utils.text_cleaning import clean_text
from src.utils.threads import build_concat_record, compute_bot_ids, group_posts_by_root


def update_source_data(specific_channel: str = ""):
    for channel_id, cfg in TIME_CHANNELS.items():
        if specific_channel and channel_id != specific_channel:
            continue

        post_after = cfg.get("post_after")
        if not post_after:
            continue

        s3_path = f"{SOURCE_PATH}/channels/{channel_id}.json"

        try:
            stored_posts = s3_load_json(s3_path)
        except Exception as e:
            stdout_log(
                f"Не удалось загрузить сообщения канала {channel_id} из {s3_path}: {e}",
                LogLevel.INFO,
            )
            stored_posts = []

        if not isinstance(stored_posts, list):
            stored_posts = []

        stored_posts.sort(key=lambda p: p.get("post_num", 1))
        id_to_index = {p["id"]: idx for idx, p in enumerate(stored_posts)}

        after_for_api: str | None = None

        if stored_posts:
            if post_after in id_to_index:
                pos = id_to_index[post_after]

                kept_posts = stored_posts[pos:]
                stored_posts = kept_posts

                if stored_posts:
                    last_post = max(stored_posts, key=lambda p: p.get("post_num", 0))
                    after_for_api = last_post["id"]
                else:
                    after_for_api = post_after
            else:
                stdout_log(
                    (
                        f"post_after={post_after} не найден в данных канала {channel_id}, "
                        "выполняю полное обновление"
                    ),
                    LogLevel.INFO,
                )
                stored_posts = []
                after_for_api = post_after
        else:
            after_for_api = post_after

        if not after_for_api:
            continue

        stdout_log(
            f"Запрос новых сообщений канала {channel_id} after={after_for_api}",
            LogLevel.INFO,
        )
        new_posts = get_all_messages_from_channel(channel_id, after=after_for_api)
        stdout_log(
            f"Получено {len(new_posts)} новых сообщений из канала {channel_id}",
            LogLevel.INFO,
        )

        if new_posts:
            existing_ids = {p["id"] for p in stored_posts}
            max_post_num = max(
                (p.get("post_num", 1) for p in stored_posts),
                default=1,
            )

            for p in new_posts:
                if p["id"] in existing_ids:
                    continue

                max_post_num += 1
                p["post_num"] = max_post_num
                p.setdefault("channel_id", channel_id)
                stored_posts.append(p)
        root = {
            "id": cfg.get("post_after"),
            "text": "",
            "post_num": 0,
            "channel_id": channel_id,
        }
        if root not in stored_posts:
            stored_posts.append(root)
        try:
            s3_save_json(s3_path, stored_posts)
        except Exception as e:
            stdout_log(
                f"Ошибка сохранения сообщений канала {channel_id} в {s3_path}: {e}",
                LogLevel.WARN,
            )


def clean_and_save_sources(specific_group: str = ""):
    for group, group_cfg in TIME_CHANNELS_GROUPS.items():
        if specific_group and group != specific_group:
            continue

        cleaned_data: list[dict] = []

        for channel_id, ch_cfg in TIME_CHANNELS.items():
            if ch_cfg.get("group") != group:
                continue

            channel_data = _load_channel_raw(channel_id)
            if channel_data is None:
                continue

            if ch_cfg.get("concat_thread_messages_from_author"):
                cleaned_data.extend(_clean_channel_concat(channel_id, ch_cfg, channel_data))
            else:
                cleaned_data.extend(
                    _clean_channel_root(channel_id, ch_cfg, group_cfg, channel_data)
                )

        cleaned_data.sort(key=lambda x: (x.get("post_num") or 0, x["id"]))

        out_path = f"{MODELS_PATH}/{group}/messages.json"
        try:
            s3_save_json(out_path, cleaned_data)
        except Exception as e:
            stdout_log(
                f"Ошибка сохранения сообщений в {out_path}: {e}",
                LogLevel.WARN,
            )


def _load_channel_raw(channel_id: str) -> list[dict] | None:
    raw_path = f"{SOURCE_PATH}/channels/{channel_id}.json"
    try:
        data = s3_load_json(raw_path)
    except Exception as e:
        stdout_log(f"Ошибка загрузки сообщений из {raw_path}: {e}", LogLevel.WARN)
        return None
    if not isinstance(data, list):
        return None
    return data


def _clean_channel_root(
    channel_id: str,
    ch_cfg: dict,
    group_cfg: dict,
    channel_data: list[dict],
) -> list[dict]:
    header_regex = group_cfg["regex"]["header"]
    footer_regex = group_cfg["regex"]["footer"]
    regex_users_ids = ch_cfg.get("regex_users_ids", "")

    cleaned: list[dict] = []
    for d in channel_data:
        user_id = d.get("user_id", "")
        is_bot = bool(regex_users_ids) and user_id in regex_users_ids
        cleaned_text = clean_text(
            d.get("text", ""),
            is_formated_message=is_bot,
            header_regex=header_regex,
            footer_regex=footer_regex,
        )
        if len(cleaned_text) <= 50:
            continue
        cleaned.append(
            {
                "id": d["id"],
                "channel_id": channel_id,
                "text": cleaned_text,
                "post_num": d.get("post_num"),
            }
        )
    return cleaned


def _clean_channel_concat(
    channel_id: str,
    ch_cfg: dict,
    channel_data: list[dict],
) -> list[dict]:
    bot_ids = compute_bot_ids(ch_cfg)
    threads = group_posts_by_root(channel_data)

    cleaned: list[dict] = []
    for root_id, thread_records in threads.items():
        # Сирые ответы (root до курсора post_after, корня в наших данных нет)
        # пропускаем, чтобы не индексировать частичный тред под URL корня
        if not any(r.get("id") == root_id for r in thread_records):
            continue
        record = build_concat_record(
            thread_posts=thread_records,
            channel_id=channel_id,
            root_id=root_id,
            channel_cfg=ch_cfg,
            bot_ids=bot_ids,
        )
        if record is None:
            continue
        record["post_num"] = min(
            (r.get("post_num", 0) or 0 for r in thread_records),
            default=0,
        )
        cleaned.append(record)
    return cleaned


def main():
    specific_channel = TIME_UPDATE_ID
    specific_group = TIME_CHANNELS.get(specific_channel, {}).get("group", "")
    update_source_data(specific_channel)
    clean_and_save_sources(specific_group)


if __name__ == "__main__":
    main()
