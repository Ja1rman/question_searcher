from src.ml import load_model, search_with_rerank
import asyncio
import json
import os
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
from typing import Optional

import requests
import urllib3
from faiss import IndexFlatIP
from time_messenger import AsyncDriver

from src.config import (
    MODELS_PATH,
    SUMMARIZER_URL,
    TIME_CHANNELS,
    TIME_CHANNELS_GROUPS,
    TIME_DRIVER_CONFIG,
)
from src.logger import LogLevel, stdout_log
from src.s3 import s3_load_faiss_index
from src.utils.messages import load_messages
from src.utils.text_cleaning import clean_text, get_text_from_post
from src.utils.threads import compute_bot_ids, resolve_questioner
from src.utils.time_api import fetch_thread_posts

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class ValidateError(Exception):
    pass


@dataclass
class GroupInfo:
    messages: list[str]
    ids: list[str]
    index: IndexFlatIP


def load_groups_info() -> dict[str, GroupInfo]:
    group_info = {}
    for group in TIME_CHANNELS_GROUPS:
        stdout_log(f"Загрузка сообщений для группы {group}", LogLevel.DEBUG)
        messages, ids = load_messages(f"{MODELS_PATH}/{group}/messages.json")
        stdout_log(f"Получение индекса для группы {group}", LogLevel.DEBUG)
        try:
            index = s3_load_faiss_index(f"{MODELS_PATH}/{group}/index.faiss")
        except Exception as e:
            stdout_log(f"Ошибка загрузки индекса: {e}", LogLevel.WARN)
            continue
        group_info[group] = GroupInfo(
            messages=messages,
            ids=ids,
            index=index,
        )
    return group_info


class QuestionsSearcher:
    def __init__(self):
        self.groups_info = load_groups_info()
        stdout_log("Загрузка модели", LogLevel.DEBUG)
        try:
            model, cross_encoder = load_model()
        except Exception as e:
            stdout_log(f"Ошибка загрузки модели: {e}", LogLevel.FATAL)
            raise

        self.model = model
        self.cross_encoder = cross_encoder

        self.time_driver: Optional[AsyncDriver] = None
        self.ws_task: Optional[asyncio.Task] = None
        self._exiting: bool = False
        self._seen_threads: OrderedDict[str, None] = OrderedDict()
        self._seen_threads_max: int = 4096

    def _already_responded(self, root_id: str) -> bool:
        if root_id in self._seen_threads:
            self._seen_threads.move_to_end(root_id)
            return True
        return False

    def _mark_responded(self, root_id: str) -> None:
        self._seen_threads[root_id] = None
        if len(self._seen_threads) > self._seen_threads_max:
            self._seen_threads.popitem(last=False)

    def _concat_should_proceed(self, ch_cfg: dict, post: dict) -> bool:
        post_id = post.get("id", "")
        root_id = post.get("root_id") or post_id
        if not root_id or self._already_responded(root_id):
            return False

        if post.get("root_id"):
            try:
                thread_posts = fetch_thread_posts(root_id)
            except Exception as e:
                stdout_log(f"Ошибка получения треда {root_id}: {e}", LogLevel.WARN)
                return False
            if not any(p.get("id") == post_id for p in thread_posts):
                thread_posts.append(post)
        else:
            thread_posts = [post]

        questioner_id = resolve_questioner(thread_posts, compute_bot_ids(ch_cfg))
        if questioner_id is None or post.get("user_id") != questioner_id:
            return False

        questioner_posts = sorted(
            (p for p in thread_posts if p.get("user_id") == questioner_id),
            key=lambda p: p.get("create_at", 0),
        )
        if not questioner_posts or questioner_posts[0].get("id") != post_id:
            return False

        return True

    async def start(self):
        self.time_driver = AsyncDriver(options=TIME_DRIVER_CONFIG)
        await self.time_driver.login()

        async def websocket_wrapper():
            assert self.time_driver is not None
            await self.time_driver.init_websocket(self.event_handler)

        self.ws_task = asyncio.create_task(websocket_wrapper(), name="time-ws")

        def on_ws_done(task: asyncio.Task):
            if self._exiting:
                return

            if task.cancelled():
                return

            try:
                exc = task.exception()
            except Exception as e:
                stdout_log(f"Websocket task .exception() failed: {e}", LogLevel.FATAL)
                self._hard_exit()
                return

            if exc is None:
                stdout_log("Websocket stopped without exception (treat as fatal)", LogLevel.FATAL)
                self._hard_exit()
                return

            stdout_log(f"Websocket crashed: {exc!r}", LogLevel.FATAL)
            self._hard_exit()

        self.ws_task.add_done_callback(on_ws_done)

    def _hard_exit(self):
        self._exiting = True
        os._exit(1)

    async def stop(self):
        if self.ws_task is not None:
            self.ws_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.ws_task

        if self.time_driver is not None:
            aclose = getattr(self.time_driver, "aclose", None)
            close = getattr(self.time_driver, "close", None)

            if callable(aclose):
                res = aclose()
                if asyncio.iscoroutine(res):
                    await res
            elif callable(close):
                res = close()
                if asyncio.iscoroutine(res):
                    await res

    async def event_handler(self, message):
        try:
            data = json.loads(message)
            if data.get("event") != "posted":
                return
            post = json.loads(data.get("data", {}).get("post", ""))
            channel_id = post.get("channel_id")
            user_id = post.get("user_id", "")
            ch_cfg = TIME_CHANNELS.get(channel_id, {})
            if channel_id not in TIME_CHANNELS or not ch_cfg.get("questions_searcher"):
                return
            root_id = post.get("root_id", "")
            concat_mode = ch_cfg.get("concat_thread_messages_from_author", False)
            if concat_mode:
                if not self._concat_should_proceed(ch_cfg, post):
                    return
            elif root_id:
                return
        except Exception:
            return
        message = get_text_from_post(post)
        try:
            answer = await self.analyze_text(message, channel_id, user_id)
        except ValidateError:
            return
        except Exception as e:
            stdout_log(f"Ошибка анализа текста: {e}")
            return
        if len(answer) > 0:
            answer_root_id = post.get("root_id") or post.get("id", "")
            try:
                await self.create_answer(answer, answer_root_id, channel_id)
            except Exception as e:
                stdout_log(f"Ошибка отправки текста: {e}")
                return
            if concat_mode and answer_root_id:
                self._mark_responded(answer_root_id)

    async def analyze_text(self, text: str, channel_id: str, user_id: str = "") -> str:
        if channel_id not in TIME_CHANNELS:
            raise ValidateError("Канал не поддерживается")
        group = TIME_CHANNELS[channel_id]["group"]
        header = TIME_CHANNELS_GROUPS[group]["regex"]["header"]
        footer = TIME_CHANNELS_GROUPS[group]["regex"]["footer"]
        regex_users_ids = TIME_CHANNELS[channel_id]["regex_users_ids"]
        is_bot = bool(regex_users_ids) and user_id in regex_users_ids
        text = clean_text(text, is_bot, header, footer)
        if len(text) < 30:
            raise ValidateError("Вопрос слишком короткий для поиска")
        if self.groups_info.get(group) is None:
            stdout_log(f"Группа {group} не найдена в self.groups_info", LogLevel.WARN)
            raise ValidateError("Группа не найдена")
        results = search_with_rerank(
            text,
            self.model,
            self.cross_encoder,
            self.groups_info[group].index,
            self.groups_info[group].ids,
            self.groups_info[group].messages,
        )
        if results[0]["rerank_score"] < TIME_CHANNELS[channel_id]["answer_rate"]:
            raise ValidateError("Низкий рейтинг схожести")
        res_text = ""
        if results[0]["rerank_score"] > 0.8 and TIME_CHANNELS[channel_id]["answer"]:
            quick_answer = self.create_quick_answer(results[0]["id"], text)
            if len(quick_answer) > 30:
                res_text += (
                    "_Ответ создан AI и не является 100% истинным_\n"
                    f"Ответ на основе схожего треда:\n{quick_answer}\n"
                )
        channels_names = TIME_CHANNELS_GROUPS[group]["channels_names"]
        res_text += f"Схожие треды в {channels_names}:\n"
        for i, res in enumerate(results):
            if res["rerank_score"] < TIME_CHANNELS[channel_id]["answer_rate"]:
                continue
            res_text += f"{i + 1}. [Тред со схожестью {res['rerank_score']:.2f}]({res['url']})\n"
        res_text += (
            "Краткое содержание тредов: ```@ summarize thread_url``` "
            "или ```/summarize thread_url```"
        )
        return res_text

    def create_quick_answer(self, thread_id: str, question: str) -> str:
        try:
            response = requests.post(
                SUMMARIZER_URL,
                data={"thread_id": thread_id, "question": question},
                verify=False,
                timeout=400,
            )
            response.raise_for_status()
            answer = response.json().get("text", "")
            if "*Ошибка*" in answer or answer.startswith("Ошибка.") or len(answer) < 30:
                return ""
            return answer
        except Exception as e:
            stdout_log(f"Ошибка получения ответа от {SUMMARIZER_URL}: {e}")
        return ""

    async def create_answer(self, text: str, post_id: str, channel_id: str):
        time_driver = AsyncDriver(options=TIME_DRIVER_CONFIG)
        async with time_driver:
            await time_driver.login()
            await time_driver.posts.create_post(
                options={"channel_id": channel_id, "message": text, "root_id": post_id},
            )
