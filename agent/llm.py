"""Запасной разбор фразы, которую не поняла грамматика: один вызов Claude, наружу уходит только текст команды.

Нет пакета, входа в API или сети, долгий или странный ответ → LLMUnavailable, и пользователь видит ошибку
грамматики. Ответ проверяется: место модель не додумывает, при неясности возвращает problem.
"""

from __future__ import annotations

import json
from typing import get_args

from agent.contracts import Command, Corner, Destination, ObjectQuery, Relation

MODEL = "claude-opus-5-5"
TIMEOUT_S = 4.0  # дольше ждать хуже, чем попросить сказать иначе
ACTIONS = ("pick_place", "pick", "place", "rest", "stop", "look")
SYSTEM = """Ты переводишь русскую команду для настольной руки-робота в JSON. Ничего не выполняй и не отвечай на вопросы.
commands: задания по порядку, каждое про один предмет или про все сразу (every = true, object пустой).
source: емкость, из которой брать; иначе пустые строки.
action: pick_place (взять и положить), pick (только взять), place (положить то, что уже в губках), rest (сложиться), stop, look (осмотреть стол).
object и ref: text = слова пользователя, prompt = короткий английский запрос детектору предметов ("pink compact box"),
color = английское слово или пусто. Предмет не нужен или не назван: пустые строки.
relation: in (внутрь емкости ref), on (на предмет ref; пустой ref = на доску робота), corner (угол доски, тогда corner
обязателен), left_of, right_of, near (относительно ref), hand (отдать в руку), apart (расставить по доске
отдельно друг от друга), none (места нет).
corner: стороны с точки зрения робота; near = ближе к основанию, far = дальше; center, near, far, left, right без второго
слова = центр доски или середина этой стороны (relation тоже corner); иначе none.
Если предмет, место или действие не названы ясно, их несколько или робот этого не умеет, не угадывай:
заполни problem одной короткой фразой по-русски для пользователя. Иначе problem пустой."""
_TEXT = {"type": "string"}
_THING = {"type": "object", "additionalProperties": False, "required": ["text", "prompt", "color"],
          "properties": {"text": _TEXT, "prompt": _TEXT, "color": _TEXT}}
_JOB = {"action": {"type": "string", "enum": list(ACTIONS)}, "object": _THING, "every": {"type": "boolean"}, "source": _THING,
        "relation": {"type": "string", "enum": [*get_args(Relation), "none"]}, "ref": _THING,
        "corner": {"type": "string", "enum": [*get_args(Corner), "none"]}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["commands", "problem"],
          "properties": {"problem": _TEXT, "commands": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": list(_JOB), "properties": _JOB}}}}


class LLMUnavailable(Exception):
    """Спросить не удалось."""


def ask(text: str) -> dict:
    """Один вызов. → JSON по SCHEMA."""
    try:
        import anthropic

        r = anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=0).beta.messages.create(
            model=MODEL, max_tokens=1000, system=SYSTEM, messages=[{"role": "user", "content": text}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        if r.stop_reason != "end_turn":
            raise LLMUnavailable(f"ответ не закончен: {r.stop_reason}")
        return json.loads(next(b.text for b in r.content if b.type == "text"))
    except LLMUnavailable:
        raise
    except Exception as e:  # noqa: BLE001 — нет пакета, ключа, сети; ответ не JSON: для руки это одно и то же
        raise LLMUnavailable(f"{type(e).__name__}: {e}") from e


def to_commands(d: dict) -> list[Command]:
    """Проверенный ответ → задания. Неясность → ValueError с текстом для пользователя."""
    if d["problem"].strip():
        raise ValueError(d["problem"].strip()[:200])
    out = [_command(c) for c in d["commands"]]
    if not out or len(out) > 1 and any(c.action not in ("pick_place", "place") for c in out[:-1]):
        raise ValueError("Не понял команду, скажите проще")
    return out


def _command(d: dict) -> Command:
    things = [ObjectQuery(t["text"].strip()[:60], t["prompt"].strip()[:60], t["color"].strip() or None)
              if t["prompt"].strip() else None for t in (d["object"], d["ref"], d["source"])]
    obj, ref, source = things
    every = bool(d["every"]) and obj is None
    action, relation, corner = d["action"], d["relation"], d["corner"]
    if action not in ACTIONS or relation not in _JOB["relation"]["enum"]:
        raise ValueError("Не понял команду, скажите проще")
    if action in ("rest", "stop", "look"):
        return Command(action)
    if action == "pick" and obj is None or action == "pick_place" and obj is None and not every:
        raise ValueError("Не понял, какой предмет взять")
    if action == "pick":
        return Command("pick", obj, None, False, source)
    if relation == "none" or relation in ("in", "left_of", "right_of", "near") and ref is None:
        raise ValueError("Не понял, куда положить")
    if relation == "corner" and corner not in get_args(Corner):
        raise ValueError("Какой угол: правый или левый?")
    if every and relation in ("hand", "corner"):
        raise ValueError("Так переношу только по одному предмету, назовите какой")
    return Command(action, obj if action == "pick_place" else None,
                   Destination(relation, None if relation in ("corner", "hand") else ref, corner if relation == "corner" else None), every and action == "pick_place", source)
