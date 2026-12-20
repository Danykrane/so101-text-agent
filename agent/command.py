"""Разбор русской фразы в список заданий: грамматика, а если она не знает слов, один вызов LLM (agent/llm.py).
Не понял предмет или место → CommandError с вопросом. Место молча не угадываем."""

from __future__ import annotations

import difflib
import re

from agent import llm
from agent.contracts import Command, Destination, ObjectQuery

COLORS = {"розов": "pink", "красн": "red", "оранжев": "orange", "желт": "yellow", "зелен": "green", "син": "blue",
          "голуб": "light blue", "черн": "black", "бел": "white", "сер": "gray", "фиолетов": "purple", "коричнев": "brown"}
ADJECTIVES = {"стеклян": "glass", "прозрачн": "transparent", "маленьк": "small", "больш": "large", "кругл": "round",
              "деревян": "wooden", "пластиков": "plastic", "металлическ": "metal"}
NOUNS = {"палетк": "compact box", "коробочк": "small box", "коробк": "box", "мандарин": "mandarin orange",
         "апельсин": "orange fruit", "яблок": "apple", "лимон": "lemon", "кубик": "cube", "куб": "cube",
         "миск": "bowl", "емкост": "bowl", "чаш": "bowl", "тарелк": "plate", "кружк": "mug", "стакан": "glass cup",
         "мяч": "ball", "шарик": "ball", "ручк": "pen", "маркер": "marker", "карандаш": "pencil", "ластик": "eraser",
         "крышк": "lid", "игрушк": "toy", "конфет": "candy", "ложк": "spoon"}
BOARD = ("доск", "дощечк", "досочк", "подставк")
TAKE = ("возьм", "взять", "бери", "подним", "захват", "схват", "достан", "достат", "вытащ", "подбер", "забер")
PUT = ("полож", "клад", "постав", "помест", "опуст", "брос", "убер", "сложи", "собер")
SPREAD = ("расстав", "разлож", "расклад")
MOVE = ("перелож", "перемест", "перенес", "перестав")
GIVE = ("отда", "дай", "пода", "переда", "принес")
STOP = ("стоп", "стой", "останов", "хватит", "отмен", "замри", "прекрат")
LOOK = ("осмотр", "огляд")
REST = ("сложись", "сложиться", "домой", "отдыха")
EVERY = {"все", "предметы", "вещи"}
PRONOUN = {"ее", "его", "их", "ней", "нее", "него", "нему", "это", "этот", "эту"}
FILLER = {"пожалуйста", "и", "а", "потом", "затем", "теперь", "робот", "же", "ка", "давай", "ты", "стоишь", "которой",
          "которая", "лежит", "стоит", "мне", "аккуратно", "самый", "самую", "там", "обратно", "снова", "отдельно", "по", "отдельности", "со", "с", "из", "от", "к", "у", "на", "в", "во", "край", "краю", "части",
          "часть", "сторону", "стороне"}
SIDE_WORDS = {"справа", "слева", "правее", "левее", "рядом", "около", "возле"}
HAND = {"руку", "руки", "ладонь"}
ANGLE = ("угол", "углу", "угл")
NEAR, FAR = ("ближн", "задн", "зад", "ближе"), ("дальн", "передн", "перед", "дальше")
SIDES = ("прав", "лев", "крайн", *NEAR, *FAR)
CENTER = ("центр", "середин", "посередин", "посредин")
AGAIN = ("повтор", "попробу", "попроб")


class CommandError(Exception):
    """Понятный пользователю отказ. unknown: грамматике не хватило слов, можно спросить LLM."""

    def __init__(self, text: str, unknown: bool = False):
        super().__init__(text)
        self.unknown = unknown


def _is(word: str, stems) -> bool:
    return any(word.startswith(s) for s in stems)


def _stem(word: str, table: dict) -> str | None:
    return max((s for s in table if word.startswith(s)), key=len, default=None)


def _objects(words: list[str]) -> list[ObjectQuery]:
    """Предметы по порядку: прилагательные перед существительным относятся к нему."""
    out, adj = [], []
    for w in words:
        noun = _stem(w, NOUNS)
        if noun:
            colors = [COLORS[s] for a in adj if (s := _stem(a, COLORS))]
            english = [ADJECTIVES.get(_stem(a, ADJECTIVES) or "") or COLORS.get(_stem(a, COLORS) or "", "") for a in adj]
            out.append(ObjectQuery(" ".join([*adj, w]), " ".join([*filter(None, english), NOUNS[noun]]),
                                   colors[0] if colors else None))
            adj = []
        elif _stem(w, COLORS) or _stem(w, ADJECTIVES):
            adj.append(w)
    return out


def _destination(words: list[str]) -> Destination | None:
    """Место в словах после предмета; None = места нет."""
    text = " ".join(words)
    if any(_is(w, ANGLE) for w in words):
        if _objects(words) or "стол" in text:
            raise CommandError("Углы умею только у доски, на которой стою")
        right, left = (any(w.startswith(s) for w in words) for s in ("прав", "лев"))
        if right == left:
            raise CommandError("Какой угол: правый или левый?")
        near = any(_is(w, NEAR) for w in words)
        return Destination("corner", None, ("near_" if near else "far_") + ("right" if right else "left"))
    if re.search(r"\b(в|во) (руку|руки|ладонь)\b", text):
        return Destination("hand")
    refs = _objects(words)
    if not refs and (area := _area(words)):
        return Destination("corner", None, area)
    for pattern, relation in ((r"\b(справа|правее)\b", "right_of"), (r"\b(слева|левее)\b", "left_of"),
                              (r"\b(рядом|около|возле)\b", "near"), (r"\b(в|во)\b", "in"), (r"\bна\b", "on")):
        if re.search(pattern, text):
            if len(refs) == 1:
                return Destination(relation, refs[0])
            if not refs and relation == "on" and any(_is(w, BOARD) for w in words):
                return Destination("on")
            raise CommandError("Не понял, куда положить: назовите одно место")
    return None


def _area(words: list[str]) -> str | None:
    """«в центр», «на левую часть доски», «в дальний правый край» → место на доске. Стороны спорят друг с другом → None."""
    if any(_is(w, CENTER) for w in words):
        return "center"
    has = lambda stems: any(_is(w, stems) for w in words)  # noqa: E731
    depth = [n for n, stems in (("near", NEAR), ("far", FAR)) if has(stems)]
    side = [n for n, stems in (("left", ("лев",)), ("right", ("прав",))) if has(stems)]
    return "_".join(depth + side) if max(len(depth), len(side)) == 1 else None


def _spell(word: str) -> str:
    """Опечатка в названии предмета: «апульсин» → «апельсин». Что понял, пользователь видит до движения."""
    if len(word) < 5 or word in FILLER | PRONOUN | SIDE_WORDS | HAND | EVERY | {"стола"} or _stem(word, {**NOUNS, **COLORS, **ADJECTIVES}) or _is(
            word, (*BOARD, *SIDES, *ANGLE, *CENTER, *TAKE, *PUT, *SPREAD, *MOVE, *GIVE, *STOP, *LOOK, *REST, *AGAIN)):
        return word
    score, stem = max((difflib.SequenceMatcher(None, word[:len(s)], s).ratio(), s) for s in NOUNS if len(s) > 4)
    return stem + word[len(stem):] if score > 0.8 else word


def again(text: str) -> bool:
    """«еще раз», «попробуй снова», «повтори»: повторить прошлую фразу."""
    words = re.findall(r"[а-я]+", text.lower().replace("\u0451", "е"))
    return (any(_is(w, AGAIN) for w in words) or "раз" in words) and not _objects(words) and not any(_is(w, (*STOP, *BOARD, *ANGLE)) for w in words)


def _clauses(words: list[str], verbs: list[tuple[int, str]]) -> list[tuple[set[str], list[str], list[str]]]:
    """Фраза → [(глаголы, слова о предмете, слова о месте)]. «Возьми А и положи в Б» = одно задание.
    Новое начинается с глагола после названного места и с предмета после него: «А в Б, а В в Г»."""
    out: list[tuple[set[str], list[str], list[str]]] = []
    for n, (i, kind) in enumerate(verbs):
        part = words[0 if n == 0 else i + 1:verbs[n + 1][0] if n + 1 < len(verbs) else len(words)]
        if n == 0:
            part = [w for j, w in enumerate(part) if j != i]
        while True:
            at = next((j for j, w in enumerate(part) if w in SIDE_WORDS or w in ("в", "во", "на") or _is(w, ANGLE + CENTER)), len(part))
            head, rest = part[:at], part[at:]
            # место закончилось, если после его названия идет новый предмет, а за ним снова предлог
            named = next((j for j, w in enumerate(rest) if _stem(w, NOUNS) or _is(w, ANGLE + CENTER) or w in HAND), len(rest))
            new = next((j for j in range(named + 1, len(rest)) if (_stem(rest[j], NOUNS) or _stem(rest[j], COLORS) or _stem(rest[j], ADJECTIVES))
                        and any(w in SIDE_WORDS or w in ("в", "во", "на") for w in rest[j:])), None)
            tail = rest[:new]
            kinds = {kind}
            if out and not out[-1][2] and "spread" not in out[-1][0] and (kind in ("put", "spread")) and not _objects(head) and not EVERY & set(head):
                kinds, head = out[-1][0] | kinds, out[-1][1] + head  # «возьми А» + «и положи в Б»
                out.pop()
            out.append((kinds, head, tail))
            if new is None:
                break
            part = rest[new:]
    return out


def parse(text: str, last: ObjectQuery | None = None) -> list[Command]:
    """last: предмет прошлой фразы, на него указывают «ее» и «его»."""
    words = re.findall(r"[a-z0-9а-я]+", text.lower().replace("\u0451", "е"))
    if not words:
        raise CommandError("Пустая команда")
    words = [_spell(w) for w in words]
    if any(_is(w, STOP) for w in words):  # стоп важнее всего остального
        return [Command("stop")]
    if "не" in words:
        raise CommandError("Команды с «не» не понимаю, скажите, что сделать")
    verbs = [(i, k) for i, w in enumerate(words) for k, s in (("take", TAKE), ("put", PUT), ("spread", SPREAD), ("move", MOVE), ("give", GIVE))
             if _is(w, s) and not _is(w, REST)]
    if any(_is(w, REST) for w in words) or re.search(r"сложи\w* руку|поз\w+ покоя", " ".join(words)):
        if len(verbs) > ("руку" in words):
            raise CommandError("Сложиться прошу отдельной командой")
        return [Command("rest")]
    if any(_is(w, LOOK) for w in words):
        if verbs:
            raise CommandError("Осмотреться прошу отдельной командой")
        return [Command("look")]
    for i, w in enumerate(words):
        if not (w in FILLER | PRONOUN | SIDE_WORDS | HAND | EVERY | {"стола"} or any(i == v for v, _ in verbs) or _stem(w, NOUNS)
                or _stem(w, COLORS) or _stem(w, ADJECTIVES) or _is(w, BOARD + SIDES + ANGLE + CENTER)):
            raise CommandError(f"Не понял слово «{w}», скажите проще", unknown=True)
    if not verbs and words[0] in ("в", "во", "на") and len(_objects(words)) < 2:  # «в левый угол»: о том, что уже в губках
        words, verbs = ["положи", *words], [(0, "put")]
    if not verbs:
        raise CommandError("Не понял, что сделать: взять, положить, переложить или отдать?", unknown=True)
    out: list[Command] = []
    before: list[Command] = []  # задания прошлой части фразы: «потом достань» без предмета относится к ним
    clauses = _clauses(words, verbs)
    for n, (kinds, head, tail) in enumerate(clauses):
        source, head = _source(head)
        objects, dest = _objects(head), _destination(tail)
        every = bool(EVERY & set(head))
        if every and objects:
            raise CommandError("Назовите предметы по одному или скажите «все»")
        if not objects and not every and any(w in PRONOUN for w in head) and not before:
            objects = [last] if last else []
        if not objects and not every and before and (kinds & {"take", "move", "spread"} or any(w in PRONOUN for w in head)):
            every, objects = before[0].every, [c.obj for c in before if c.obj]
            if source is None and before[0].dest and before[0].dest.relation == "in":
                source = before[0].dest.ref
        if dest is None or "spread" in kinds and dest.relation == "on" and dest.ref is None:
            if "give" in kinds:
                dest = Destination("hand")
            elif "spread" in kinds or every and source:  # «достань все из миски»: другого места у предметов нет
                dest = Destination("apart")
                every = every or not objects
        if every and dest and dest.relation in ("hand", "corner"):
            raise CommandError("Так переношу только по одному предмету, назовите какой")
        if dest is None:
            if kinds != {"take"}:
                raise CommandError("Не понял, куда положить")
            if not objects:
                raise CommandError("Какой предмет взять, не понял" if not every else "Куда положить все предметы?")
            if len(objects) > 1 or n < len(clauses) - 1:
                raise CommandError(f"Не понял, куда положить: {', '.join(o.text for o in objects)}")
            before = [Command("pick", objects[0], None, False, source)]
        elif every:
            before = [Command("pick_place", None, dest, True, source)]
        elif objects:
            before = [Command("pick_place", o, dest, False, source) for o in objects]
        elif kinds & {"take", "move"} or n:
            raise CommandError("Не понял, какой предмет взять")
        else:
            before = [Command("place", None, dest)]
        out += before
    return out


def _source(head: list[str]) -> tuple[ObjectQuery | None, list[str]]:
    """«мандарин из миски» → (миска, [мандарин]). «Со стола» и «с доски» ничего не уточняют."""
    i = next((i for i, w in enumerate(head) if w in ("из", "со", "с")), None)
    if i is None:
        return None, head
    end = next((j + 1 for j in range(i + 1, len(head)) if _stem(head[j], NOUNS)), None)
    if end is None or head[i] != "из":
        return None, head
    return _objects(head[i:end])[0], head[:i] + head[end:]


def understand(text: str, last: ObjectQuery | None = None, ask=llm.ask) -> tuple[list[Command], str]:
    """→ (задания по порядку, чем разобрана: «грамматика» или «LLM»)."""
    try:
        return parse(text, last), "грамматика"
    except CommandError as e:
        if not e.unknown:
            raise  # смысл понятен, не хватает уточнения: его даст только пользователь
        try:
            return llm.to_commands(ask(text)), "LLM"
        except llm.LLMUnavailable:
            raise e from None
        except (ValueError, KeyError, TypeError, AttributeError) as bad:
            raise CommandError(str(bad) if type(bad) is ValueError else str(e)) from bad
