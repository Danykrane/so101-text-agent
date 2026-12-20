# Данные

Скачать: `python download.py <набор>`, суммы в [download.json](../download.json). Лицензия CC BY 4.0.

| Набор | Откуда | Куда ложится |
|---|---|---|
| `real` | настоящая рука, 20.12.2026 | `data/real/`, [описание полей](../data/real/README.md) |
| `sim_demos` | MuJoCo, 900 удачных демонстраций, 155 078 кадров | `data/sim/so101_demos_v2/` |
| `sim_verif` | MuJoCo, 1000 эпизодов, 605 удачных, 165 007 кадров | `data/sim/so101_verif/` |
| `sim_verif_small` | те же 1000 эпизодов, 55 342 пары кадров 160×120 | `data/sim/so101_verif/small.npz` |

![Демонстрация из набора](img/sim_demo.gif)

*Симулятор MuJoCo, скорость x1. Цвета, свет, фон и лишние вещи случайны, это нарочно.*

## Наборы симулятора

Формат LeRobot v3.0, 20 кадров/с. Задача одна: `put the object into the bowl`. Предмет: палетка (`box`) или мандарин (`mandarin`).
Собирал эксперт, который знает истинные места предметов: `cluster/expert.py`, `cluster/collect.py`.

| Поле | Что |
|---|---|
| `observation.images.wrist`, `observation.images.scene` | камера гриппера и сбоку, видео |
| `observation.state`, `action` | 5 суставов в °, гриппер в % |
| `label.box`, `label.mandarin` | где предмет: 0 ни там ни там, 1 в губках, 2 в миске |
| `label.disturbed` | в эпизоде уже была помеха |
| `episodes_info.json` | `success`, `attempts`, `target`, `distractor`, `noise` ошибка зрения в м, `disturb` помеха, `seed` |

`small.npz`: `wrist`, `scene` (N, 120, 160, 3) RGB; `state`, `state_prev` (N, 6); `labels` (N, 2) палетка и мандарин; `ep`, `t`, `disturbed`.

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/so101_demos_v2", root="data/sim/so101_demos_v2")
```

Ограничения:

- `action` гриппера приказывает 8 %, а губки встают на предмете на 24–35 %. На настоящей руке такая команда раздавит мандарин.
- Миска неподвижна, стекло без преломления. Трение и усилие губок на роботе не измерены.
- Сцена подогнана под одну кухню и одну руку.
