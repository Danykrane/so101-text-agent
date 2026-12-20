#!/usr/bin/env python3
"""Скачать данные и веса в нужные папки и сверить sha256. Только стандартная библиотека.

python download.py            список наборов и размеров
python download.py real yoloe verifier
python download.py all

Наборы проекта лежат в релизах этого репозитория. Пока он закрытый, нужен вход `gh auth login`.
Веса YOLOE скачиваются у Ultralytics (AGPL-3.0), здесь их копии нет.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "Danykrane/so101-text-agent"
MANIFEST = json.loads((HERE / "download.json").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, out: Path) -> None:
    """Обычная загрузка; закрытый релиз отвечает 404, тогда через gh."""
    print("  ", url, flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(out, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    except urllib.error.HTTPError as e:
        if e.code != 404 or REPO not in url or not shutil.which("gh"):
            raise
        tag, name = url.split("/")[-2:]
        subprocess.run(["gh", "release", "download", tag, "-R", REPO, "-p", name, "-O", str(out), "--clobber"], check=True)


def get(name: str) -> None:
    item = MANIFEST[name]
    dest = Path(item["to"]).expanduser()
    dest = dest if dest.is_absolute() else HERE / dest
    dest.mkdir(parents=True, exist_ok=True)
    print(f"{name} → {dest}")
    for f in item["files"]:
        target = dest / f["name"]
        done = dest / f".{f['name']}.ok"  # архив распакован и удален, помним его сумму
        if target.exists() and sha256(target) == f["sha256"] or done.exists() and done.read_text() == f["sha256"]:
            print("   уже есть:", f["name"])
            continue
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            got = Path(tmp) / f["name"]
            with open(got, "wb") as whole:  # файл больше 2 ГБ лежит в релизе частями
                for url in f["urls"]:
                    part = Path(tmp) / "part"
                    fetch(url, part)
                    with open(part, "rb") as p:
                        shutil.copyfileobj(p, whole, 1 << 20)
            if sha256(got) != f["sha256"]:
                sys.exit(f"Не сошлась сумма {f['name']}: файл поврежден или подменен, ничего не записано")
            if got.suffix == ".tar":
                with tarfile.open(got) as t:
                    t.extractall(dest, filter="data")
                done.write_text(f["sha256"])
            else:
                got.replace(target)
    print("   готово")


if __name__ == "__main__":
    names = list(MANIFEST) if sys.argv[1:] == ["all"] else sys.argv[1:]
    if bad := [n for n in names if n not in MANIFEST]:
        sys.exit(f"Нет такого набора: {', '.join(bad)}")
    for n in names:
        get(n)
    if not names:
        for n, i in MANIFEST.items():
            print(f"{n:27} {sum(f['size'] for f in i['files']) / 1e6:7.0f} МБ  {i['about']}")
