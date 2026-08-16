#!/usr/bin/env python3
"""Generate deterministic CSV fixtures for word analysis."""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "test_data"
FIELDS = ["单词", "词性", "释义", "背诵日期", "是否掌握"]
PARTS = ["名词", "动词", "形容词", "副词"]
STATUS_TRUE = ["是", "yes", "Y", "1", "true", "掌握", "已掌握"]
STATUS_FALSE = ["否", "no", "N", "0", "false", "未掌握", "未", ""]


def format_date(day: date, style_index: int) -> str:
    styles = [
        day.strftime("%Y-%m-%d"),
        day.strftime("%Y/%m/%d"),
        day.strftime("%Y年%m月%d日"),
        f"{day.year}年{day.month}月{day.day}日",
    ]
    return styles[style_index % len(styles)]


def build_clean_rows() -> list[dict[str, str]]:
    start = date(2024, 9, 1)
    rows: list[dict[str, str]] = []
    for index in range(100):
        word_no = index + 1
        part = PARTS[index % len(PARTS)]
        day = start + timedelta(days=index % 30)
        mastered = "是" if index % 3 else "未掌握"
        rows.append(
            {
                "单词": f"word{word_no:03d}",
                "词性": part,
                "释义": f"释义{word_no:03d}",
                "背诵日期": day.strftime("%Y-%m-%d"),
                "是否掌握": mastered,
            }
        )
    return rows


def variant_row(base: dict[str, str], set_index: int, row_index: int) -> dict[str, str]:
    word = base["单词"]
    if row_index % 10 == 0:
        word = word.upper()
    elif row_index % 10 == 1:
        word = f" {word} "

    word_no = word_no_from_base(base)
    if row_index >= 100 and word_no % 7 == 0:
        part = base["词性"]
    elif row_index % 8 == 0:
        part = PARTS[(PARTS.index(base["词性"]) + 1) % len(PARTS)]
    else:
        part = base["词性"]

    if word_no % 35 == 0 and row_index < 100:
        meaning = base["释义"]
    elif word_no % 35 == 0 and row_index >= 100:
        meaning = f"{base['释义']}补充{set_index}"
    elif row_index >= 100 and word_no % 7 == 0:
        meaning = f"{base['释义']}补充{set_index}"
    elif row_index % 5 == 0:
        meaning = f"{base['释义']}补充{set_index}"
    else:
        meaning = base["释义"]

    day = date(2024, 9, 1) + timedelta(days=(row_index + set_index) % 45)
    status_pool = STATUS_FALSE if word_no % 5 == 0 else STATUS_TRUE

    return {
        "单词": word,
        "词性": part,
        "释义": meaning,
        "背诵日期": format_date(day, row_index + set_index),
        "是否掌握": status_pool[(row_index + set_index) % len(status_pool)],
    }


def word_no_from_base(base: dict[str, str]) -> int:
    return int(base["单词"].replace("word", ""))


def build_input_rows(clean_rows: list[dict[str, str]], set_index: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for row_index in range(200):
        base = clean_rows[(row_index + set_index * 7) % len(clean_rows)]
        rows.append(variant_row(base, set_index, row_index))
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    clean_rows = build_clean_rows()
    write_csv(DATA_DIR / "clean_words_100.csv", clean_rows)
    for set_index in range(1, 6):
        write_csv(DATA_DIR / f"input_words_set_{set_index}.csv", build_input_rows(clean_rows, set_index))


if __name__ == "__main__":
    main()
