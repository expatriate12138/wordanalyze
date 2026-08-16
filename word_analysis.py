#!/usr/bin/env python3
"""Analyze vocabulary memorization records from a CSV file."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable


REQUIRED_COLUMNS = {"单词", "词性", "背诵日期", "是否掌握"}
MASTERED_VALUES = {"是", "yes", "y", "1", "true", "掌握", "已掌握"}
UNMASTERED_VALUES = {"否", "no", "n", "0", "false", "未掌握", "未", ""}
DEFAULT_HISTORY_PATH = ".word_history.json"


@dataclass
class WordRecord:
    word: str
    normalized_word: str
    parts_of_speech: list[str]
    meanings: list[str]
    first_review_date: date | None
    review_dates: list[date]
    mastered: bool
    row_numbers: list[int]


@dataclass
class AnalysisResult:
    total_count: int
    mastered_count: int
    unmastered_count: int
    mastery_rate: float
    average_per_day: float
    pos_distribution: dict[str, int]
    daily_counts: dict[date, int]
    unmastered_by_pos: dict[str, list[WordRecord]]
    suggestions: list[str]


def load_words(csv_path: str | Path) -> list[dict[str, str]]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{path}")
    if not path.is_file():
        raise ValueError(f"路径不是文件：{path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("CSV 文件为空或缺少表头")

        fieldnames = {name.strip() for name in reader.fieldnames if name}
        missing = REQUIRED_COLUMNS - fieldnames
        if missing:
            raise ValueError(f"CSV 缺少必要字段：{', '.join(sorted(missing))}")

        records: list[dict[str, str]] = []
        for row_number, row in enumerate(reader, start=2):
            clean_row = {(key or "").strip(): (value or "").strip() for key, value in row.items()}
            clean_row["_row"] = str(row_number)
            records.append(clean_row)

    if not records:
        raise ValueError("CSV 文件没有数据行")
    return records


def parse_review_date(value: str) -> date | None:
    raw = value.strip()
    if not raw:
        return None

    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y年%m月%d日"):
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


def parse_mastered(value: str) -> bool | None:
    normalized = value.strip().lower()
    if normalized in MASTERED_VALUES:
        return True
    if normalized in UNMASTERED_VALUES:
        return False
    return None


def normalize_word(value: str) -> str:
    return value.strip().lower()


def clean_records(raw_records: list[dict[str, str]]) -> tuple[list[WordRecord], list[str]]:
    records: list[WordRecord] = []
    warnings: list[str] = []

    for raw in raw_records:
        row_number = int(raw.get("_row", "0") or 0)
        word = raw.get("单词", "").strip()
        if not word:
            warnings.append(f"第 {row_number} 行单词为空，已跳过")
            continue

        part_of_speech = raw.get("词性", "").strip() or "未知词性"
        meaning = raw.get("释义", "").strip() or "-"

        raw_date = raw.get("背诵日期", "").strip()
        review_date = parse_review_date(raw_date)
        if raw_date and review_date is None:
            warnings.append(f"第 {row_number} 行背诵日期无法识别，未计入趋势统计")
        elif not raw_date:
            warnings.append(f"第 {row_number} 行背诵日期为空，未计入趋势统计")

        raw_mastered = raw.get("是否掌握", "").strip()
        mastered = parse_mastered(raw_mastered)
        if mastered is None:
            mastered = False
            warnings.append(f"第 {row_number} 行是否掌握无法识别，已按未掌握处理")
        elif not raw_mastered:
            warnings.append(f"第 {row_number} 行是否掌握为空，已按未掌握处理")

        records.append(
            WordRecord(
                word=word,
                normalized_word=normalize_word(word),
                parts_of_speech=[part_of_speech],
                meanings=[meaning],
                first_review_date=review_date,
                review_dates=[review_date] if review_date else [],
                mastered=mastered,
                row_numbers=[row_number],
            )
        )

    return records, warnings


def _append_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def merge_duplicate_words(records: list[WordRecord]) -> list[WordRecord]:
    merged: dict[str, WordRecord] = {}

    for record in records:
        existing = merged.get(record.normalized_word)
        if existing is None:
            merged[record.normalized_word] = WordRecord(
                word=record.word,
                normalized_word=record.normalized_word,
                parts_of_speech=list(record.parts_of_speech),
                meanings=list(record.meanings),
                first_review_date=record.first_review_date,
                review_dates=list(record.review_dates),
                mastered=record.mastered,
                row_numbers=list(record.row_numbers),
            )
            continue

        for part_of_speech in record.parts_of_speech:
            _append_unique(existing.parts_of_speech, part_of_speech)
        for meaning in record.meanings:
            _append_unique(existing.meanings, meaning)

        existing.review_dates.extend(record.review_dates)
        if existing.review_dates:
            existing.review_dates = sorted(set(existing.review_dates))
            existing.first_review_date = existing.review_dates[0]

        existing.mastered = existing.mastered or record.mastered
        existing.row_numbers.extend(record.row_numbers)

    return list(merged.values())


def load_history(history_path: str | Path) -> list[WordRecord]:
    path = Path(history_path)
    if not path.exists():
        return []
    if not path.is_file():
        raise ValueError(f"历史记录路径不是文件：{path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"历史记录文件格式错误：{path}") from exc

    if not isinstance(data, list):
        raise ValueError(f"历史记录文件格式错误：{path}")

    records: list[WordRecord] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"历史记录第 {index} 条格式错误")

        word = str(item.get("word", "")).strip()
        if not word:
            continue

        raw_review_dates = item.get("review_dates", [])
        if not isinstance(raw_review_dates, list):
            raw_review_dates = []
        review_dates = [
            parsed
            for value in raw_review_dates
            if isinstance(value, str)
            for parsed in [parse_review_date(value)]
            if parsed is not None
        ]
        if not review_dates and isinstance(item.get("first_review_date"), str):
            first_review_date = parse_review_date(item["first_review_date"])
            if first_review_date is not None:
                review_dates.append(first_review_date)
        review_dates = sorted(set(review_dates))
        first_review_date = review_dates[0] if review_dates else None

        raw_parts_of_speech = item.get("parts_of_speech", [])
        if not isinstance(raw_parts_of_speech, list):
            raw_parts_of_speech = []
        parts_of_speech = [
            str(value).strip()
            for value in raw_parts_of_speech
            if str(value).strip()
        ] or ["未知词性"]
        raw_meanings = item.get("meanings", [])
        if not isinstance(raw_meanings, list):
            raw_meanings = []
        meanings = [
            str(value).strip()
            for value in raw_meanings
            if str(value).strip()
        ] or ["-"]
        raw_row_numbers = item.get("row_numbers", [])
        if not isinstance(raw_row_numbers, list):
            raw_row_numbers = []
        row_numbers = [
            row_number
            for value in raw_row_numbers
            if isinstance(value, int) or str(value).isdigit()
            for row_number in [int(value)]
        ]
        raw_mastered = item.get("mastered", False)
        mastered = parse_mastered(raw_mastered) if isinstance(raw_mastered, str) else bool(raw_mastered)

        records.append(
            WordRecord(
                word=word,
                normalized_word=normalize_word(str(item.get("normalized_word", word))),
                parts_of_speech=parts_of_speech,
                meanings=meanings,
                first_review_date=first_review_date,
                review_dates=review_dates,
                mastered=bool(mastered),
                row_numbers=row_numbers,
            )
        )

    return merge_duplicate_words(records)


def save_history(records: list[WordRecord], history_path: str | Path) -> None:
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [
        {
            "word": record.word,
            "normalized_word": record.normalized_word,
            "parts_of_speech": record.parts_of_speech,
            "meanings": record.meanings,
            "first_review_date": format_date(record.first_review_date),
            "review_dates": [day.isoformat() for day in record.review_dates],
            "mastered": record.mastered,
            "row_numbers": record.row_numbers,
        }
        for record in sorted(records, key=lambda item: item.normalized_word)
    ]
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def analyze(records: list[WordRecord]) -> AnalysisResult:
    total_count = len(records)
    mastered_count = sum(1 for record in records if record.mastered)
    unmastered_count = total_count - mastered_count
    mastery_rate = mastered_count / total_count if total_count else 0.0

    daily_counter: Counter[date] = Counter(
        record.first_review_date for record in records if record.first_review_date is not None
    )
    daily_counts = dict(sorted(daily_counter.items()))
    average_per_day = (
        sum(daily_counts.values()) / len(daily_counts)
        if daily_counts
        else 0.0
    )

    pos_counter: Counter[str] = Counter()
    unmastered_by_pos: dict[str, list[WordRecord]] = defaultdict(list)
    for record in records:
        for part_of_speech in record.parts_of_speech:
            pos_counter[part_of_speech] += 1
            if not record.mastered:
                unmastered_by_pos[part_of_speech].append(record)

    sorted_unmastered = {
        pos: items
        for pos, items in sorted(
            unmastered_by_pos.items(), key=lambda item: (-len(item[1]), item[0])
        )
    }
    suggestions = generate_suggestions(sorted_unmastered)

    return AnalysisResult(
        total_count=total_count,
        mastered_count=mastered_count,
        unmastered_count=unmastered_count,
        mastery_rate=mastery_rate,
        average_per_day=average_per_day,
        pos_distribution=dict(sorted(pos_counter.items(), key=lambda item: (-item[1], item[0]))),
        daily_counts=daily_counts,
        unmastered_by_pos=sorted_unmastered,
        suggestions=suggestions,
    )


def generate_suggestions(unmastered_by_pos: dict[str, list[WordRecord]]) -> list[str]:
    if not unmastered_by_pos:
        return ["当前没有未掌握单词，建议继续按日期进行周期性复习。"]

    counts = {pos: len(records) for pos, records in unmastered_by_pos.items()}
    max_count = max(counts.values())
    priority_parts = [pos for pos, count in counts.items() if count == max_count]

    suggestions = [
        f"重点复习{'、'.join(priority_parts)}类单词，共 {max_count} 个未掌握。"
    ]

    remaining = [(pos, count) for pos, count in counts.items() if count != max_count]
    if remaining:
        pos, count = remaining[0]
        suggestions.append(f"其次关注{pos}类单词，共 {count} 个未掌握。")

    suggestions.append("建议优先复习无背诵日期或日期较早的未掌握单词。")
    return suggestions


def print_summary(
    result: AnalysisResult,
    warnings: list[str],
    report_path: str | Path,
    history_path: str | Path | None = None,
) -> None:
    print("单词背诵分析结果")
    print(f"总背诵单词数：{result.total_count}")
    print(f"已掌握数：{result.mastered_count}")
    print(f"未掌握数：{result.unmastered_count}")
    print(f"日均背诵量：{result.average_per_day:.2f}")
    print()
    print("高频词性分布：")
    if result.pos_distribution:
        for part_of_speech, count in result.pos_distribution.items():
            print(f"{part_of_speech}：{count}")
    else:
        print("无")

    if warnings:
        print()
        print("数据提示：")
        for warning in warnings[:10]:
            print(f"- {warning}")
        if len(warnings) > 10:
            print(f"- 还有 {len(warnings) - 10} 条提示未展示")

    print()
    print(f"报告已生成：{report_path}")
    if history_path is not None:
        print(f"历史记录已更新：{history_path}")


def generate_html_report(result: AnalysisResult, output_path: str | Path = "word_report.html") -> None:
    path = Path(output_path)
    html_content = build_html_report(result)
    path.write_text(html_content, encoding="utf-8")


def build_html_report(result: AnalysisResult) -> str:
    chart_svg = build_line_chart_svg(result.daily_counts)
    pos_rows = "\n".join(
        f"<tr><td>{escape_text(pos)}</td><td>{count}</td></tr>"
        for pos, count in result.pos_distribution.items()
    ) or "<tr><td colspan=\"2\">无数据</td></tr>"

    unmastered_sections = build_unmastered_sections(result.unmastered_by_pos)
    suggestions = "\n".join(
        f"<li>{escape_text(suggestion)}</li>" for suggestion in result.suggestions
    )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>单词背诵分析报告</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 32px; color: #222; }}
    h1 {{ margin-bottom: 24px; }}
    h2 {{ margin-top: 32px; border-bottom: 1px solid #ddd; padding-bottom: 8px; }}
    .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }}
    .metric {{ border: 1px solid #ddd; border-radius: 6px; padding: 14px; }}
    .metric strong {{ display: block; font-size: 24px; margin-top: 6px; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
    th, td {{ border: 1px solid #ddd; padding: 8px 10px; text-align: left; }}
    th {{ background: #f5f5f5; }}
    .word-group {{ margin-bottom: 18px; }}
    .empty {{ color: #666; }}
    svg {{ max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 6px; }}
  </style>
</head>
<body>
  <h1>单词背诵分析报告</h1>

  <h2>核心指标</h2>
  <div class="metrics">
    <div class="metric">总背诵单词数<strong>{result.total_count}</strong></div>
    <div class="metric">已掌握数<strong>{result.mastered_count}</strong></div>
    <div class="metric">未掌握数<strong>{result.unmastered_count}</strong></div>
    <div class="metric">掌握率<strong>{result.mastery_rate:.2%}</strong></div>
    <div class="metric">日均背诵量<strong>{result.average_per_day:.2f}</strong></div>
  </div>

  <h2>背诵进度折线图</h2>
  {chart_svg}

  <h2>高频词性分布</h2>
  <table>
    <thead><tr><th>词性</th><th>数量</th></tr></thead>
    <tbody>{pos_rows}</tbody>
  </table>

  <h2>未掌握单词清单</h2>
  {unmastered_sections}

  <h2>复习建议</h2>
  <ul>{suggestions}</ul>
</body>
</html>
"""


def build_line_chart_svg(daily_counts: dict[date, int]) -> str:
    if not daily_counts:
        return '<p class="empty">暂无有效背诵日期数据。</p>'

    width, height = 760, 280
    left, right, top, bottom = 56, 24, 24, 48
    plot_width = width - left - right
    plot_height = height - top - bottom
    items = list(daily_counts.items())
    max_count = max(daily_counts.values()) or 1

    points: list[tuple[float, float, date, int]] = []
    for index, (day, count) in enumerate(items):
        x = left + (plot_width * index / max(len(items) - 1, 1))
        y = top + plot_height - (plot_height * count / max_count)
        points.append((x, y, day, count))

    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in points)
    circles = "\n".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4"><title>{day.isoformat()}：{count}</title></circle>'
        for x, y, day, count in points
    )
    y_ticks = build_y_axis_ticks(max_count)
    y_axis_marks = "\n".join(
        build_y_axis_mark(tick, max_count, left, width - right, top, plot_height)
        for tick in y_ticks
    )
    label_indexes = set(select_axis_label_indexes(len(points)))
    labels = "\n".join(
        f'<text class="x-axis-label" x="{x:.1f}" y="{height - 18}" text-anchor="middle" font-size="11">{escape_text(day.strftime("%m-%d"))}</text>'
        for index, (x, _, day, _) in enumerate(points)
        if index in label_indexes
    )

    return f"""<svg viewBox="0 0 {width} {height}" role="img" aria-label="背诵进度折线图">
  <line x1="{left}" y1="{top}" x2="{left}" y2="{height - bottom}" stroke="#888" />
  <line x1="{left}" y1="{height - bottom}" x2="{width - right}" y2="{height - bottom}" stroke="#888" />
  <text x="12" y="{top + 8}" font-size="12">数量</text>
  <text x="{width - right - 24}" y="{height - 8}" font-size="12">日期</text>
  <g>{y_axis_marks}</g>
  <polyline fill="none" stroke="#2563eb" stroke-width="3" points="{polyline}" />
  <g fill="#2563eb">{circles}</g>
  <g fill="#555">{labels}</g>
</svg>"""


def build_y_axis_ticks(max_count: int, max_ticks: int = 5) -> list[int]:
    if max_count <= 0:
        return [0]
    step = max(1, math.ceil(max_count / max_ticks))
    ticks = list(range(0, max_count + 1, step))
    if ticks[-1] != max_count:
        ticks.append(max_count)
    return ticks


def build_y_axis_mark(
    tick: int,
    max_count: int,
    x_start: int,
    x_end: int,
    y_top: int,
    plot_height: int,
) -> str:
    y = y_top + plot_height - (plot_height * tick / max(max_count, 1))
    return (
        f'<line class="y-axis-grid" x1="{x_start}" y1="{y:.1f}" x2="{x_end}" y2="{y:.1f}" '
        'stroke="#e5e7eb" stroke-dasharray="3 3" />'
        f'<text class="y-axis-label" x="{x_start - 10}" y="{y + 4:.1f}" '
        f'text-anchor="end" font-size="11" fill="#555">{tick}</text>'
    )


def select_axis_label_indexes(point_count: int, max_labels: int = 10) -> list[int]:
    if point_count <= 0:
        return []
    if point_count <= max_labels:
        return list(range(point_count))

    step = math.ceil((point_count - 1) / (max_labels - 1))
    indexes = list(range(0, point_count, step))
    if indexes[-1] != point_count - 1:
        indexes.append(point_count - 1)
    return indexes


def build_unmastered_sections(unmastered_by_pos: dict[str, list[WordRecord]]) -> str:
    if not unmastered_by_pos:
        return '<p class="empty">暂无未掌握单词。</p>'

    sections: list[str] = []
    for part_of_speech, records in unmastered_by_pos.items():
        rows = "\n".join(
            "<tr>"
            f"<td>{escape_text(record.word)}</td>"
            f"<td>{escape_text('；'.join(record.meanings))}</td>"
            f"<td>{escape_text(format_date(record.first_review_date))}</td>"
            f"<td>{escape_text(', '.join(str(row) for row in record.row_numbers))}</td>"
            "</tr>"
            for record in records
        )
        sections.append(
            f"""<div class="word-group">
  <h3>{escape_text(part_of_speech)}</h3>
  <table>
    <thead><tr><th>单词</th><th>释义</th><th>首次背诵日期</th><th>来源行号</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</div>"""
        )
    return "\n".join(sections)


def escape_text(value: object) -> str:
    return html.escape(str(value), quote=True)


def format_date(value: date | None) -> str:
    return value.isoformat() if value else "-"


def run(
    csv_path: str | Path,
    output_path: str | Path = "word_report.html",
    history_path: str | Path | None = DEFAULT_HISTORY_PATH,
) -> AnalysisResult:
    raw_records = load_words(csv_path)
    cleaned_records, warnings = clean_records(raw_records)
    if history_path is None:
        merged_records = merge_duplicate_words(cleaned_records)
    else:
        history_records = load_history(history_path)
        merged_records = merge_duplicate_words([*history_records, *cleaned_records])
        save_history(merged_records, history_path)

    result = analyze(merged_records)
    generate_html_report(result, output_path)
    print_summary(result, warnings, output_path, history_path)
    return result


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分析单词背诵 CSV 并生成 HTML 报告")
    parser.add_argument("csv_path", help="单词表 CSV 文件路径")
    parser.add_argument(
        "-o",
        "--output",
        default="word_report.html",
        help="HTML 报告输出路径，默认 word_report.html",
    )
    parser.add_argument(
        "--history",
        default=DEFAULT_HISTORY_PATH,
        help=f"历史记录 JSON 路径，默认 {DEFAULT_HISTORY_PATH}",
    )
    parser.add_argument(
        "--no-history",
        action="store_true",
        help="仅分析本次 CSV，不读取或更新历史记录",
    )
    return parser.parse_args(list(argv))


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        history_path = None if args.no_history else args.history
        run(args.csv_path, args.output, history_path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
