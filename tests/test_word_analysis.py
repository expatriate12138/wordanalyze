import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from word_analysis import (  # noqa: E402
    analyze,
    build_line_chart_svg,
    build_y_axis_ticks,
    clean_records,
    load_history,
    load_words,
    main,
    merge_duplicate_words,
    parse_mastered,
    parse_review_date,
    run,
    select_axis_label_indexes,
)


class WordAnalysisTest(unittest.TestCase):
    def test_parse_mastered_accepts_supported_values(self):
        for value in ["是", "yes", "Y", "1", "true", "掌握", "已掌握"]:
            self.assertIs(parse_mastered(value), True)

        for value in ["否", "no", "N", "0", "false", "未掌握", ""]:
            self.assertIs(parse_mastered(value), False)

        self.assertIsNone(parse_mastered("unknown"))

    def test_parse_review_date_accepts_dash_and_slash(self):
        self.assertEqual(parse_review_date("2024-09-01").isoformat(), "2024-09-01")
        self.assertEqual(parse_review_date("2024/09/06").isoformat(), "2024-09-06")
        self.assertEqual(parse_review_date("2024年09月06日").isoformat(), "2024-09-06")
        self.assertEqual(parse_review_date("2024年9月6日").isoformat(), "2024-09-06")
        self.assertIsNone(parse_review_date(""))
        self.assertIsNone(parse_review_date("2024.09.01"))

    def test_clean_merge_and_analyze_deduplicates_words(self):
        raw_records = [
            {
                "单词": "Access",
                "词性": "名词",
                "释义": "通道、机会",
                "背诵日期": "2024/09/06",
                "是否掌握": "是",
                "_row": "2",
            },
            {
                "单词": " access ",
                "词性": "动词",
                "释义": "访问",
                "背诵日期": "2024-09-07",
                "是否掌握": "0",
                "_row": "3",
            },
            {
                "单词": "abstract",
                "词性": "形容词",
                "释义": "抽象的",
                "背诵日期": "2024-09-05",
                "是否掌握": "no",
                "_row": "4",
            },
        ]

        cleaned, warnings = clean_records(raw_records)
        merged = merge_duplicate_words(cleaned)
        result = analyze(merged)

        self.assertEqual(warnings, [])
        self.assertEqual(result.total_count, 2)
        self.assertEqual(result.mastered_count, 1)
        self.assertEqual(result.unmastered_count, 1)
        self.assertEqual(result.pos_distribution, {"动词": 1, "名词": 1, "形容词": 1})

        access = next(record for record in merged if record.normalized_word == "access")
        self.assertEqual(access.word, "Access")
        self.assertEqual(access.parts_of_speech, ["名词", "动词"])
        self.assertEqual(access.meanings, ["通道、机会", "访问"])
        self.assertEqual(access.first_review_date.isoformat(), "2024-09-06")
        self.assertEqual([day.isoformat() for day in access.review_dates], ["2024-09-06", "2024-09-07"])
        self.assertIs(access.mastered, True)
        self.assertEqual(access.row_numbers, [2, 3])

    def test_run_generates_html_report_and_prints_summary(self):
        csv_content = "\n".join(
            [
                "单词,词性,释义,背诵日期,是否掌握",
                "abandon,动词,放弃、抛弃,2024-09-01,是",
                "abandon,名词,放弃,2024-09-01,yes",
                "ability,名词,能力、才能,2024-09-02,1",
                "able,形容词,能够的,2024-09-03,掌握",
                "absorb,动词,吸收、理解,,未掌握",
                "abstract,形容词,抽象的,2024-09-05,no",
                "abstract,动词,提取,2024-09-05,0",
                "access,名词,通道、机会,2024/09/06,是",
                "access,名词,访问,2024-09-06,掌握",
                "account,动词,解释、说明,2024-09-07,",
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "words.csv"
            report_path = Path(tmpdir) / "word_report.html"
            history_path = Path(tmpdir) / "word_history.json"
            csv_path.write_text(csv_content, encoding="utf-8")

            output = io.StringIO()
            with redirect_stdout(output):
                result = run(csv_path, report_path, history_path)

            self.assertEqual(result.total_count, 7)
            self.assertEqual(result.mastered_count, 4)
            self.assertEqual(result.unmastered_count, 3)
            self.assertTrue(report_path.exists())
            self.assertTrue(history_path.exists())
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("单词背诵分析报告", report)
            self.assertIn("absorb", report)
            self.assertIn("重点复习", report)
            self.assertIn("总背诵单词数：7", output.getvalue())
            self.assertIn("历史记录已更新", output.getvalue())

    def test_run_merges_previous_input_from_history(self):
        first_csv = "\n".join(
            [
                "单词,词性,释义,背诵日期,是否掌握",
                "ability,名词,能力,2024-09-01,是",
                "absorb,动词,吸收,2024-09-02,否",
            ]
        )
        second_csv = "\n".join(
            [
                "单词,词性,释义,背诵日期,是否掌握",
                "abstract,形容词,抽象的,2024-09-03,no",
                "absorb,动词,理解,2024-09-04,yes",
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            first_path = Path(tmpdir) / "first.csv"
            second_path = Path(tmpdir) / "second.csv"
            report_path = Path(tmpdir) / "report.html"
            history_path = Path(tmpdir) / "word_history.json"
            first_path.write_text(first_csv, encoding="utf-8")
            second_path.write_text(second_csv, encoding="utf-8")

            with redirect_stdout(io.StringIO()):
                first_result = run(first_path, report_path, history_path)
                second_result = run(second_path, report_path, history_path)

            self.assertEqual(first_result.total_count, 2)
            self.assertEqual(second_result.total_count, 3)
            self.assertEqual(second_result.mastered_count, 2)
            self.assertEqual(second_result.unmastered_count, 1)

            history_records = load_history(history_path)
            absorb = next(record for record in history_records if record.normalized_word == "absorb")
            self.assertEqual(absorb.meanings, ["吸收", "理解"])
            self.assertEqual([day.isoformat() for day in absorb.review_dates], ["2024-09-02", "2024-09-04"])
            self.assertIs(absorb.mastered, True)

    def test_load_words_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "bad.csv"
            csv_path.write_text("单词,词性\nhello,名词\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "缺少必要字段"):
                load_words(csv_path)

    def test_main_returns_error_for_missing_file(self):
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()):
            with patch("sys.stderr", stderr):
                code = main(["missing.csv"])

        self.assertEqual(code, 1)
        self.assertIn("文件不存在", stderr.getvalue())

    def test_line_chart_limits_dense_x_axis_labels(self):
        from datetime import date, timedelta

        daily_counts = {
            date(2024, 9, 1) + timedelta(days=index): (index % 6) + 1
            for index in range(35)
        }

        svg = build_line_chart_svg(daily_counts)
        indexes = select_axis_label_indexes(35)

        self.assertLessEqual(svg.count('class="x-axis-label"'), 10)
        self.assertGreaterEqual(svg.count('class="y-axis-label"'), 2)
        self.assertIn(">0</text>", svg)
        self.assertIn(">6</text>", svg)
        self.assertEqual(indexes[0], 0)
        self.assertEqual(indexes[-1], 34)
        self.assertIn("09-01", svg)
        self.assertIn("10-05", svg)

    def test_y_axis_ticks_include_zero_and_max_count(self):
        self.assertEqual(build_y_axis_ticks(0), [0])
        self.assertEqual(build_y_axis_ticks(4), [0, 1, 2, 3, 4])
        self.assertEqual(build_y_axis_ticks(12), [0, 3, 6, 9, 12])

    def test_generated_input_sets_run_end_to_end(self):
        data_dir = ROOT / "test_data"
        clean_path = data_dir / "clean_words_100.csv"
        self.assertTrue(clean_path.exists())
        self.assertEqual(len(load_words(clean_path)), 100)

        for set_index in range(1, 6):
            csv_path = data_dir / f"input_words_set_{set_index}.csv"
            self.assertTrue(csv_path.exists())
            self.assertEqual(len(load_words(csv_path)), 200)

            with tempfile.TemporaryDirectory() as tmpdir:
                report_path = Path(tmpdir) / f"report_{set_index}.html"
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "word_analysis.py"),
                        str(csv_path),
                        "-o",
                        str(report_path),
                        "--no-history",
                    ],
                    cwd=ROOT,
                    text=True,
                    capture_output=True,
                    check=False,
                )

                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(completed.stderr, "")
                self.assertTrue(report_path.exists())

                cleaned, _ = clean_records(load_words(csv_path))
                merged = merge_duplicate_words(cleaned)
                result = analyze(merged)
                merged_unmastered = [
                    record for record in merged if not record.mastered and len(record.meanings) > 1
                ]

                self.assertEqual(result.total_count, 100)
                self.assertEqual(result.mastered_count, 80)
                self.assertEqual(result.unmastered_count, 20)
                self.assertEqual(result.mastered_count + result.unmastered_count, result.total_count)
                self.assertEqual(len(result.pos_distribution), 4)
                self.assertEqual(len(result.daily_counts), 35)
                self.assertTrue(merged_unmastered)

                stdout = completed.stdout
                self.assertIn("总背诵单词数：100", stdout)
                self.assertIn("已掌握数：80", stdout)
                self.assertIn("未掌握数：20", stdout)
                self.assertIn("日均背诵量：2.86", stdout)
                self.assertIn(str(report_path), stdout)

                report = report_path.read_text(encoding="utf-8")
                sample = merged_unmastered[0]
                self.assertIn("单词背诵分析报告", report)
                self.assertIn("背诵进度折线图", report)
                self.assertIn("未掌握单词清单", report)
                self.assertIn("09-03", report)
                self.assertIn(sample.word.strip(), report)
                for meaning in sample.meanings:
                    self.assertIn(meaning, report)


if __name__ == "__main__":
    unittest.main()
