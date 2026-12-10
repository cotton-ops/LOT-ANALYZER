"""LOT-ANALYZER 자동 오류 검사 & 무결성 검증 스위트 (로컬 & GitHub Actions 공용)."""

from __future__ import annotations

import csv
import json
import py_compile
import re
import unittest
from itertools import combinations
from pathlib import Path

import build_dashboard as bd
import update_lotto as ul

BASE_DIR = Path(__file__).resolve().parent


SAMPLE_NAVER_HTML = """
<div class="sc_new cs_lotto _lotto">
  <div class="select_tab">
    <a class="text _select_trigger _text">1254회차 (2026.12.12.)</a>
  </div>
  <div class="win_area type_lotto _panel">
    <div class="win_number_box">
      <div class="win_ball">
        <div class="winning_number">
          <span class="ball type1">3</span>
          <span class="ball type2">11</span>
          <span class="ball type2">19</span>
          <span class="ball type3">27</span>
          <span class="ball type4">35</span>
          <span class="ball type5">44</span>
        </div>
        <div class="bonus_number">
          <span class="ball type3">22</span>
        </div>
      </div>
      <p class="win_text">1등 당첨금 <strong class="emphasis">2,100,000,000</strong>원 (당첨게임 수 12개)</p>
    </div>
  </div>
  <div class="win_table_box">
    <table><tbody>
      <tr class="first_line"><th rowspan="4">1등</th><td class="sub_title">총 당첨금</td><td>25,200,000,000원</td></tr>
      <tr><td class="sub_title">당첨게임 수</td><td>12개</td></tr>
      <tr class="emphasis"><td class="sub_title">1개당 당첨금</td><td>2,100,000,000원</td></tr>
      <tr class="type_apply"><td class="sub_title">자동/수동/당첨여부</td><td>자동 7개, 수동 4개, 반자동 1개</td></tr>
      <tr class="first_line"><th rowspan="3">2등</th><td class="sub_title">총 당첨금</td><td>4,200,000,000원</td></tr>
      <tr><td class="sub_title">당첨게임 수</td><td>80개</td></tr>
      <tr class="emphasis"><td class="sub_title">1개당 당첨금</td><td>52,500,000원</td></tr>
      <tr class="first_line"><th rowspan="3">3등</th><td class="sub_title">총 당첨금</td><td>4,200,000,000원</td></tr>
      <tr><td class="sub_title">당첨게임 수</td><td>3,000개</td></tr>
      <tr class="emphasis"><td class="sub_title">1개당 당첨금</td><td>1,400,000원</td></tr>
      <tr class="first_line"><th rowspan="3">4등</th><td class="sub_title">총 당첨금</td><td>7,500,000,000원</td></tr>
      <tr><td class="sub_title">당첨게임 수</td><td>150,000개</td></tr>
      <tr class="emphasis"><td class="sub_title">1개당 당첨금</td><td>50,000원</td></tr>
      <tr class="first_line"><th rowspan="3">5등</th><td class="sub_title">총 당첨금</td><td>13,000,000,000원</td></tr>
      <tr><td class="sub_title">당첨게임 수</td><td>2,600,000개</td></tr>
      <tr class="emphasis"><td class="sub_title">1개당 당첨금</td><td>5,000원</td></tr>
    </tbody></table>
  </div>
</div>
"""


class TestLottoAnalyzer(unittest.TestCase):
    def test_python_syntax_and_no_hardcoded_windows_paths(self):
        for fname in ("update_lotto.py", "build_dashboard.py", "analyze_lotto.py", "test_lotto.py"):
            fpath = BASE_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing {fname}")
            py_compile.compile(str(fpath), doraise=True)
            if fname != "test_lotto.py":
                src = fpath.read_text(encoding="utf-8")
                self.assertNotIn("C:\\Users\\", src, f"Hardcoded Windows path found in {fname}")

    def test_naver_html_parser(self):
        rec = ul.parse_naver_lotto_html(SAMPLE_NAVER_HTML)
        self.assertEqual(rec["draw"], 1254)
        self.assertEqual(rec["date"], "20261212")
        self.assertEqual(rec["main"], [3, 11, 19, 27, 35, 44])
        self.assertEqual(rec["bonus"], 22)
        self.assertEqual(rec["r1_winners"], 12)
        self.assertEqual(rec["r1_prize"], 2100000000)
        self.assertEqual(rec["r1_total"], 25200000000)
        self.assertEqual(rec["win_auto"], 7)
        self.assertEqual(rec["win_manual"], 4)
        self.assertEqual(rec["win_semi"], 1)
        self.assertEqual(rec["r2_winners"], 80)
        self.assertEqual(rec["r3_winners"], 3000)
        self.assertEqual(rec["r4_winners"], 150000)
        self.assertEqual(rec["r5_winners"], 2600000)
        self.assertEqual(rec["total_sales"], 108200000000)

        with self.assertRaises(ValueError):
            ul.parse_naver_lotto_html("<html><body>no lotto widget</body></html>")

    def test_data_files_integrity_and_sync(self):
        prize_rows = json.loads((BASE_DIR / "prize_history.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(prize_rows), 1253)

        # Check contiguous draws 1..N and valid ball ranges
        for idx, r in enumerate(prize_rows, 1):
            self.assertEqual(r["draw"], idx, f"Gap/order error at draw {idx}")
            main = r["main"]
            bonus = r["bonus"]
            self.assertEqual(len(main), 6)
            self.assertEqual(main, sorted(set(main)))
            self.assertTrue(all(1 <= x <= 45 for x in main))
            self.assertTrue(1 <= bonus <= 45 and bonus not in main)

        # Verify data1.txt matches prize_history.json exactly
        txt_rows = bd.load_data(BASE_DIR / "data1.txt")
        self.assertEqual(len(txt_rows), len(prize_rows))
        self.assertEqual(txt_rows[-1]["draw"], prize_rows[-1]["draw"])
        self.assertEqual(txt_rows[-1]["main"], prize_rows[-1]["main"])
        self.assertEqual(txt_rows[-1]["bonus"], prize_rows[-1]["bonus"])

        # Verify data.csv row count (header + N draws)
        with (BASE_DIR / "data.csv").open("r", encoding="utf-8-sig", newline="") as f:
            csv_rows = [r for r in csv.reader(f) if r]
        self.assertEqual(len(csv_rows), len(prize_rows) + 1)

    def test_weekly_10_games_constraints(self):
        w_json = BASE_DIR / "weekly_10games.json"
        w_txt = BASE_DIR / "weekly_10games.txt"
        self.assertTrue(w_json.exists(), "weekly_10games.json missing")
        self.assertTrue(w_txt.exists(), "weekly_10games.txt missing")

        doc = json.loads(w_json.read_text(encoding="utf-8"))
        games = doc["games"]
        self.assertEqual(len(games), 10, "Weekly output must be strictly 10 games")

        sets = []
        triples = set()
        for idx, g in enumerate(games, 1):
            self.assertEqual(g["game_no"], idx)
            m = g["main"]
            self.assertEqual(len(m), 6)
            self.assertEqual(m, sorted(set(m)))
            self.assertTrue(all(1 <= x <= 45 for x in m))
            self.assertTrue(1 <= g["bonus"] <= 45 and g["bonus"] not in m)
            self.assertGreater(g["ev_score"], 5.0)
            self.assertGreater(g["est_prize_eok"], 10.0)
            sets.append(set(m))
            triples.update(combinations(m, 3))

        # Max pairwise overlap <= 2 guarantees 200/200 unique triples
        for i in range(10):
            for j in range(i + 1, 10):
                self.assertLessEqual(len(sets[i] & sets[j]), 2, f"Overlap > 2 between game {i+1} and {j+1}")
        self.assertEqual(len(triples), 200)
        self.assertGreaterEqual(len(set().union(*sets)), 40)

    def test_dashboard_html_and_data_js_integrity(self):
        js_raw = (BASE_DIR / "lotto_data.js").read_text(encoding="utf-8")
        self.assertTrue(js_raw.startswith("window.LOTTO_DATA = "))
        payload = json.loads(js_raw[js_raw.index("{") : js_raw.rindex("}") + 1])

        ev_m = payload["pro"]["ev_model"]
        self.assertEqual(ev_m["version"], 2)
        self.assertEqual(len(ev_m["keys"]), 67)
        self.assertEqual(len(ev_m["weights"]), 67)
        self.assertEqual(len(payload["pro"]["pro_portfolio"]), 10)
        self.assertGreater(payload["pro"]["validation"]["oos_r2"], 0.30)

        html = (BASE_DIR / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("__TITLE_RANGE__", html)
        self.assertNotIn(r"C:\Users\K-Park", html)

        ids_defined = set(re.findall(r'id="([^"]+)"', html))
        ids_used = set(re.findall(r'getElementById\("([^"]+)"\)', html))
        missing_ids = sorted(ids_used - ids_defined)
        self.assertEqual(missing_ids, [], f"Missing DOM IDs in index.html: {missing_ids}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
