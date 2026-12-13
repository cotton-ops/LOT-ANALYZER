"""LOT-ANALYZER 자동 오류 검사 & 무결성 검증 스위트 (로컬 & GitHub Actions 공용)."""

from __future__ import annotations

import csv
import json
import py_compile
import re
import tempfile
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
        pairs = set()
        triples = set()
        ball_counts = {}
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
            pairs.update(combinations(m, 2))
            triples.update(combinations(m, 3))
            for n in m:
                ball_counts[n] = ball_counts.get(n, 0) + 1

        # Petersen Graph topology guarantees:
        # - 45/45 unique numbers (30 x 1회 + 15 x 2회, max_ball_freq == 2)
        # - 150/150 unique pairs & 200/200 unique triples
        # - max pairwise overlap <= 1 (30 disjoint pairs + 15 single-overlap pairs)
        ov_counts = {0: 0, 1: 0}
        for i in range(10):
            for j in range(i + 1, 10):
                ov = len(sets[i] & sets[j])
                self.assertLessEqual(ov, 1, f"Overlap > 1 between game {i+1} and {j+1}")
                ov_counts[ov] += 1
        self.assertEqual(ov_counts, {0: 30, 1: 15})
        self.assertEqual(len(ball_counts), 45)
        self.assertEqual(max(ball_counts.values()), 2)
        self.assertEqual(sum(1 for c in ball_counts.values() if c == 1), 30)
        self.assertEqual(sum(1 for c in ball_counts.values() if c == 2), 15)
        self.assertEqual(len(pairs), 150)
        self.assertEqual(len(triples), 200)

        # Guarantee: NONE of the recommended 10 games have ever won before (no 6-match or 5-match with any historical draw)
        prize_rows = json.loads((BASE_DIR / "prize_history.json").read_text(encoding="utf-8"))
        hist_sets = [set(r["main"]) for r in prize_rows]
        self.assertTrue(doc.get("never_won_before_all", False))
        for idx, gset in enumerate(sets, 1):
            max_hist_ov = max(len(gset & hs) for hs in hist_sets)
            self.assertLess(max_hist_ov, 6, f"Game {idx} duplicates a past 1st-prize winning draw!")
            self.assertLessEqual(max_hist_ov, 4, f"Game {idx} shares >=5 numbers with a past winning draw!")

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
        self.assertIn("weekly_check", payload)
        self.assertIn("cumulative", payload["weekly_check"])
        self.assertIn("graded_history", payload["weekly_check"])
        self.assertIn("cross_draw", payload["weekly_check"])

        html = (BASE_DIR / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("__TITLE_RANGE__", html)
        self.assertNotIn(r"C:\Users\K-Park", html)

        ids_defined = set(re.findall(r'id="([^"]+)"', html))
        ids_used = set(re.findall(r'getElementById\("([^"]+)"\)', html))
        missing_ids = sorted(ids_used - ids_defined)
        self.assertEqual(missing_ids, [], f"Missing DOM IDs in index.html: {missing_ids}")

    def test_weekly_10games_win_check_and_reporting(self):
        orig_doc = json.loads((BASE_DIR / "weekly_10games.json").read_text(encoding="utf-8"))
        target_draw = int(orig_doc["target_draw"])
        g1_main = orig_doc["games"][0]["main"]
        g2_main = orig_doc["games"][1]["main"]

        # Scenario A: Game 1 hits 5 + bonus (2nd prize), and at least 1 winner exists
        other_num = next(n for n in range(1, 46) if n not in g1_main)
        win_main = sorted(g1_main[:5] + [other_num])
        win_bonus = g1_main[5]
        fake_draw_win = {
            "draw": target_draw,
            "date": "20261212",
            "main": win_main,
            "bonus": win_bonus,
            "r1_prize": 2500000000,
            "r2_prize": 60000000,
            "r3_prize": 1500000,
            "r1_winners": 10,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_json = Path(tmpdir) / "weekly_10games.json"
            tmp_json.write_text(json.dumps(orig_doc, ensure_ascii=False), encoding="utf-8")

            res = ul.check_weekly_10games_wins([fake_draw_win], weekly_json_path=tmp_json, save=True)
            self.assertIsNotNone(res)
            self.assertIn(target_draw, res["newly_graded"])
            entry = res["archive"][str(target_draw)]
            self.assertEqual(entry["status"], "graded")
            self.assertTrue(entry["has_winner"])
            self.assertGreaterEqual(entry["win_count"], 1)
            self.assertEqual(entry["best_rank"], 2)
            self.assertGreaterEqual(entry["total_prize"], 60000000)
            self.assertEqual(entry["graded"][0]["rank"], 2)
            self.assertTrue(entry["graded"][0]["bonus_hit"])

            console_txt = ul.format_win_check_console(entry)
            self.assertIn("당첨 포함!", console_txt)
            self.assertIn("2등 당첨!", console_txt)

            saved_doc = json.loads(tmp_json.read_text(encoding="utf-8"))
            saved_doc["based_on_last_draw"] = target_draw
            tmp_json.write_text(json.dumps(saved_doc, ensure_ascii=False), encoding="utf-8")

            md = ul.format_win_check_markdown(saved_doc, draws=[fake_draw_win])
            self.assertIn("당첨 포함!", md)
            self.assertIn("★ 2등", md)
            tag = ul.get_commit_win_tag(tmp_json)
            self.assertIn("당첨포함", tag)

            # Scenario B: Zero winners across all 10 games (find 6 numbers overlapping <= 2 with every game)
            game_sets = [set(g["main"]) for g in orig_doc["games"]]
            miss_main = None
            for cand in combinations(range(1, 46), 6):
                cset = set(cand)
                if all(len(cset & gs) <= 2 for gs in game_sets):
                    miss_main = list(cand)
                    break
            self.assertIsNotNone(miss_main, "Expected at least one <=2 overlap 6-number draw")
            miss_bonus = next(n for n in range(1, 46) if n not in miss_main)
            fake_draw_miss = {
                "draw": target_draw,
                "date": "20261212",
                "main": miss_main,
                "bonus": miss_bonus,
                "r1_prize": 2000000000,
                "r2_prize": 50000000,
                "r3_prize": 1500000,
            }
            tmp_json2 = Path(tmpdir) / "weekly_10games_miss.json"
            tmp_json2.write_text(json.dumps(orig_doc, ensure_ascii=False), encoding="utf-8")
            res2 = ul.check_weekly_10games_wins([fake_draw_miss], weekly_json_path=tmp_json2, save=True)
            entry2 = res2["archive"][str(target_draw)]
            self.assertFalse(entry2["has_winner"])
            self.assertEqual(entry2["win_count"], 0)
            self.assertEqual(entry2["best_rank"], 0)
            self.assertEqual(entry2["total_prize"], 0)
            self.assertIn("낙첨", ul.format_win_check_console(entry2))

            saved_doc2 = json.loads(tmp_json2.read_text(encoding="utf-8"))
            saved_doc2["based_on_last_draw"] = target_draw
            tmp_json2.write_text(json.dumps(saved_doc2, ensure_ascii=False), encoding="utf-8")
            self.assertIn("낙첨", ul.get_commit_win_tag(tmp_json2))
            self.assertEqual(len(g2_main), 6)

    def test_cross_draw_delayed_hit_tracking(self):
        orig_doc = json.loads((BASE_DIR / "weekly_10games.json").read_text(encoding="utf-8"))
        target_draw = int(orig_doc["target_draw"])
        prev_draw = target_draw - 1
        self.assertIn(str(prev_draw), orig_doc.get("archive", {}), "Expected prior draw in archive")

        # Pick 4 numbers from prev_draw's Game 1 so when target_draw arrives, prev_draw hits a delayed 4th prize!
        prev_g1 = orig_doc["archive"][str(prev_draw)]["games"][0]["main"]
        fillers = [n for n in range(1, 46) if n not in prev_g1][:2]
        delayed_actual_main = sorted(prev_g1[:4] + fillers)
        delayed_bonus = next(n for n in range(1, 46) if n not in delayed_actual_main)

        fake_draws = [
            {
                "draw": prev_draw,
                "date": "20261212",
                "main": [24, 33, 36, 39, 41, 43],
                "bonus": 23,
                "r1_prize": 1465062394,
                "r2_prize": 65993802,
                "r3_prize": 1596973,
            },
            {
                "draw": target_draw,
                "date": "20261219",
                "main": delayed_actual_main,
                "bonus": delayed_bonus,
                "r1_prize": 2200000000,
                "r2_prize": 55000000,
                "r3_prize": 1500000,
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_json = Path(tmpdir) / "weekly_10games.json"
            tmp_json.write_text(json.dumps(orig_doc, ensure_ascii=False), encoding="utf-8")

            res = ul.check_weekly_10games_wins(fake_draws, weekly_json_path=tmp_json, save=True)
            cd = res["summary"]["cross_draw"]
            self.assertIsNotNone(cd)
            self.assertEqual(cd["last_draw"], target_draw)
            self.assertGreaterEqual(cd["prior_sets_checked"], 1)
            self.assertTrue(cd["latest_draw_has_delayed_win"])
            self.assertGreaterEqual(cd["latest_draw_delayed_win_count"], 1)
            self.assertGreaterEqual(cd["latest_draw_delayed_prize"], 50000)
            self.assertTrue(any(w["rec_draw"] == prev_draw and w["actual_draw"] == target_draw and w["lag"] == 1 for w in cd["all_delayed_wins"]))

            console_cd = ul.format_cross_draw_console(cd)
            self.assertIn("지연 당첨 포함!", console_cd)
            self.assertIn(f"제 {prev_draw:,}회 추천 (+1회 뒤)", console_cd)

            saved = json.loads(tmp_json.read_text(encoding="utf-8"))
            saved["based_on_last_draw"] = target_draw
            tmp_json.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
            md = ul.format_win_check_markdown(saved, draws=fake_draws)
            self.assertIn("과거 추천 번호 지연 적중 확인", md)
            self.assertIn("지연 적중!", md)
            self.assertIn("+지연적중", ul.get_commit_win_tag(tmp_json))


if __name__ == "__main__":
    unittest.main(verbosity=2)
