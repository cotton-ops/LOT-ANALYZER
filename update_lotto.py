"""매주 토요일 22:00 KST 네이버(Naver) 검색에서 로또 6/45 최신 당첨번호·1~5등 당첨금·당첨자 수를 조회해
prize_history.json / data1.txt / data.csv 를 자동 동기화하고
추천 10게임 당첨 포함 여부 자동 확인 및 고도화 EV v2 주간 10게임·대시보드를 재빌드합니다."""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PRIZE_JSON_PATH = BASE_DIR / "prize_history.json"
DATA_TXT_PATH = BASE_DIR / "data1.txt"
DATA_CSV_PATH = BASE_DIR / "data.csv"
WEEKLY_JSON_PATH = BASE_DIR / "weekly_10games.json"
BUILD_SCRIPT = BASE_DIR / "build_dashboard.py"

NAVER_DESKTOP_URL = "https://search.naver.com/search.naver?where=nexearch&query="
NAVER_MOBILE_URL = "https://m.search.naver.com/search.naver?query="
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
    "Referer": "https://www.naver.com/",
}


def _to_int(text: str) -> int:
    digits = re.sub(r"[^0-9]", "", text or "")
    return int(digits) if digits else 0


def fetch_naver_html(query: str, timeout: int = 20) -> str:
    """네이버 검색 HTML을 조회합니다 (데스크톱 우선, 실패 시 모바일 폴백)."""
    encoded = urllib.parse.quote(query)
    last_err: Exception | None = None
    for base_url in (NAVER_DESKTOP_URL, NAVER_MOBILE_URL):
        url = base_url + encoded
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=HTTP_HEADERS)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    html = resp.read().decode("utf-8", errors="ignore")
                if "cs_lotto" in html and "winning_number" in html:
                    return html
            except Exception as exc:
                last_err = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"네이버 로또 검색 실패 (query={query!r}): {last_err}")


def parse_naver_lotto_html(html: str) -> dict:
    """네이버 cs_lotto 위젯 HTML에서 회차·추첨일·당첨번호·1~5등 당첨금/게임수·자동/수동을 추출합니다."""
    start_idx = html.find("cs_lotto")
    if start_idx == -1:
        raise ValueError("네이버 HTML에서 cs_lotto 위젯을 찾을 수 없습니다.")
    section = html[start_idx:]

    # 1) 회차 및 추첨일: 예) "1253회차 (2026.12.05.)"
    m_head = re.search(
        r"(\d{1,5})\s*회차\s*\(\s*(\d{4})\.(\d{2})\.(\d{2})\.?\s*\)",
        section,
    )
    if not m_head:
        raise ValueError("네이버 HTML에서 회차/추첨일 정보를 파싱하지 못했습니다.")
    draw_no = int(m_head.group(1))
    draw_date = f"{m_head.group(2)}{m_head.group(3)}{m_head.group(4)}"

    # 2) 메인 당첨번호 6개 + 보너스 번호 1개
    m_win = re.search(r'<div class="winning_number">(.*?)</div>', section, re.S)
    m_bon = re.search(r'<div class="bonus_number">(.*?)</div>', section, re.S)
    if not m_win or not m_bon:
        raise ValueError(f"#{draw_no} 당첨번호/보너스 영역을 찾을 수 없습니다.")

    main_nums = sorted(int(x) for x in re.findall(r'<span class="ball[^"]*">\s*(\d{1,2})\s*</span>', m_win.group(1)))
    bon_nums = [int(x) for x in re.findall(r'<span class="ball[^"]*">\s*(\d{1,2})\s*</span>', m_bon.group(1))]
    if len(main_nums) != 6 or len(set(main_nums)) != 6 or not all(1 <= x <= 45 for x in main_nums):
        raise ValueError(f"#{draw_no} 메인 번호 검증 실패: {main_nums}")
    if len(bon_nums) != 1 or not (1 <= bon_nums[0] <= 45) or bon_nums[0] in main_nums:
        raise ValueError(f"#{draw_no} 보너스 번호 검증 실패: {bon_nums}")
    bonus = bon_nums[0]

    # 3) 1~5등 상세 표 파싱 (win_table_box)
    rank_data: dict[int, dict[str, int]] = {
        r: {"total": 0, "winners": 0, "prize": 0} for r in range(1, 6)
    }
    win_auto = win_manual = win_semi = 0

    m_tbl = re.search(r'<div class="win_table_box">.*?<tbody>(.*?)</tbody>', section, re.S)
    if m_tbl:
        tbody = m_tbl.group(1)
        cur_rank = 0
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", tbody, re.S):
            m_th = re.search(r"<th[^>]*>\s*([1-5])등\s*</th>", tr)
            if m_th:
                cur_rank = int(m_th.group(1))
            if cur_rank not in rank_data:
                continue
            tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
            if len(tds) >= 2:
                label = re.sub(r"<[^>]+>", "", tds[0]).strip()
                val_txt = re.sub(r"<[^>]+>", "", tds[1]).strip()
                if "총 당첨금" in label:
                    rank_data[cur_rank]["total"] = _to_int(val_txt)
                elif "당첨게임 수" in label:
                    rank_data[cur_rank]["winners"] = _to_int(val_txt)
                elif "1개당 당첨금" in label:
                    rank_data[cur_rank]["prize"] = _to_int(val_txt)
                elif "자동" in label and cur_rank == 1:
                    m_a = re.search(r"(?<![반])자동\s*([\d,]+)", val_txt)
                    m_m = re.search(r"수동\s*([\d,]+)", val_txt)
                    m_s = re.search(r"반자동\s*([\d,]+)", val_txt)
                    win_auto = _to_int(m_a.group(1)) if m_a else 0
                    win_manual = _to_int(m_m.group(1)) if m_m else 0
                    win_semi = _to_int(m_s.group(1)) if m_s else 0

    # Fallback: 상단 요약 문구("1등 당첨금 1,681,434,985원 (당첨게임 수 16개)") 보완
    if rank_data[1]["prize"] == 0 or rank_data[1]["winners"] == 0:
        m_txt = re.search(
            r'class="win_text".*?1등 당첨금.*?([\d,]+)\s*</strong>\s*원.*?\(당첨게임 수\s*([\d,]+)\s*개\)',
            section,
            re.S,
        )
        if m_txt:
            rank_data[1]["prize"] = rank_data[1]["prize"] or _to_int(m_txt.group(1))
            rank_data[1]["winners"] = rank_data[1]["winners"] or _to_int(m_txt.group(2))
            if rank_data[1]["total"] == 0:
                rank_data[1]["total"] = rank_data[1]["prize"] * rank_data[1]["winners"]

    # 로또 6/45 규정상 총 당첨금 합계(1~5등) = 총 판매액의 50% -> 1,000원 단위 반올림 시 99.9999% 일치
    sum_all_prizes = sum(rank_data[r]["total"] for r in range(1, 6))
    total_sales = int(round(sum_all_prizes * 2, -3)) if sum_all_prizes > 0 else 0

    return {
        "draw": draw_no,
        "date": draw_date,
        "main": main_nums,
        "bonus": bonus,
        "r1_winners": rank_data[1]["winners"],
        "r1_prize": rank_data[1]["prize"],
        "r1_total": rank_data[1]["total"],
        "r2_winners": rank_data[2]["winners"],
        "r2_prize": rank_data[2]["prize"],
        "r3_winners": rank_data[3]["winners"],
        "r3_prize": rank_data[3]["prize"],
        "r4_winners": rank_data[4]["winners"],
        "r5_winners": rank_data[5]["winners"],
        "total_sales": total_sales,
        "win_auto": win_auto,
        "win_manual": win_manual,
        "win_semi": win_semi,
    }


def fetch_naver_latest() -> dict:
    html = fetch_naver_html("로또 당첨번호")
    return parse_naver_lotto_html(html)


def fetch_naver_draw(draw_no: int) -> dict:
    html = fetch_naver_html(f"로또 {draw_no}회 당첨번호")
    rec = parse_naver_lotto_html(html)
    if rec["draw"] != draw_no:
        raise ValueError(f"요청 회차(#{draw_no})와 네이버 응답 회차(#{rec['draw']})가 불일치합니다.")
    return rec


def load_existing_draws() -> list[dict]:
    if PRIZE_JSON_PATH.exists():
        draws = json.loads(PRIZE_JSON_PATH.read_text(encoding="utf-8"))
        draws.sort(key=lambda x: x["draw"])
        return draws
    # Fallback: data1.txt에서 최소 구조 복원
    draws = []
    if DATA_TXT_PATH.exists():
        with DATA_TXT_PATH.open("r", encoding="utf-8-sig", newline="") as f:
            for raw in csv.reader(f):
                if not raw:
                    continue
                dno = int(raw[0].replace(",", "").strip())
                nums = [int(x.strip()) for x in raw[1:8]]
                draws.append({
                    "draw": dno,
                    "date": "",
                    "main": sorted(nums[:6]),
                    "bonus": nums[6],
                    "r1_winners": 0, "r1_prize": 0, "r1_total": 0,
                    "r2_winners": 0, "r2_prize": 0,
                    "r3_winners": 0, "r3_prize": 0,
                    "r4_winners": 0, "r5_winners": 0,
                    "total_sales": 0, "win_auto": 0, "win_manual": 0, "win_semi": 0,
                })
        draws.sort(key=lambda x: x["draw"])
    return draws


def sync_files(draws: list[dict]) -> None:
    draws = sorted(draws, key=lambda x: x["draw"])
    PRIZE_JSON_PATH.write_text(
        json.dumps(draws, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    lines_desc = []
    for r in reversed(draws):
        draw_str = f'"{r["draw"]:,}"' if r["draw"] >= 1000 else str(r["draw"])
        nums = ",".join(str(x) for x in r["main"])
        lines_desc.append(f'{draw_str},{nums},{r["bonus"]}')

    txt_content = "\r\n".join(lines_desc) + "\r\n"
    DATA_TXT_PATH.write_bytes(b"\xef\xbb\xbf" + txt_content.encode("utf-8"))

    csv_content = "회차,당첨번호,,,,,,보너스\r\n" + txt_content
    DATA_CSV_PATH.write_bytes(b"\xef\xbb\xbf" + csv_content.encode("utf-8"))


def check_weekly_10games_wins(
    draws: list[dict],
    weekly_json_path: Path = WEEKLY_JSON_PATH,
    save: bool = True,
) -> dict | None:
    """저장된 추천 10게임(weekly_10games.json)이 실제 당첨번호에 포함되었는지 자동 확인합니다."""
    if not weekly_json_path.exists() or not draws:
        return None

    import build_dashboard as bd

    doc = json.loads(weekly_json_path.read_text(encoding="utf-8"))
    archive = doc.get("archive", {})
    prev_td = str(doc.get("target_draw", ""))
    if prev_td and prev_td not in archive and doc.get("games"):
        archive[prev_td] = {
            "target_draw": int(prev_td),
            "generated_at": doc.get("generated_at", ""),
            "games": doc["games"],
        }

    prize_by_draw = {r["draw"]: r for r in draws}
    last_draw = max(prize_by_draw.keys())
    target_draw = int(doc.get("target_draw", last_draw + 1))

    newly_graded = bd.grade_weekly_archive(archive, prize_by_draw)
    trimmed_archive = dict(sorted(archive.items(), key=lambda kv: int(kv[0]), reverse=True)[:52])
    summary = bd.summarize_weekly_check(trimmed_archive, target_draw, last_draw, prize_by_draw=prize_by_draw)

    if save and (newly_graded or doc.get("cross_draw_check") != summary["cross_draw"]):
        doc["archive"] = trimmed_archive
        doc["latest_check"] = summary["latest_graded"]
        doc["cumulative"] = summary["cumulative"]
        doc["cross_draw_check"] = summary["cross_draw"]
        weekly_json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "summary": summary,
        "newly_graded": newly_graded,
        "archive": trimmed_archive,
        "doc": doc,
    }


def format_win_check_console(entry: dict) -> str:
    """단일 회차 추천 10게임 당첨 확인 결과를 터미널 출력 문자열로 포맷합니다."""
    act = entry["actual"]
    act_str = "  ".join(f"{n:02d}" for n in act["main"])
    date_raw = act.get("date", "")
    date_fmt = f"{date_raw[:4]}-{date_raw[4:6]}-{date_raw[6:8]}" if len(date_raw) == 8 else date_raw
    verdict = (
        f"당첨 포함! ({entry['win_count']}게임 당첨 · 최고 {entry['best_rank']}등 · "
        f"총 {entry['total_prize']:,}원 · ROI {entry['roi_pct']}%)"
        if entry["has_winner"]
        else f"낙첨 (0게임 당첨 · 최고 {entry['best_hit']}개 일치)"
    )
    lines = [
        "============================================================",
        f"  [당첨 자동 확인] 제 {entry['target_draw']:,}회 추천 10게임 결과",
        f"  실제 당첨번호: [ {act_str} ]  +B:{act['bonus']:02d} ({date_fmt})",
        f"  당첨 포함 여부: {verdict}",
        "============================================================",
    ]
    for g in entry["graded"]:
        nums_str = "  ".join(f"{n:02d}" for n in g["main"])
        hits_str = ",".join(f"{n:02d}" for n in g["hits"]) if g["hits"] else "-"
        b_tag = "+B" if g["bonus_hit"] else ""
        res_tag = f"★ {g['rank']}등 당첨! ({g['prize']:,}원)" if g["rank"] > 0 else "낙첨"
        lines.append(
            f"  게임 {g['game_no']:02d}: [ {nums_str} ] -> {g['hit_cnt']}개{b_tag} ({hits_str}) | {res_tag}"
        )
    lines.append("============================================================")
    return "\n".join(lines)


def format_cross_draw_console(cd: dict | None) -> str:
    """과거 추천 10게임의 지연/교차 적중 결과를 터미널 출력 문자열로 포맷합니다."""
    if not cd:
        return ""
    latest_delay = cd.get("latest_draw_delayed") or []
    last_draw = int(cd.get("last_draw", 0))
    if not latest_delay:
        return (
            f"[과거 추천 지연 적중] 제 {last_draw:,}회 이전 비교 대상 아카이브 없음 "
            f"(다음 제 {last_draw + 1:,}회부터 이전 회차 추천 번호 교차 확인 시작)"
        )
    verdict = (
        f"🔥 지연 당첨 포함! ({cd['latest_draw_delayed_win_count']}게임 · "
        f"최고 {cd['latest_draw_delayed_best_rank']}등 · 총 {cd['latest_draw_delayed_prize']:,}원)"
        if cd.get("latest_draw_has_delayed_win")
        else f"지연 당첨 없음 (최고 {cd.get('latest_draw_delayed_best_hit', 0)}개 일치)"
    )
    lines = [
        "============================================================",
        f"  [과거 추천 지연 적중] 제 {last_draw:,}회 vs 이전 추천 {len(latest_delay)}개 회차 ({len(latest_delay) * 10}게임)",
        f"  확인 결과: {verdict}",
        "============================================================",
    ]
    for x in latest_delay:
        if x["has_winner"]:
            ws = ", ".join(
                f"게임{w['game_no']:02d}({w['rank']}등·{w['hit_cnt']}개{'+B' if w['bonus_hit'] else ''}·{w['prize']:,}원)"
                for w in x["winning_games"]
            )
            lines.append(f"  제 {x['rec_draw']:,}회 추천 (+{x['lag']}회 뒤): ★ {ws}")
        else:
            lines.append(f"  제 {x['rec_draw']:,}회 추천 (+{x['lag']}회 뒤): 낙첨 (최고 {x['best_hit']}개 일치)")
    lines.append("============================================================")
    return "\n".join(lines)


def print_win_check_report(check_res: dict | None) -> None:
    if not check_res:
        print("[당첨 확인] 저장된 weekly_10games.json 이력이 없습니다.")
        return

    summary = check_res["summary"]
    newly_graded = check_res["newly_graded"]
    archive = check_res["archive"]

    if newly_graded:
        for d in newly_graded:
            print(format_win_check_console(archive[str(d)]))
    elif summary.get("latest_draw_checked"):
        print(format_win_check_console(summary["latest_draw_checked"]))
    elif summary.get("latest_graded"):
        print(format_win_check_console(summary["latest_graded"]))
    elif summary.get("pending"):
        p = summary["pending"]
        print(
            f"[당첨 확인] 제 {p['target_draw']:,}회 추천 {p['game_count']}게임 저장 완료 "
            f"(발급: {p['generated_at']}) — 추첨 후 자동 갱신 시 당첨 포함 여부를 자동 채점합니다."
        )
    else:
        print(f"[당첨 확인] 제 {summary['last_draw']:,}회에 대한 사전 추천 아카이브가 없습니다.")

    cd_txt = format_cross_draw_console(summary.get("cross_draw"))
    if cd_txt:
        print(cd_txt)


def format_win_check_markdown(
    weekly_doc: dict,
    draws: list[dict] | None = None,
) -> str:
    """GitHub Actions Step Summary용 마크다운 리포트를 생성합니다."""
    last_draw = int(weekly_doc.get("based_on_last_draw", 0))
    target_draw = int(weekly_doc.get("target_draw", last_draw + 1))
    latest_chk = weekly_doc.get("latest_check")
    cum = weekly_doc.get("cumulative") or {}
    lines = [
        f"## 🎱 LOT-ANALYZER 자동 갱신 & 당첨 확인 리포트 (기준: 제 {last_draw:,}회)",
        "",
    ]

    if draws:
        by_d = {r["draw"]: r for r in draws}
        act_latest = by_d.get(last_draw)
        if act_latest:
            nums = " ".join(f"`{n:02d}`" for n in act_latest["main"])
            lines.append(
                f"- **최신 당첨번호 (제 {last_draw:,}회)**: {nums} + 보너스 `{act_latest['bonus']:02d}` "
                f"(1등 {act_latest.get('r1_winners', 0)}명 · {act_latest.get('r1_prize', 0):,}원)"
            )
            lines.append("")

    lines.append("### ✅ 직전 추천 10게임 당첨 자동 확인")
    if latest_chk and latest_chk.get("graded"):
        act = latest_chk["actual"]
        act_nums = " ".join(f"`{n:02d}`" for n in act["main"])
        if latest_chk.get("has_winner"):
            win_list = ", ".join(
                f"게임 {w['game_no']:02d} ({w['rank']}등 · {w['prize']:,}원)"
                for w in latest_chk.get("winning_games", [])
            )
            lines.append(
                f"> 🎉 **제 {latest_chk['target_draw']:,}회 당첨 포함!** — "
                f"**{latest_chk['win_count']}게임 당첨** (최고 **{latest_chk['best_rank']}등**, "
                f"총 **{latest_chk['total_prize']:,}원**, ROI **{latest_chk['roi_pct']}%**)"
            )
            lines.append(f"> - 당첨 게임: {win_list}")
        else:
            lines.append(
                f"> 📋 **제 {latest_chk['target_draw']:,}회 확인 결과: 낙첨** "
                f"(0게임 당첨 · 최고 **{latest_chk['best_hit']}개** 일치)"
            )
        lines.extend([
            "",
            f"- 실제 당첨번호: {act_nums} + 보너스 `{act['bonus']:02d}`",
            "",
            "| 게임 | 추천 번호 | 적중 번호 | 일치 수 | 당첨 여부 | 당첨금 |",
            "|---:|---|---|---:|---|---:|",
        ])
        for g in latest_chk["graded"]:
            nums_s = " ".join(f"{n:02d}" for n in g["main"])
            hits_s = ", ".join(f"{n:02d}" for n in g["hits"]) if g["hits"] else "-"
            b_tag = "+B" if g["bonus_hit"] else ""
            rank_s = f"**★ {g['rank']}등**" if g["rank"] > 0 else "낙첨"
            prize_s = f"**{g['prize']:,}원**" if g["prize"] > 0 else "0원"
            lines.append(
                f"| #{g['game_no']:02d} | `{nums_s}` | {hits_s} | {g['hit_cnt']}개{b_tag} | {rank_s} | {prize_s} |"
            )
        if cum.get("weeks_checked", 0) >= 1:
            rc = cum.get("rank_counts") or {}
            lines.extend([
                "",
                f"- **누적 실전 검증**: {cum['weeks_checked']}회차 ({cum['total_games']}게임) · "
                f"당첨 회차 {cum['weeks_with_win']}/{cum['weeks_checked']}회 · "
                f"누적 투자 {cum['total_cost']:,}원 → 수령 **{cum['total_prize']:,}원** (ROI {cum['roi_pct']}%) · "
                f"1등 {rc.get('1', 0)} / 2등 {rc.get('2', 0)} / 3등 {rc.get('3', 0)} / 4등 {rc.get('4', 0)} / 5등 {rc.get('5', 0)}",
            ])
    else:
        lines.append(
            f"> ⏳ **제 {target_draw:,}회 추천 10게임 저장 완료** — 추첨 결과가 반영되는 다음 자동 갱신 시 당첨 포함 여부를 자동 채점합니다."
        )

    cd = weekly_doc.get("cross_draw_check") or {}
    latest_delay = cd.get("latest_draw_delayed") or []
    lines.extend(["", "### 🔁 과거 추천 번호 지연 적중 확인 (이전 회차 추천 → 최신 회차)"])
    if latest_delay:
        if cd.get("latest_draw_has_delayed_win"):
            lines.append(
                f"> 🔥 **과거 추천 지연 적중!** 제 {cd['last_draw']:,}회에서 이전 추천 "
                f"**{cd['latest_draw_delayed_win_count']}게임 당첨** (최고 **{cd['latest_draw_delayed_best_rank']}등**, "
                f"총 **{cd['latest_draw_delayed_prize']:,}원**)"
            )
        else:
            lines.append(
                f"> 📋 제 {cd['last_draw']:,}회 기준 이전 추천 {len(latest_delay)}개 회차({len(latest_delay) * 10}게임) 교차 확인 — "
                f"지연 당첨(5등↑) 없음 (최고 **{cd.get('latest_draw_delayed_best_hit', 0)}개** 일치)"
            )
        lines.extend([
            "",
            "| 과거 추천 회차 | 지연 간격 | 당첨 여부 | 최고 적중 | 지연 당첨금 |",
            "|---:|---:|---|---:|---:|",
        ])
        for x in latest_delay:
            w_tag = f"**★ {x['win_count']}게임 (최고 {x['best_rank']}등)**" if x["has_winner"] else "낙첨"
            p_tag = f"**{x['total_prize']:,}원**" if x["total_prize"] > 0 else "0원"
            lines.append(f"| 제 {x['rec_draw']:,}회 | +{x['lag']}회 뒤 | {w_tag} | {x['best_hit']}개 | {p_tag} |")
    else:
        lines.append(
            f"> ⏳ 다음 제 {last_draw + 1:,}회 추첨부터 이전 회차에 추천했던 10게임의 지연 당첨 여부도 자동으로 교차 확인합니다."
        )

    games = weekly_doc.get("games") or []
    if games:
        lines.extend([
            "",
            f"### 🏆 다음 회차 제 {target_draw:,}회 최종 엄선 10게임",
            "",
            "| 게임 | 추천 번호 | +B | 합계 | 홀짝 | AC | EV v2 | 기대 1등 |",
            "|---:|---|---:|---:|:---:|---:|---:|---:|",
        ])
        for g in games:
            nums_s = " ".join(f"{n:02d}" for n in g["main"])
            lines.append(
                f"| #{g['game_no']:02d} | `{nums_s}` | {g['bonus']:02d} | {g['sum']} | "
                f"{g['odd']}:{g['even']} | {g['ac']} | {g['ev_score']:.1f} | ~{g['est_prize_eok']:.1f}억 |"
            )
    lines.append("")
    return "\n".join(lines)


def get_commit_win_tag(weekly_json_path: Path = WEEKLY_JSON_PATH) -> str:
    """Git 커밋 메시지에 넣을 짧은 당첨 확인 요약 태그를 반환합니다."""
    if not weekly_json_path.exists():
        return ""
    doc = json.loads(weekly_json_path.read_text(encoding="utf-8"))
    last_draw = int(doc.get("based_on_last_draw", 0))
    latest_chk = doc.get("latest_check")
    cd = doc.get("cross_draw_check") or {}
    delay_tag = (
        f"+지연적중{cd['latest_draw_delayed_win_count']}"
        if int(cd.get("last_draw", 0)) == last_draw and cd.get("latest_draw_has_delayed_win")
        else ""
    )
    if latest_chk and int(latest_chk.get("target_draw", 0)) == last_draw:
        if latest_chk.get("has_winner"):
            return f"당첨포함({latest_chk['win_count']}게임·최고{latest_chk['best_rank']}등·{latest_chk['total_prize']:,}원){delay_tag}"
        return f"낙첨(최고{latest_chk.get('best_hit', 0)}개){delay_tag}"
    return f"추천아카이브대기{delay_tag}"


def write_summary_markdown(draws: list[dict], summary_path: Path | None = None) -> None:
    if not WEEKLY_JSON_PATH.exists():
        return
    target_path = summary_path
    if target_path is None:
        env_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        if env_path:
            target_path = Path(env_path)
    if target_path is None:
        return
    doc = json.loads(WEEKLY_JSON_PATH.read_text(encoding="utf-8"))
    md = format_win_check_markdown(doc, draws=draws)
    with target_path.open("a", encoding="utf-8") as f:
        f.write(md)
    print(f"[Summary] 당첨 확인 마크다운 리포트 기록: {target_path}")


def update_from_naver(
    force_build: bool = False,
    no_build: bool = False,
    summary_md: Path | None = None,
) -> tuple[bool, list[dict]]:
    draws = load_existing_draws()
    by_draw = {r["draw"]: r for r in draws}
    local_latest = max(by_draw.keys()) if by_draw else 0

    latest_naver = fetch_naver_latest()
    naver_latest_no = latest_naver["draw"]
    print(
        f"[Naver] 최신 회차 확인: #{naver_latest_no} ({latest_naver['date']}) "
        f"{latest_naver['main']} + B:{latest_naver['bonus']} | "
        f"1등 {latest_naver['r1_winners']}명 ({latest_naver['r1_prize']:,}원)"
    )

    updated = False
    if naver_latest_no > local_latest:
        for d in range(local_latest + 1, naver_latest_no + 1):
            rec = latest_naver if d == naver_latest_no else fetch_naver_draw(d)
            by_draw[d] = rec
            print(
                f"  + #{d} ({rec['date']}) 추가: {rec['main']} + B:{rec['bonus']} | "
                f"판매액 {rec['total_sales']:,}원 · 3등 {rec['r3_winners']:,}명"
            )
            updated = True
        draws = [by_draw[k] for k in sorted(by_draw.keys())]
        sync_files(draws)
        print(f"[Sync] 총 {len(draws)}회차 (#1 ~ #{draws[-1]['draw']}) 동기화 완료.")
    else:
        print(f"[Sync] 이미 최신 회차(#{local_latest}) 상태입니다.")

    # 추천해 줬던 10게임의 당첨 포함 여부를 즉시 자동 확인
    check_res = check_weekly_10games_wins(draws, save=True)
    print_win_check_report(check_res)

    if not no_build and (updated or force_build) and BUILD_SCRIPT.exists():
        print("[Build] 대시보드 및 주간 최종 10게임 재빌드 실행...")
        subprocess.run([sys.executable, str(BUILD_SCRIPT)], check=True)

    write_summary_markdown(draws, summary_path=summary_md)
    return updated, draws


if __name__ == "__main__":
    force_build = "--force-build" in sys.argv
    no_build = "--no-build" in sys.argv
    check_only = "--check-only" in sys.argv
    summary_md_path: Path | None = None
    if "--summary-md" in sys.argv:
        idx = sys.argv.index("--summary-md")
        if idx + 1 < len(sys.argv):
            summary_md_path = Path(sys.argv[idx + 1])

    if check_only:
        draws = load_existing_draws()
        res = check_weekly_10games_wins(draws, save=True)
        print_win_check_report(res)
        write_summary_markdown(draws, summary_path=summary_md_path)
    else:
        update_from_naver(force_build=force_build, no_build=no_build, summary_md=summary_md_path)
