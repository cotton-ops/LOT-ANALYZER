"""매주 일요일 네이버(Naver) 검색에서 로또 6/45 최신 당첨번호·1~5등 당첨금·당첨자 수를 조회해
prize_history.json / data1.txt / data.csv 를 자동 동기화하고
고도화 EV v2 주간 10게임 및 대시보드를 재빌드합니다."""

from __future__ import annotations

import csv
import json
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


def update_from_naver(force_build: bool = False, no_build: bool = False) -> tuple[bool, list[dict]]:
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

    if not no_build and (updated or force_build) and BUILD_SCRIPT.exists():
        print("[Build] 대시보드 및 주간 최종 10게임 재빌드 실행...")
        subprocess.run([sys.executable, str(BUILD_SCRIPT)], check=True)

    return updated, draws


if __name__ == "__main__":
    force_build = "--force-build" in sys.argv
    no_build = "--no-build" in sys.argv
    update_from_naver(force_build=force_build, no_build=no_build)
