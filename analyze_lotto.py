import csv
import math
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "data1.txt"


def load_data(path: Path):
    rows = []
    bad_rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for line_no, raw in enumerate(reader, 1):
            if not raw:
                continue
            try:
                draw_no = int(raw[0].replace(",", "").strip())
                nums = [int(x.strip()) for x in raw[1:8]]
                if len(nums) != 7:
                    bad_rows.append((line_no, raw, "length != 7"))
                    continue
                main = nums[:6]
                bonus = nums[6]
                if not all(1 <= x <= 45 for x in nums) or len(set(nums)) != 7:
                    bad_rows.append((line_no, raw, "invalid range or duplicate"))
                    continue
                is_sorted = main == sorted(main)
                rows.append({
                    "draw": draw_no,
                    "main": sorted(main),
                    "raw_main": main,
                    "bonus": bonus,
                    "is_sorted": is_sorted,
                })
            except Exception as e:
                bad_rows.append((line_no, raw, str(e)))

    # Sort chronologically: draw 1 -> draw N
    rows.sort(key=lambda r: r["draw"])
    return rows, bad_rows


def calc_ac(nums):
    diffs = set()
    for a, b in combinations(sorted(nums), 2):
        diffs.add(b - a)
    return len(diffs) - (len(nums) - 1)


def count_consecutives(nums):
    s = sorted(nums)
    pairs = sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)
    return pairs


def zone_tuple(nums):
    # Zones: 1-10, 11-20, 21-30, 31-40, 41-45
    z = [0, 0, 0, 0, 0]
    for n in nums:
        if n <= 10:
            z[0] += 1
        elif n <= 20:
            z[1] += 1
        elif n <= 30:
            z[2] += 1
        elif n <= 40:
            z[3] += 1
        else:
            z[4] += 1
    return tuple(z)


def chi_square_p_approx(chi2, df):
    # Wilson-Hilferty approximation for upper-tail p-value of chi-square
    if chi2 <= 0:
        return 1.0
    z = ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    # standard normal upper tail
    return 0.5 * math.erfc(z / math.sqrt(2))


def pearson_corr(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx == 0 or deny == 0:
        return 0.0
    return num / (denx * deny)


def analyze_all(rows, bad_rows):
    n_draws = len(rows)
    draws = [r["draw"] for r in rows]
    expected_draws = list(range(1, n_draws + 1))
    missing_draws = sorted(set(expected_draws) - set(draws))
    unsorted_count = sum(1 for r in rows if not r["is_sorted"])

    print("=" * 80)
    print("1. DATA INTEGRITY & BASIC SCHEMA")
    print("=" * 80)
    print(f"Total rows: {n_draws} (Draw {draws[0]} ~ {draws[-1]})")
    print(f"Bad/corrupted rows: {len(bad_rows)}")
    print(f"Missing draw numbers: {missing_draws}")
    print(f"Main numbers not pre-sorted: {unsorted_count}")
    last = rows[-1]
    prev = rows[-2]
    print(f"Latest Draw #{last['draw']}: Main={last['main']}, Bonus={last['bonus']} (Sum={sum(last['main'])}, AC={calc_ac(last['main'])})")
    print(f"Prev   Draw #{prev['draw']}: Main={prev['main']}, Bonus={prev['bonus']} (Sum={sum(prev['main'])}, AC={calc_ac(prev['main'])})")
    print("\nRecent 10 draws:")
    for r in rows[-10:]:
        odd = sum(x % 2 for x in r["main"])
        low = sum(x <= 22 for x in r["main"])
        print(f"  #{r['draw']:4d}: {r['main']} + B:{r['bonus']:2d} | Sum={sum(r['main']):3d} | Odd:Even={odd}:{6-odd} | Low:High={low}:{6-low} | AC={calc_ac(r['main'])} | Cons={count_consecutives(r['main'])}")

    # 2. Frequency & Uniformity Chi-Square
    print("\n" + "=" * 80)
    print("2. FREQUENCY & STATISTICAL RANDOMNESS TESTS")
    print("=" * 80)
    main_cnt = Counter()
    bonus_cnt = Counter()
    all_cnt = Counter()
    for r in rows:
        for x in r["main"]:
            main_cnt[x] += 1
            all_cnt[x] += 1
        bonus_cnt[r["bonus"]] += 1
        all_cnt[r["bonus"]] += 1

    exp_main = n_draws * 6 / 45
    chi2_main = sum((main_cnt[i] - exp_main) ** 2 / exp_main for i in range(1, 46))
    p_main = chi_square_p_approx(chi2_main, 44)

    exp_all = n_draws * 7 / 45
    chi2_all = sum((all_cnt[i] - exp_all) ** 2 / exp_all for i in range(1, 46))
    p_all = chi_square_p_approx(chi2_all, 44)

    exp_bonus = n_draws / 45
    chi2_bonus = sum((bonus_cnt[i] - exp_bonus) ** 2 / exp_bonus for i in range(1, 46))
    p_bonus = chi_square_p_approx(chi2_bonus, 44)

    print(f"Main 6 Uniformity Chi2 = {chi2_main:.3f} (df=44, p≈{p_main:.4f}, expected={exp_main:.2f}/num)")
    print(f"Main+Bonus Uniformity Chi2 = {chi2_all:.3f} (df=44, p≈{p_all:.4f}, expected={exp_all:.2f}/num)")
    print(f"Bonus-only Uniformity Chi2 = {chi2_bonus:.3f} (df=44, p≈{p_bonus:.4f}, expected={exp_bonus:.2f}/num)")

    # Lag autocorrelation on draw sums and per-number presence
    sums = [sum(r["main"]) for r in rows]
    print("Sum autocorrelation (lags 1..5):", [round(pearson_corr(sums[:-k], sums[k:]), 4) for k in range(1, 6)])

    # Per-number lag-1 autocorrelation summary
    lag1_corrs = []
    for num in range(1, 46):
        seq = [1 if num in r["main"] else 0 for r in rows]
        lag1_corrs.append((num, pearson_corr(seq[:-1], seq[1:])))
    lag1_corrs_sorted = sorted(lag1_corrs, key=lambda x: abs(x[1]), reverse=True)
    print(f"Mean lag-1 autocorrelation across 45 numbers: {statistics.mean(c for _, c in lag1_corrs):.4f}")
    print(f"Strongest |lag-1 corr| numbers (note: 95% noise band ±{1.96/math.sqrt(n_draws):.3f}):",
          [(n, round(c, 4)) for n, c in lag1_corrs_sorted[:6]])

    top_main = main_cnt.most_common(12)
    bot_main = main_cnt.most_common()[-12:][::-1]
    print("\nAll-time Top 12 (Main):", top_main)
    print("All-time Bottom 12 (Main):", bot_main)
    print("All-time Top 10 (Bonus):", bonus_cnt.most_common(10))

    # Multi-window recent frequency & EMA
    windows = [10, 20, 30, 50, 100]
    win_cnt = {}
    for w in windows:
        c = Counter()
        for r in rows[-w:]:
            for x in r["main"]:
                c[x] += 1
        win_cnt[w] = c
        print(f"Recent {w:3d} draws Top 10:", c.most_common(10))

    # EMA score (half-life = 25 draws)
    alpha = 1 - 0.5 ** (1 / 25)
    ema = {i: 6 / 45 for i in range(1, 46)}
    for r in rows:
        s = set(r["main"])
        for i in range(1, 46):
            ema[i] = (1 - alpha) * ema[i] + alpha * (1.0 if i in s else 0.0)
    print("EMA (half-life=25) Top 12:", [(k, round(v, 4)) for k, v in sorted(ema.items(), key=lambda kv: -kv[1])[:12]])
    print("EMA (half-life=25) Bottom 12:", [(k, round(v, 4)) for k, v in sorted(ema.items(), key=lambda kv: kv[1])[:12]])

    # 3. Gap / Overdue / Periodicity Analysis
    print("\n" + "=" * 80)
    print("3. GAP / OVERDUE & APPEARANCE INTERVAL ANALYSIS")
    print("=" * 80)
    appearances = defaultdict(list)
    for r in rows:
        for x in r["main"]:
            appearances[x].append(r["draw"])

    gap_stats = {}
    for num in range(1, 46):
        app = appearances[num]
        gaps = [app[i] - app[i - 1] for i in range(1, len(app))]
        avg_gap = statistics.mean(gaps)
        std_gap = statistics.stdev(gaps)
        med_gap = statistics.median(gaps)
        max_gap = max(gaps)
        cur_gap = n_draws - app[-1]  # 0 means appeared in 1252
        overdue_ratio = cur_gap / avg_gap
        gap_stats[num] = {
            "last_draw": app[-1],
            "cur_gap": cur_gap,
            "avg_gap": avg_gap,
            "med_gap": med_gap,
            "std_gap": std_gap,
            "max_gap": max_gap,
            "ratio": overdue_ratio,
        }

    overdue_sorted = sorted(gap_stats.items(), key=lambda kv: (-kv[1]["cur_gap"], -kv[1]["ratio"]))
    print("Top 15 Longest Unseen (Overdue) Numbers as of #1252:")
    for num, st in overdue_sorted[:15]:
        print(f"  Num {num:2d}: unseen={st['cur_gap']:2d} draws (last #{st['last_draw']}), avg_gap={st['avg_gap']:.2f}, max={st['max_gap']:2d}, ratio={st['ratio']:.2f}x")

    # Empirical hit rate by current gap bucket
    gap_bucket_hits = defaultdict(lambda: [0, 0])  # [hits, opportunities]
    last_seen = {i: 0 for i in range(1, 46)}
    for idx, r in enumerate(rows):
        d = r["draw"]
        s = set(r["main"])
        if d > 50:
            for num in range(1, 46):
                g = (d - 1) - last_seen[num]
                if g == 0:
                    b = "0 (carry-over)"
                elif g <= 3:
                    b = "1-3"
                elif g <= 7:
                    b = "4-7"
                elif g <= 12:
                    b = "8-12"
                elif g <= 20:
                    b = "13-20"
                else:
                    b = "21+"
                gap_bucket_hits[b][1] += 1
                if num in s:
                    gap_bucket_hits[b][0] += 1
        for num in s:
            last_seen[num] = d

    print("\nEmpirical next-draw hit rate by gap length (theoretical = 13.33%):")
    for b in ["0 (carry-over)", "1-3", "4-7", "8-12", "13-20", "21+"]:
        h, opp = gap_bucket_hits[b]
        rate = (h / opp * 100) if opp else 0
        print(f"  Gap {b:15s}: {h:4d} / {opp:5d} = {rate:.2f}%")

    # 4. Positional (Slot N1..N6 + Bonus) Analysis
    print("\n" + "=" * 80)
    print("4. POSITIONAL (SLOT ORDER N1~N6 + BONUS) ANALYSIS")
    print("=" * 80)
    pos_vals = [[r["main"][k] for r in rows] for k in range(6)]
    pos_recent50 = [[r["main"][k] for r in rows[-50:]] for k in range(6)]
    pos_deltas = defaultdict(list)  # conditioned on current value quartile or exact
    for k in range(6):
        vals = pos_vals[k]
        rec = pos_recent50[k]
        q = statistics.quantiles(vals, n=4)
        top5 = Counter(vals).most_common(5)
        cur_v = last["main"][k]
        # Next value given current slot value is within ±2 of last['main'][k]
        cond_next = [rows[i + 1]["main"][k] for i in range(n_draws - 1) if abs(rows[i]["main"][k] - cur_v) <= 2]
        cond_mean = statistics.mean(cond_next) if cond_next else statistics.mean(vals)
        cond_med = statistics.median(cond_next) if cond_next else statistics.median(vals)
        cond_top = Counter(cond_next).most_common(5)
        # Lag-1 corr for this slot
        c1 = pearson_corr(vals[:-1], vals[1:])
        print(f"Slot N{k+1}: mean={statistics.mean(vals):5.2f}, med={statistics.median(vals):4.1f}, IQR=[{q[0]:.0f},{q[2]:.0f}], "
              f"recent50_mean={statistics.mean(rec):5.2f}, lag1_r={c1:+.3f}, #1252={cur_v:2d}")
        print(f"         All-time mode top5={top5} | Cond(|N{k+1}-{cur_v}|<=2) next mean={cond_mean:.1f}, med={cond_med:.1f}, top5={cond_top}")

    # Bonus -> Next Main conversion
    bonus_to_main = sum(1 for i in range(n_draws - 1) if rows[i]["bonus"] in rows[i + 1]["main"])
    print(f"\nBonus -> Next Draw Main hit rate: {bonus_to_main}/{n_draws-1} = {bonus_to_main/(n_draws-1)*100:.2f}% (theoretical 13.33%)")
    bonus_to_bonus = sum(1 for i in range(n_draws - 1) if rows[i]["bonus"] == rows[i + 1]["bonus"])
    print(f"Bonus -> Next Draw Bonus repeat:  {bonus_to_bonus}/{n_draws-1} = {bonus_to_bonus/(n_draws-1)*100:.2f}% (theoretical 2.22%)")

    # 5. Carry-over, Neighbor, Markov Transition & Modulo/Cycle Analysis
    print("\n" + "=" * 80)
    print("5. SEQUENTIAL TRANSITIONS (CARRY-OVER, NEIGHBORS, MARKOV, CYCLES)")
    print("=" * 80)
    carry_dist = Counter()
    neigh_dist = Counter()
    for i in range(n_draws - 1):
        cur = set(rows[i]["main"])
        nxt = set(rows[i + 1]["main"])
        carry_dist[len(cur & nxt)] += 1
        neigh_pool = set()
        for x in cur:
            if x - 1 >= 1:
                neigh_pool.add(x - 1)
            if x + 1 <= 45:
                neigh_pool.add(x + 1)
        neigh_pool -= cur  # pure neighbors excluding carry-over
        neigh_dist[len(neigh_pool & nxt)] += 1

    print("Carry-over count distribution (all draws):", sorted(carry_dist.items()))
    avg_carry = sum(k * v for k, v in carry_dist.items()) / (n_draws - 1)
    print(f"Average carry-over per draw: {avg_carry:.3f} (theoretical 0.800)")
    print("Pure Neighbor (±1, excl. carry-over) count distribution:", sorted(neigh_dist.items()))
    avg_neigh = sum(k * v for k, v in neigh_dist.items()) / (n_draws - 1)
    print(f"Average pure neighbors per draw: {avg_neigh:.3f}")

    # Last 10 draws carry-over trend
    recent_carries = [len(set(rows[i]["main"]) & set(rows[i + 1]["main"])) for i in range(n_draws - 11, n_draws - 1)]
    print("Recent 10 carry-over counts:", recent_carries)

    # 1st-order Markov transition matrix P(j in t+1 | i in t)
    trans = defaultdict(Counter)
    src_cnt = Counter()
    for i in range(n_draws - 1):
        cur = rows[i]["main"]
        nxt = rows[i + 1]["main"]
        for a in cur:
            src_cnt[a] += 1
            for b in nxt:
                trans[a][b] += 1

    # Also bonus transition P(j in t+1 | bonus_t = b)
    b_trans = defaultdict(Counter)
    b_src = Counter()
    for i in range(n_draws - 1):
        b = rows[i]["bonus"]
        b_src[b] += 1
        for nxt_n in rows[i + 1]["main"]:
            b_trans[b][nxt_n] += 1

    # Score every number 1..45 for draw #1253 based on #1252 main + bonus
    markov_scores = {}
    base_p = 6 / 45
    alpha_smooth = 1.0
    for cand in range(1, 46):
        # Average lift across the 6 numbers in draw #1252
        probs = []
        for a in last["main"]:
            p = (trans[a][cand] + alpha_smooth * base_p) / (src_cnt[a] + alpha_smooth)
            probs.append(p)
        # Bonus weight 0.5
        pb = (b_trans[last["bonus"]][cand] + alpha_smooth * base_p) / (b_src[last["bonus"]] + alpha_smooth)
        score = (sum(probs) + 0.5 * pb) / 6.5
        markov_scores[cand] = score

    markov_top = sorted(markov_scores.items(), key=lambda kv: -kv[1])
    print("\n1st-Order Markov Transition Scores for #1253 (given #1252 = [9,19,23,28,33,44] + B:43):")
    print("  Top 15:", [(k, round(v, 4)) for k, v in markov_top[:15]])

    # Also 2nd-order lag-2 transition (from #1251 -> #1253)
    trans2 = defaultdict(Counter)
    src2 = Counter()
    for i in range(n_draws - 2):
        for a in rows[i]["main"]:
            src2[a] += 1
            for b in rows[i + 2]["main"]:
                trans2[a][b] += 1
    markov2_scores = {}
    for cand in range(1, 46):
        probs = [(trans2[a][cand] + alpha_smooth * base_p) / (src2[a] + alpha_smooth) for a in prev["main"]]
        markov2_scores[cand] = sum(probs) / 6.0
    print("  Lag-2 Markov Top 12 (from #1251):", [(k, round(v, 4)) for k, v in sorted(markov2_scores.items(), key=lambda kv: -kv[1])[:12]])

    # Modulo / Cycle check: draws ending in 3 (draw % 10 == 3), draw % 52 == 1253 % 52 (yearly seasonal slot)
    mod10_cnt = Counter()
    mod52_cnt = Counter()
    mod10_n = 0
    mod52_n = 0
    for r in rows:
        if r["draw"] % 10 == 3:
            mod10_n += 1
            for x in r["main"]:
                mod10_cnt[x] += 1
        if r["draw"] % 52 == (1253 % 52):
            mod52_n += 1
            for x in r["main"]:
                mod52_cnt[x] += 1
    print(f"\nCycle check: Draws ending in '3' (n={mod10_n}) Top 10:", mod10_cnt.most_common(10))
    print(f"Cycle check: Same ~yearly week mod 52 (n={mod52_n}) Top 10:", mod52_cnt.most_common(10))

    # 6. Co-occurrence (Pair Lift) & Structural Distributions
    print("\n" + "=" * 80)
    print("6. CO-OCCURRENCE & STRUCTURAL DISTRIBUTION ANALYSIS")
    print("=" * 80)
    pair_cnt = Counter()
    for r in rows:
        for a, b in combinations(r["main"], 2):
            pair_cnt[(a, b)] += 1

    # Top pairs by count & lift
    pair_lift = []
    for (a, b), c in pair_cnt.items():
        pa = main_cnt[a] / n_draws
        pb = main_cnt[b] / n_draws
        pab = c / n_draws
        # Expected under random 6-of-45 is 6/45 * 5/44
        expected_pab = pa * pb * (5 / 44) / (6 / 45)
        lift = pab / expected_pab
        pair_lift.append(((a, b), c, lift))

    print("Top 10 Most Frequent Pairs:", [(p, c, round(l, 2)) for p, c, l in sorted(pair_lift, key=lambda x: -x[1])[:10]])
    print("Top 10 Highest Lift Pairs:", [(p, c, round(l, 2)) for p, c, l in sorted(pair_lift, key=lambda x: -x[2])[:10]])

    # Structural metrics
    odd_dist = Counter(sum(x % 2 for x in r["main"]) for r in rows)
    low_dist = Counter(sum(x <= 22 for x in r["main"]) for r in rows)
    ac_dist = Counter(calc_ac(r["main"]) for r in rows)
    cons_dist = Counter(count_consecutives(r["main"]) for r in rows)
    end_uniq_dist = Counter(len({x % 10 for x in r["main"]}) for r in rows)
    zero_zones_dist = Counter(zone_tuple(r["main"]).count(0) for r in rows)

    print(f"\nSum stats: mean={statistics.mean(sums):.2f}, std={statistics.stdev(sums):.2f}, "
          f"P10={sorted(sums)[int(0.1*n_draws)]}, P25={sorted(sums)[int(0.25*n_draws)]}, "
          f"Median={statistics.median(sums):.1f}, P75={sorted(sums)[int(0.75*n_draws)]}, P90={sorted(sums)[int(0.9*n_draws)]}")
    print("Odd count (out of 6):", sorted(odd_dist.items()))
    print("Low (1~22) count (out of 6):", sorted(low_dist.items()))
    print("AC value distribution:", sorted(ac_dist.items()))
    print("Consecutive pairs count:", sorted(cons_dist.items()))
    print("Unique last-digits count:", sorted(end_uniq_dist.items()))
    print("Empty 10-zones count (out of 5 zones):", sorted(zero_zones_dist.items()))

    return {
        "main_cnt": main_cnt,
        "bonus_cnt": bonus_cnt,
        "win_cnt": win_cnt,
        "ema": ema,
        "gap_stats": gap_stats,
        "markov_scores": markov_scores,
        "markov2_scores": markov2_scores,
        "pair_cnt": pair_cnt,
        "pos_vals": pos_vals,
    }


def zscore_dict(d):
    vals = list(d.values())
    m = statistics.mean(vals)
    s = statistics.stdev(vals) or 1.0
    return {k: (v - m) / s for k, v in d.items()}


def run_walk_forward_backtest(rows, test_len=200):
    print("\n" + "=" * 80)
    print(f"7. CHRONOLOGICAL WALK-FORWARD BACKTEST (Last {test_len} draws: #{rows[-test_len]['draw']} ~ #{rows[-1]['draw']})")
    print("=" * 80)
    start_idx = len(rows) - test_len
    base_p = 6 / 45
    alpha_smooth = 1.0
    alpha_ema = 1 - 0.5 ** (1 / 25)

    # Incremental state up to start_idx - 1 (strictly no leakage)
    main_cnt = Counter()
    ema = {i: base_p for i in range(1, 46)}
    last_seen = {i: 0 for i in range(1, 46)}
    trans = defaultdict(Counter)
    src_cnt = Counter()
    b_trans = defaultdict(Counter)
    b_src = Counter()

    for idx in range(start_idx):
        r = rows[idx]
        s = set(r["main"])
        for x in s:
            main_cnt[x] += 1
            last_seen[x] = r["draw"]
        for i in range(1, 46):
            ema[i] = (1 - alpha_ema) * ema[i] + alpha_ema * (1.0 if i in s else 0.0)
        if idx > 0:
            prev = rows[idx - 1]
            for a in prev["main"]:
                src_cnt[a] += 1
                for b in r["main"]:
                    trans[a][b] += 1
            b_src[prev["bonus"]] += 1
            for b in r["main"]:
                b_trans[prev["bonus"]][b] += 1

    models = [
        "AllTime_Hot",
        "AllTime_Cold",
        "Recent_EMA_Hot",
        "Overdue_Gap",
        "Markov_1st",
        "CarryOver_Neighbor",
        "Ensemble_Balanced",
    ]
    hits6 = {m: [] for m in models}
    hits12 = {m: [] for m in models}

    for idx in range(start_idx, len(rows)):
        r = rows[idx]
        prev = rows[idx - 1]
        target = set(r["main"])
        cur_draw = r["draw"]

        # Compute strictly past-only scores for draw cur_draw
        s_hot = {i: main_cnt[i] for i in range(1, 46)}
        s_cold = {i: -main_cnt[i] for i in range(1, 46)}
        s_ema = dict(ema)
        s_gap = {i: (cur_draw - 1) - last_seen[i] for i in range(1, 46)}
        s_markov = {}
        for cand in range(1, 46):
            ps = [(trans[a][cand] + alpha_smooth * base_p) / (src_cnt[a] + alpha_smooth) for a in prev["main"]]
            pb = (b_trans[prev["bonus"]][cand] + alpha_smooth * base_p) / (b_src[prev["bonus"]] + alpha_smooth)
            s_markov[cand] = (sum(ps) + 0.5 * pb) / 6.5

        prev_set = set(prev["main"])
        neigh_set = set()
        for x in prev_set:
            if x > 1:
                neigh_set.add(x - 1)
            if x < 45:
                neigh_set.add(x + 1)
        s_cn = {}
        for i in range(1, 46):
            val = 0.0
            if i in prev_set:
                val += 1.0
            if i in neigh_set:
                val += 0.8
            if i == prev["bonus"]:
                val += 0.6
            # tiebreak with ema
            val += 0.1 * ema[i]
            s_cn[i] = val

        z_hot = zscore_dict(s_hot)
        z_ema = zscore_dict(s_ema)
        z_gap = zscore_dict(s_gap)
        z_mk = zscore_dict(s_markov)
        s_ens = {i: 0.25 * z_hot[i] + 0.30 * z_ema[i] + 0.20 * z_gap[i] + 0.25 * z_mk[i] for i in range(1, 46)}

        score_map = {
            "AllTime_Hot": s_hot,
            "AllTime_Cold": s_cold,
            "Recent_EMA_Hot": s_ema,
            "Overdue_Gap": s_gap,
            "Markov_1st": s_markov,
            "CarryOver_Neighbor": s_cn,
            "Ensemble_Balanced": s_ens,
        }

        for m, sc in score_map.items():
            ranked = [k for k, _ in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))]
            hits6[m].append(len(set(ranked[:6]) & target))
            hits12[m].append(len(set(ranked[:12]) & target))

        # Update state with actual draw r
        for x in target:
            main_cnt[x] += 1
            last_seen[x] = cur_draw
        for i in range(1, 46):
            ema[i] = (1 - alpha_ema) * ema[i] + alpha_ema * (1.0 if i in target else 0.0)
        for a in prev["main"]:
            src_cnt[a] += 1
            for b in r["main"]:
                trans[a][b] += 1
        b_src[prev["bonus"]] += 1
        for b in r["main"]:
            b_trans[prev["bonus"]][b] += 1

    print(f"Random Baseline: Top-6 expected = 0.800 hits/draw | Top-12 expected = 1.600 hits/draw")
    print(f"{'Model':20s} | {'Top-6 Avg (95% CI)':22s} | {'Top-6 >=2':10s} | {'Top-12 Avg (95% CI)':22s} | {'Top-12 >=3':10s}")
    print("-" * 92)
    for m in models:
        h6 = hits6[m]
        h12 = hits12[m]
        m6 = statistics.mean(h6)
        se6 = statistics.stdev(h6) / math.sqrt(len(h6))
        m12 = statistics.mean(h12)
        se12 = statistics.stdev(h12) / math.sqrt(len(h12))
        ge2 = sum(1 for x in h6 if x >= 2)
        ge3 = sum(1 for x in h12 if x >= 3)
        print(f"{m:20s} | {m6:.3f} (±{1.96*se6:.3f})       | {ge2:3d}/{test_len:<4d}  | {m12:.3f} (±{1.96*se12:.3f})       | {ge3:3d}/{test_len:<4d}")


def generate_1253_recommendations(rows, stats):
    print("\n" + "=" * 80)
    print("8. DRAW #1253 SCORING & CANDIDATE COMBINATIONS")
    print("=" * 80)
    last = rows[-1]
    prev = rows[-2]
    last_set = set(last["main"])
    neigh_set = set()
    for x in last_set:
        if x > 1:
            neigh_set.add(x - 1)
        if x < 45:
            neigh_set.add(x + 1)
    neigh_pure = sorted(neigh_set - last_set)

    print(f"#1252 Main: {last['main']} | Bonus: {last['bonus']}")
    print(f"Pure Neighbors (±1) of #1252: {neigh_pure}")

    z_all = zscore_dict({i: stats["main_cnt"][i] for i in range(1, 46)})
    z_ema = zscore_dict(stats["ema"])
    z_gap = zscore_dict({i: stats["gap_stats"][i]["cur_gap"] for i in range(1, 46)})
    z_mk1 = zscore_dict(stats["markov_scores"])
    z_mk2 = zscore_dict(stats["markov2_scores"])

    # Co-occurrence affinity with top Markov/EMA numbers
    ensemble = {}
    for i in range(1, 46):
        ensemble[i] = (
            0.20 * z_all[i]
            + 0.25 * z_ema[i]
            + 0.20 * z_gap[i]
            + 0.25 * z_mk1[i]
            + 0.10 * z_mk2[i]
        )

    ranked_ens = sorted(ensemble.items(), key=lambda kv: -kv[1])
    print("\nTop 18 Numbers by Composite Multi-Factor Score (for #1253):")
    print(f"{'Rank':>4} {'Num':>4} {'Score':>7} | {'AllCnt':>6} {'Rec30':>5} {'Gap':>4} {'Markov1':>8} {'EMA':>7} {'Tag'}")
    for rk, (num, sc) in enumerate(ranked_ens[:18], 1):
        tags = []
        if num in last_set:
            tags.append("이월")
        if num in neigh_pure:
            tags.append("이웃")
        if num == last["bonus"]:
            tags.append("직전보너스")
        if stats["gap_stats"][num]["cur_gap"] >= 15:
            tags.append("장기미출")
        if stats["win_cnt"][30][num] >= 6:
            tags.append("최근핫")
        print(f"{rk:4d} {num:4d} {sc:+7.3f} | {stats['main_cnt'][num]:6d} {stats['win_cnt'][30][num]:5d} "
              f"{stats['gap_stats'][num]['cur_gap']:4d} {stats['markov_scores'][num]:8.4f} {stats['ema'][num]:7.4f} {', '.join(tags)}")

    # Helper to pick best structurally valid 6-number combination from a candidate pool
    def is_structurally_balanced(comb):
        s = sum(comb)
        if not (105 <= s <= 170):
            return False
        odd = sum(x % 2 for x in comb)
        if odd not in (2, 3, 4):
            return False
        low = sum(x <= 22 for x in comb)
        if low not in (2, 3, 4):
            return False
        if calc_ac(comb) < 7:
            return False
        zt = zone_tuple(comb)
        if zt.count(0) > 2 or max(zt) > 3:
            return False
        if count_consecutives(comb) > 2:
            return False
        return True

    def best_combo(score_dict, pool_size=18, req_carry=None, req_neigh=None, forbid=None, positional_fit=False):
        forbid = set(forbid or [])
        pool = [k for k, _ in sorted(score_dict.items(), key=lambda kv: -kv[1]) if k not in forbid][:pool_size]
        best = None
        best_val = -1e9
        pos_means = [statistics.mean(stats["pos_vals"][k]) for k in range(6)]
        pos_stds = [statistics.stdev(stats["pos_vals"][k]) for k in range(6)]
        for comb in combinations(sorted(pool), 6):
            if not is_structurally_balanced(comb):
                continue
            if req_carry is not None:
                c = len(set(comb) & last_set)
                if not (req_carry[0] <= c <= req_carry[1]):
                    continue
            if req_neigh is not None:
                nb = len(set(comb) & set(neigh_pure))
                if not (req_neigh[0] <= nb <= req_neigh[1]):
                    continue
            val = sum(score_dict[x] for x in comb)
            # Pair synergy bonus (mild)
            syn = sum(stats["pair_cnt"].get((a, b), 0) for a, b in combinations(comb, 2)) / (15 * 22.0)
            val += 0.3 * syn
            if positional_fit:
                # Penalize deviation from slot means
                pos_pen = sum(((comb[k] - pos_means[k]) / pos_stds[k]) ** 2 for k in range(6))
                val -= 0.35 * pos_pen
            if val > best_val:
                best_val = val
                best = comb
        return best

    # Strategy 1: Composite Ensemble Balanced (with 1 carry-over & 1-2 neighbors)
    c1 = best_combo(ensemble, pool_size=18, req_carry=(1, 1), req_neigh=(1, 2), positional_fit=True)

    # Strategy 2: Markov Transition + Sequential Carry/Neighbor Focus
    mk_blend = {i: 0.65 * z_mk1[i] + 0.25 * z_mk2[i] + 0.10 * z_all[i] for i in range(1, 46)}
    c2 = best_combo(mk_blend, pool_size=18, req_carry=(0, 2), req_neigh=(1, 3))

    # Strategy 3: Recent Momentum (Hot EMA + Recent 30)
    z_rec30 = zscore_dict({i: stats["win_cnt"][30][i] for i in range(1, 46)})
    hot_blend = {i: 0.55 * z_ema[i] + 0.30 * z_rec30[i] + 0.15 * z_all[i] for i in range(1, 46)}
    c3 = best_combo(hot_blend, pool_size=18, req_carry=(0, 1))

    # Strategy 4: Overdue / Mean-Reversion (Cold/Long Gap + Historical Base)
    z_ratio = zscore_dict({i: stats["gap_stats"][i]["ratio"] for i in range(1, 46)})
    overdue_blend = {i: 0.55 * z_gap[i] + 0.30 * z_ratio[i] + 0.15 * z_all[i] for i in range(1, 46)}
    c4 = best_combo(overdue_blend, pool_size=18, req_carry=(0, 0))

    # Strategy 5: Positional Slot-Optimal (Conditioned on #1252 slot values)
    # Build per-slot conditional probability from historical draws with similar slot values
    pos_score = {i: 0.0 for i in range(1, 46)}
    for k in range(6):
        cur_v = last["main"][k]
        cond_next = [rows[idx + 1]["main"][k] for idx in range(len(rows) - 1) if abs(rows[idx]["main"][k] - cur_v) <= 3]
        c_cnt = Counter(cond_next)
        tot = len(cond_next) or 1
        for num, cnt in c_cnt.items():
            pos_score[num] += cnt / tot
    z_pos = zscore_dict(pos_score)
    pos_blend = {i: 0.60 * z_pos[i] + 0.20 * z_mk1[i] + 0.20 * z_ema[i] for i in range(1, 46)}
    c5 = best_combo(pos_blend, pool_size=20, req_carry=(0, 2), positional_fit=True)

    # Strategy 6: Similar-Draw (KNN >=3 overlap) Next-Draw Transition + 40s Zone Inclusion
    sim_next = Counter()
    for idx in range(len(rows) - 1):
        if len(set(rows[idx]["main"]) & last_set) >= 3:
            for x in rows[idx + 1]["main"]:
                sim_next[x] += 1
    z_sim = zscore_dict({i: sim_next[i] for i in range(1, 46)})
    sim_blend = {i: 0.55 * z_sim[i] + 0.25 * z_mk1[i] + 0.20 * z_gap[i] for i in range(1, 46)}
    # Force at least one number from 41~45 (since 41~45 appears in 52.1% of draws)
    pool6 = [k for k, _ in sorted(sim_blend.items(), key=lambda kv: -kv[1])][:20]
    c6 = None
    best_v6 = -1e9
    for comb in combinations(sorted(pool6), 6):
        if not is_structurally_balanced(comb):
            continue
        if not any(x >= 41 for x in comb):
            continue
        v = sum(sim_blend[x] for x in comb)
        if v > best_v6:
            best_v6 = v
            c6 = comb

    # Bonus candidate ranking (high bonus frequency + overdue as bonus + Markov)
    z_b_all = zscore_dict({i: stats["bonus_cnt"][i] for i in range(1, 46)})
    b_last = {i: 0 for i in range(1, 46)}
    for r in rows:
        b_last[r["bonus"]] = r["draw"]
    z_b_gap = zscore_dict({i: len(rows) - b_last[i] for i in range(1, 46)})
    bonus_score = {i: 0.45 * z_b_all[i] + 0.35 * z_b_gap[i] + 0.20 * z_mk1[i] for i in range(1, 46)}
    bonus_top = [k for k, _ in sorted(bonus_score.items(), key=lambda kv: -kv[1])[:8]]

    combos = [
        ("1. 종합 앙상블 균형형 (Ensemble + 구조/위치 최적화)", c1),
        ("2. 마르코프 전이·순서 패턴형 (1252회 기반 전이확률)", c2),
        ("3. 최근 상승 모멘텀형 (EMA + 최근 30회 핫수)", c3),
        ("4. 장기 미출 회귀형 (공백기/주기 회귀 전략)", c4),
        ("5. 자리별(N1~N6) 조건부 패턴형 (위치별 전이 최적화)", c5),
        ("6. 유사 회차 전이·40번대 포함형 (KNN 3+일치 다음회차)", c6),
    ]

    print("\nRecommended 5 Combinations for Draw #1253:")
    for title, comb in combos:
        if comb is None:
            print(f"  {title}: None")
            continue
        odd = sum(x % 2 for x in comb)
        low = sum(x <= 22 for x in comb)
        carry = sorted(set(comb) & last_set)
        nb = sorted(set(comb) & set(neigh_pure))
        b_pick = next(x for x in bonus_top if x not in comb)
        print(f"  {title}")
        print(f"    -> Main: {list(comb)} + Bonus 후보: {b_pick}")
        print(f"       Sum={sum(comb)} | Odd:Even={odd}:{6-odd} | Low:High={low}:{6-low} | AC={calc_ac(comb)} | Zones={zone_tuple(comb)} | 이월={carry} | 이웃={nb}")

    print(f"\nTop Bonus Number Candidates for #1253: {bonus_top[:6]}")


if __name__ == "__main__":
    rows, bad = load_data(DATA_PATH)
    stats = analyze_all(rows, bad)
    run_walk_forward_backtest(rows, test_len=200)
    generate_1253_recommendations(rows, stats)
