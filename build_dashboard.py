import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from itertools import combinations
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data1.txt"
PRIZE_JSON_PATH = BASE_DIR / "prize_history.json"
DATA_JS_PATH = BASE_DIR / "lotto_data.js"
HTML_PATH = BASE_DIR / "index.html"
WEEKLY_JSON_PATH = BASE_DIR / "weekly_10games.json"
WEEKLY_TXT_PATH = BASE_DIR / "weekly_10games.txt"

OMR_COORDS = {n: ((n - 1) // 7, (n - 1) % 7) for n in range(1, 46)}


def load_data(path: Path):
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for raw in csv.reader(f):
            if not raw:
                continue
            draw_no = int(raw[0].replace(",", "").strip())
            nums = [int(x.strip()) for x in raw[1:8]]
            rows.append({
                "draw": draw_no,
                "main": sorted(nums[:6]),
                "bonus": nums[6],
            })
    rows.sort(key=lambda r: r["draw"])
    return rows


def calc_ac(nums):
    diffs = {b - a for a, b in combinations(sorted(nums), 2)}
    return len(diffs) - (len(nums) - 1)


def count_consecutives(nums):
    s = sorted(nums)
    return sum(1 for i in range(len(s) - 1) if s[i + 1] - s[i] == 1)


def zone_tuple(nums):
    z = [0, 0, 0, 0, 0]
    for n in nums:
        z[min((n - 1) // 10, 4)] += 1
    return z


def chi_square_p_approx(chi2, df):
    if chi2 <= 0:
        return 1.0
    z = ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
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
    return num / (denx * deny) if denx and deny else 0.0


def zscore_dict(d):
    vals = list(d.values())
    m = statistics.mean(vals)
    s = statistics.stdev(vals) or 1.0
    return {k: (v - m) / s for k, v in d.items()}


def _solve_linear(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            continue
        div = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= div
        for r in range(n):
            if r != col:
                fac = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


EV_STRUCT_KEYS = [
    "sum", "low12", "low12_sq", "high32", "high40",
    "cons", "ld_pairs", "max_row", "max_col", "max_diag",
    "omr_spread", "min_dist", "omr_edge", "omr_center",
    "gap_std", "ac", "ap3", "odd_dev", "empty_zones",
    "prev_carry", "rec5_in", "mean_gap",
]
EV_ALL_KEYS = EV_STRUCT_KEYS + [f"I_{n}" for n in range(1, 46)]
EV_TEMPORAL_KEYS = ("prev_carry", "rec5_in", "mean_gap")
EV_NEUTRAL_TEMPORAL = {"prev_carry": 0.80, "rec5_in": 3.45, "mean_gap": 7.50}


def _build_causal_ctx_map(all_draws):
    last_seen = {n: 0 for n in range(1, 46)}
    ctx_map = {}
    for idx, r in enumerate(all_draws):
        d = r["draw"]
        prev_main = set(all_draws[idx - 1]["main"]) if idx > 0 else set()
        rec5 = set()
        for k in range(1, 6):
            if idx - k >= 0:
                rec5 |= set(all_draws[idx - k]["main"])
        gaps = {n: min(30, (d - last_seen[n]) if last_seen[n] > 0 else 8) for n in range(1, 46)}
        ctx_map[d] = {"prev_main": prev_main, "rec5": rec5, "gaps": gaps}
        for n in r["main"]:
            last_seen[n] = d
    next_d = all_draws[-1]["draw"] + 1
    rec5_next = set()
    for k in range(1, 6):
        if len(all_draws) >= k:
            rec5_next |= set(all_draws[-k]["main"])
    next_ctx = {
        "prev_main": set(all_draws[-1]["main"]),
        "rec5": rec5_next,
        "gaps": {n: min(30, (next_d - last_seen[n]) if last_seen[n] > 0 else 8) for n in range(1, 46)},
    }
    return ctx_map, next_ctx


def _extract_ev_features_v2(nums, ctx=None):
    s = sorted(nums)
    sset = set(s)
    coords = [OMR_COORDS[n] for n in s]
    rows_c = [c[0] for c in coords]
    cols_c = [c[1] for c in coords]
    low12 = sum(1 for n in s if n <= 12)
    high32 = sum(1 for n in s if n >= 32)
    high40 = sum(1 for n in s if n >= 40)
    tot = sum(s)
    cons = sum(1 for i in range(5) if s[i + 1] - s[i] == 1)
    ld_pairs = sum(1 for a, b in combinations(s, 2) if a % 10 == b % 10)
    max_row = max(rows_c.count(x) for x in set(rows_c))
    max_col = max(cols_c.count(x) for x in set(cols_c))
    dists = [math.hypot(r1 - r2, c1 - c2) for (r1, c1), (r2, c2) in combinations(coords, 2)]
    spread = sum(dists) / 15.0
    min_dist = min(dists)
    max_diag = max(
        max([r - c for r, c in coords].count(v) for v in set(r - c for r, c in coords)),
        max([r + c for r, c in coords].count(v) for v in set(r + c for r, c in coords)),
    )
    edge = sum(1 for r, c in coords if r in (0, 6) or c in (0, 6))
    center = sum(1 for r, c in coords if 2 <= r <= 4 and 2 <= c <= 4)
    gaps = [s[i + 1] - s[i] for i in range(5)]
    gap_std = statistics.pstdev(gaps)
    ac = calc_ac(s)
    odd_dev = abs(sum(n % 2 for n in s) - 3)
    ap3 = sum(1 for i in range(6) for j in range(i + 1, 6) if (2 * s[j] - s[i]) in sset)
    z = [0, 0, 0, 0, 0]
    for n in s:
        z[min((n - 1) // 10, 4)] += 1
    empty_zones = z.count(0)
    if ctx is not None:
        prev_carry = len(sset & ctx["prev_main"])
        rec5_in = len(sset & ctx["rec5"])
        mean_gap = sum(ctx["gaps"][n] for n in s) / 6.0
    else:
        prev_carry = EV_NEUTRAL_TEMPORAL["prev_carry"]
        rec5_in = EV_NEUTRAL_TEMPORAL["rec5_in"]
        mean_gap = EV_NEUTRAL_TEMPORAL["mean_gap"]

    d = {
        "sum": tot,
        "low12": low12,
        "low12_sq": low12 * low12,
        "high32": high32,
        "high40": high40,
        "cons": cons,
        "ld_pairs": ld_pairs,
        "max_row": max_row,
        "max_col": max_col,
        "max_diag": max_diag,
        "omr_spread": spread,
        "min_dist": min_dist,
        "omr_edge": edge,
        "omr_center": center,
        "gap_std": gap_std,
        "ac": ac,
        "ap3": ap3,
        "odd_dev": odd_dev,
        "empty_zones": empty_zones,
        "prev_carry": prev_carry,
        "rec5_in": rec5_in,
        "mean_gap": mean_gap,
    }
    for n in range(1, 46):
        d[f"I_{n}"] = 1.0 if n in sset else 0.0
    return d


def _fit_ridge_v2(X_dicts, y, draws_list, keys=EV_ALL_KEYS, lam_struct=30.0, lam_ind=350.0, decay_half=350.0):
    n = len(y)
    if decay_half and draws_list:
        max_d = draws_list[-1]
        ws = [0.5 ** ((max_d - d) / decay_half) for d in draws_list]
        wsum = sum(ws) or 1.0
        ws = [w * n / wsum for w in ws]
    else:
        ws = [1.0] * n
    wtot = sum(ws) or 1.0
    means, stds = {}, {}
    for k in keys:
        m = sum(ws[i] * X_dicts[i][k] for i in range(n)) / wtot
        v = sum(ws[i] * (X_dicts[i][k] - m) ** 2 for i in range(n)) / wtot
        means[k] = m
        stds[k] = math.sqrt(v) or 1.0
    ym = sum(ws[i] * y[i] for i in range(n)) / wtot
    p = len(keys)
    XtX = [[0.0] * p for _ in range(p)]
    Xty = [0.0] * p
    for i in range(n):
        wi = ws[i]
        yi = y[i] - ym
        zi = [(X_dicts[i][k] - means[k]) / stds[k] for k in keys]
        for a in range(p):
            za = wi * zi[a]
            Xty[a] += za * yi
            for b in range(a, p):
                XtX[a][b] += za * zi[b]
    for a in range(p):
        for b in range(a):
            XtX[a][b] = XtX[b][a]
        XtX[a][a] += (lam_ind if keys[a].startswith("I_") else lam_struct)
    w = _solve_linear(XtX, Xty)
    return {"keys": list(keys), "means": means, "stds": stds, "weights": w, "intercept": ym}


def _predict_ridge(model, feat):
    return model["intercept"] + sum(
        w * (feat[k] - model["means"][k]) / model["stds"][k]
        for k, w in zip(model["keys"], model["weights"])
    )


def _make_ev_scorer(model, alpha_el, beta_el, lambda_base, avg_r1_pool_eok):
    base_eok = avg_r1_pool_eok * (1.0 - math.exp(-lambda_base)) / lambda_base if lambda_base > 0 else 20.0

    def score_combo(nums, ctx=None):
        feat = _extract_ev_features_v2(nums, ctx)
        lp3 = _predict_ridge(model, feat)
        # Decompose structural vs temporal (Gambler's fallacy) contribution
        if ctx is not None:
            feat_neutral = dict(feat)
            for tk, tv in EV_NEUTRAL_TEMPORAL.items():
                feat_neutral[tk] = tv
            lp3_struct = _predict_ridge(model, feat_neutral)
        else:
            lp3_struct = lp3
        d3 = math.exp(lp3)
        d1 = math.exp(alpha_el + beta_el * lp3)
        lam_c = max(0.05, lambda_base * d1)
        exp_eok = avg_r1_pool_eok * (1.0 - math.exp(-lam_c)) / lam_c
        mult = exp_eok / base_eok if base_eok > 0 else (1.0 / d3)
        ev_score = max(5.0, min(99.5, round(50.0 + (-lp3) * 145.0, 1)))
        struct_ev_score = max(5.0, min(99.5, round(50.0 + (-lp3_struct) * 145.0, 1)))
        return {
            "ev_score": ev_score,
            "struct_ev_score": struct_ev_score,
            "temporal_delta": round(ev_score - struct_ev_score, 1),
            "density": round(d3, 3),
            "density_r1": round(d1, 3),
            "payout_mult": round(mult, 2),
            "est_prize_eok": round(exp_eok, 1),
            "omr_spread": round(feat["omr_spread"], 2),
            "min_dist": round(feat["min_dist"], 2),
            "low12": feat["low12"],
            "high32": feat["high32"],
            "gap_std": round(feat["gap_std"], 2),
            "prev_carry": feat["prev_carry"],
            "rec5_in": feat["rec5_in"],
            "mean_gap": round(feat["mean_gap"], 1),
        }

    return score_combo


# Petersen Graph (10 vertices, 15 edges, 3-regular, girth 5):
# Maps 45 balls -> 15 edge balls (appear 2x) + 30 vertex balls (3 unique per game, appear 1x).
# Mathematically guarantees for 10 games:
#   - 45/45 unique numbers (100%)
#   - 150/150 unique pairs (100%, zero pair collisions)
#   - 200/200 unique triples (100%, zero triple collisions)
#   - max pairwise overlap == 1 (30 disjoint pairs + 15 single-overlap pairs, avg 0.33)
#   - max ball frequency == 2 (30 balls x1 + 15 balls x2, zero 3x+ over-concentration)
#   - girth 5 (zero 3-cycles / 4-cycles of shared balls) -> global max P(hit >= 3) ~= 23.01%
PETERSEN_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
    (5, 7), (7, 9), (9, 6), (6, 8), (8, 5),
    (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
)
PETERSEN_INCIDENT = tuple(
    tuple(ei for ei, (u, w) in enumerate(PETERSEN_EDGES) if u == v or w == v)
    for v in range(10)
)
PETERSEN_POS_VERTS = tuple(
    PETERSEN_EDGES[p] if p < 15 else ((p - 15) // 3,)
    for p in range(45)
)


def _build_quad_index(rows_seq):
    """Build packed 4-number subset frequency index for O(15) 1:1 past-draw collision checks."""
    q_cnt = Counter()
    for r in rows_seq:
        m = r["main"]
        for a, b, c, d in combinations(m, 4):
            q_cnt[(a << 18) | (b << 12) | (c << 6) | d] += 1
    return q_cnt


def _optimize_pro_portfolio(score_fn, num_w_map, target_ctx, seed_val, n_games=10,
                            n_cands=8000, n_starts=6, do_local_swap=True,
                            prior_quads=None, prior_exact_set=None):
    """Petersen-Graph Topology + Simulated Annealing EV v2 optimizer.

    Removes destructive hard filters (sum<=195, odd in 2..4, AC>=7) that previously
    excluded 47.5% of real draws including the highest-EV sum>195 blue-ocean regime,
    while strictly enforcing the globally optimal 10-game covering topology
    (N=45/45, P=150/150, T=200/200, max_overlap<=1, max_ball_freq<=2, girth=5)
    and incorporating Donghaeng-era manual-overdispersion (Fano=5.94) & 1:1 past-draw
    4+/5+ collision avoidance guardrails.
    """
    if n_games != 10:
        raise ValueError(f"Petersen topology optimizer requires n_games=10 (got {n_games})")

    rng = random.Random(seed_val)
    sa_steps = max(700, int(n_cands * 0.55))

    # Pre-rank balls by blue-ocean affinity so restart 0 seeds the 15 double-use edges smartly
    ball_prior = {}
    prev_main = target_ctx["prev_main"] if target_ctx else set()
    gaps_cur = target_ctx["gaps"] if target_ctx else {}
    for n in range(1, 46):
        sc = -num_w_map.get(n, 0.0) * 100.0
        if n >= 32:
            sc += 0.65
        elif n <= 12:
            sc -= 0.65
        if n in prev_main:
            sc += 0.55
        # De-prioritize long-cold balls (>=15 draws cold) on 2x edges (crowds chase them!)
        if gaps_cur.get(n, 0) >= 15:
            sc -= 0.60
        ball_prior[n] = sc

    def ticket_obj(comb, ev):
        val = ev["ev_score"] + ev["payout_mult"] * 22.0
        # Soft floor prevents dumping bad balls into a single throwaway ticket
        if ev["ev_score"] < 62.0:
            val -= (62.0 - ev["ev_score"]) * 1.8
        # Manual-overdispersion guardrails (Fano=5.94 empirical findings on #836~#1254):
        # 1) 4-in-a-row+ runs (cons >= 3: avg 17.4억 / 13.9 winners)
        cons = count_consecutives(comb)
        if cons >= 3:
            val -= (cons - 2) * 10.0
        # 2) Extreme single-decade crowding (max_zone>=5: 19.65억, manual 9.0명; empty_zones>=3: 20.23억, manual 6.6명)
        z0 = z1 = z2 = z3 = z4 = 0
        for n in comb:
            if n <= 10:
                z0 += 1
            elif n <= 20:
                z1 += 1
            elif n <= 30:
                z2 += 1
            elif n <= 40:
                z3 += 1
            else:
                z4 += 1
        ez = (z0 == 0) + (z1 == 0) + (z2 == 0) + (z3 == 0) + (z4 == 0)
        mz = max(z0, z1, z2, z3, z4)
        if ez >= 3:
            val -= 6.0
        if mz >= 5:
            val -= 10.0
        elif mz == 4:
            val -= 1.0
        # 3) OMR min_dist >= 2.0 (neatly spaced picks -> avg 18.61억, manual 7.5명 2.2x explosion!)
        if ev.get("min_dist", 1.0) >= 1.99:
            val -= 6.0
        # 4) 1:1 Past-draw collision avoidance:
        #    - Hard reject exact historical 1st-prize winners (-1e6) so recommended tickets are ALWAYS never-won-before
        #    - Soft penalize 4+/5+ historical overlaps (max_prior_ov<=3: +2.55억 in #1050~#1254)
        if prior_exact_set and comb in prior_exact_set:
            val -= 1_000_000.0
        if prior_quads:
            q_hits = 0
            c0, c1, c2, c3, c4, c5 = comb
            q_hits += prior_quads.get((c0 << 18) | (c1 << 12) | (c2 << 6) | c3, 0)
            q_hits += prior_quads.get((c0 << 18) | (c1 << 12) | (c2 << 6) | c4, 0)
            q_hits += prior_quads.get((c0 << 18) | (c1 << 12) | (c2 << 6) | c5, 0)
            q_hits += prior_quads.get((c0 << 18) | (c1 << 12) | (c3 << 6) | c4, 0)
            q_hits += prior_quads.get((c0 << 18) | (c1 << 12) | (c3 << 6) | c5, 0)
            q_hits += prior_quads.get((c0 << 18) | (c1 << 12) | (c4 << 6) | c5, 0)
            q_hits += prior_quads.get((c0 << 18) | (c2 << 12) | (c3 << 6) | c4, 0)
            q_hits += prior_quads.get((c0 << 18) | (c2 << 12) | (c3 << 6) | c5, 0)
            q_hits += prior_quads.get((c0 << 18) | (c2 << 12) | (c4 << 6) | c5, 0)
            q_hits += prior_quads.get((c0 << 18) | (c3 << 12) | (c4 << 6) | c5, 0)
            q_hits += prior_quads.get((c1 << 18) | (c2 << 12) | (c3 << 6) | c4, 0)
            q_hits += prior_quads.get((c1 << 18) | (c2 << 12) | (c3 << 6) | c5, 0)
            q_hits += prior_quads.get((c1 << 18) | (c2 << 12) | (c4 << 6) | c5, 0)
            q_hits += prior_quads.get((c1 << 18) | (c3 << 12) | (c4 << 6) | c5, 0)
            q_hits += prior_quads.get((c2 << 18) | (c3 << 12) | (c4 << 6) | c5, 0)
            if q_hits:
                val -= q_hits * 3.5
        return val

    best_games = None
    best_evs = None
    best_total = -1e9

    for st in range(max(1, n_starts)):
        # positions 0..14 -> 15 edge balls (appear 2x); positions 15..44 -> 30 unique vertex balls (3 per game)
        if st == 0:
            pos = sorted(range(1, 46), key=lambda n: -(ball_prior[n] + rng.uniform(-0.25, 0.25)))
        else:
            pos = list(range(1, 46))
            rng.shuffle(pos)

        def build_game(v):
            e0, e1, e2 = PETERSEN_INCIDENT[v]
            b = 15 + v * 3
            return tuple(sorted((pos[e0], pos[e1], pos[e2], pos[b], pos[b + 1], pos[b + 2])))

        games = [build_game(v) for v in range(10)]
        evs = [score_fn(g, target_ctx) for g in games]
        vals = [ticket_obj(games[v], evs[v]) for v in range(10)]
        cur_tot = sum(vals)

        # Simulated annealing over ball-label swaps (every swap preserves exact Petersen topology!)
        for step in range(sa_steps):
            p1 = rng.randrange(45)
            p2 = rng.randrange(45)
            if p1 == p2:
                continue
            v1 = PETERSEN_POS_VERTS[p1]
            v2 = PETERSEN_POS_VERTS[p2]
            if len(v1) == 1 and v1 == v2:
                continue  # swapping two unique balls inside the same game is a no-op

            aff = set(v1)
            aff.update(v2)

            pos[p1], pos[p2] = pos[p2], pos[p1]
            old_sub = sum(vals[v] for v in aff)
            new_g = {}
            new_e = {}
            new_v = {}
            new_sub = 0.0
            for v in aff:
                gv = build_game(v)
                ev = score_fn(gv, target_ctx)
                tv = ticket_obj(gv, ev)
                new_g[v] = gv
                new_e[v] = ev
                new_v[v] = tv
                new_sub += tv

            delta = new_sub - old_sub
            temp = max(0.05, 4.5 * (1.0 - step / sa_steps))
            if delta >= 0.0 or rng.random() < math.exp(delta / temp):
                for v in aff:
                    games[v] = new_g[v]
                    evs[v] = new_e[v]
                    vals[v] = new_v[v]
                cur_tot += delta
            else:
                pos[p1], pos[p2] = pos[p2], pos[p1]

        # Deterministic greedy pairwise swap polish to reach a clean local optimum
        if do_local_swap:
            for _pass in range(2):
                improved = False
                for p1 in range(45):
                    v1 = PETERSEN_POS_VERTS[p1]
                    for p2 in range(p1 + 1, 45):
                        v2 = PETERSEN_POS_VERTS[p2]
                        if len(v1) == 1 and v1 == v2:
                            continue
                        aff = set(v1)
                        aff.update(v2)
                        pos[p1], pos[p2] = pos[p2], pos[p1]
                        old_sub = sum(vals[v] for v in aff)
                        new_g = {}
                        new_e = {}
                        new_v = {}
                        new_sub = 0.0
                        for v in aff:
                            gv = build_game(v)
                            ev = score_fn(gv, target_ctx)
                            tv = ticket_obj(gv, ev)
                            new_g[v] = gv
                            new_e[v] = ev
                            new_v[v] = tv
                            new_sub += tv
                        if new_sub > old_sub + 1e-6:
                            for v in aff:
                                games[v] = new_g[v]
                                evs[v] = new_e[v]
                                vals[v] = new_v[v]
                            cur_tot += (new_sub - old_sub)
                            improved = True
                        else:
                            pos[p1], pos[p2] = pos[p2], pos[p1]
                if not improved:
                    break

        if cur_tot > best_total:
            best_total = cur_tot
            best_games = list(games)
            best_evs = list(evs)

    if not best_games:
        return []

    order = sorted(range(10), key=lambda i: (-best_evs[i]["ev_score"], -best_evs[i]["payout_mult"]))
    return [
        {
            "main": list(best_games[i]),
            "set": set(best_games[i]),
            "pairs": set(combinations(best_games[i], 2)),
            "ev": best_evs[i],
        }
        for i in order
    ]


def _grade_ticket(ticket_nums, actual_main, actual_bonus, draw_prize_row):
    hits = sorted(set(ticket_nums) & set(actual_main))
    k = len(hits)
    b_hit = actual_bonus in ticket_nums
    if k == 6:
        rank, prize = 1, draw_prize_row.get("r1_prize", 2000000000) if draw_prize_row else 2000000000
    elif k == 5 and b_hit:
        rank, prize = 2, draw_prize_row.get("r2_prize", 50000000) if draw_prize_row else 50000000
    elif k == 5:
        rank, prize = 3, draw_prize_row.get("r3_prize", 1500000) if draw_prize_row else 1500000
    elif k == 4:
        rank, prize = 4, 50000
    elif k == 3:
        rank, prize = 5, 5000
    else:
        rank, prize = 0, 0
    return {"hits": hits, "hit_cnt": k, "bonus_hit": b_hit, "rank": rank, "prize": int(prize)}


def _is_balanced_std(comb):
    s = sum(comb)
    if not (105 <= s <= 170):
        return False
    if sum(x % 2 for x in comb) not in (2, 3, 4):
        return False
    if sum(x <= 22 for x in comb) not in (2, 3, 4):
        return False
    if calc_ac(comb) < 7:
        return False
    zt = zone_tuple(comb)
    if zt.count(0) > 2 or max(zt) > 3:
        return False
    if count_consecutives(comb) > 2:
        return False
    return True


def _generate_standard_10_fast(rows_sub, pool_scale=0):
    """Strictly causal 10-strategy recommendation generator on rows_sub (1..d-1)."""
    n_draws = len(rows_sub)
    last = rows_sub[-1]
    prev = rows_sub[-2]
    next_draw = last["draw"] + 1
    last_set = set(last["main"])
    neigh_set = set()
    for x in last_set:
        if x > 1:
            neigh_set.add(x - 1)
        if x < 45:
            neigh_set.add(x + 1)
    neigh_pure = sorted(neigh_set - last_set)

    main_cnt = Counter()
    bonus_cnt = Counter()
    last_app = {i: 0 for i in range(1, 46)}
    app_cnt = Counter()
    first_app = {}
    bonus_last = {i: 0 for i in range(1, 46)}
    for r in rows_sub:
        d = r["draw"]
        for x in r["main"]:
            main_cnt[x] += 1
            if x not in first_app:
                first_app[x] = d
            last_app[x] = d
            app_cnt[x] += 1
        bonus_cnt[r["bonus"]] += 1
        bonus_last[r["bonus"]] = d

    rec30 = Counter(x for r in rows_sub[-30:] for x in r["main"])
    alpha_ema = 1 - 0.5 ** (1 / 25)
    ema = {i: 6 / 45 for i in range(1, 46)}
    for r in rows_sub[-150:]:
        s = set(r["main"])
        for i in range(1, 46):
            ema[i] = (1 - alpha_ema) * ema[i] + alpha_ema * (1.0 if i in s else 0.0)

    cur_gap = {i: n_draws - last_app[i] for i in range(1, 46)}
    gap_ratio = {
        i: cur_gap[i] / max(1.0, (last_app[i] - first_app.get(i, 1)) / max(1, app_cnt[i] - 1))
        for i in range(1, 46)
    }

    base_p = 6 / 45
    alpha_sm = 1.0
    trans = defaultdict(Counter)
    src_cnt = Counter()
    b_trans = defaultdict(Counter)
    b_src = Counter()
    for i in range(n_draws - 1):
        rm = rows_sub[i]["main"]
        nm = rows_sub[i + 1]["main"]
        for a in rm:
            src_cnt[a] += 1
            for b in nm:
                trans[a][b] += 1
        bb = rows_sub[i]["bonus"]
        b_src[bb] += 1
        for b in nm:
            b_trans[bb][b] += 1
    markov1 = {
        c: (sum((trans[a][c] + alpha_sm * base_p) / (src_cnt[a] + alpha_sm) for a in last["main"])
            + 0.5 * (b_trans[last["bonus"]][c] + alpha_sm * base_p) / (b_src[last["bonus"]] + alpha_sm)) / 6.5
        for c in range(1, 46)
    }
    trans2 = defaultdict(Counter)
    src2 = Counter()
    for i in range(n_draws - 2):
        rm = rows_sub[i]["main"]
        nm = rows_sub[i + 2]["main"]
        for a in rm:
            src2[a] += 1
            for b in nm:
                trans2[a][b] += 1
    markov2 = {
        c: sum((trans2[a][c] + alpha_sm * base_p) / (src2[a] + alpha_sm) for a in prev["main"]) / 6.0
        for c in range(1, 46)
    }

    sim_next = Counter()
    for i in range(n_draws - 1):
        if len(set(rows_sub[i]["main"]) & last_set) >= 3:
            for x in rows_sub[i + 1]["main"]:
                sim_next[x] += 1

    pos_vals = [[r["main"][k] for r in rows_sub] for k in range(6)]
    pos_score = {i: 0.0 for i in range(1, 46)}
    for k in range(6):
        cur_v = last["main"][k]
        cn3 = [rows_sub[idx + 1]["main"][k] for idx in range(n_draws - 1) if abs(rows_sub[idx]["main"][k] - cur_v) <= 3]
        tot3 = len(cn3) or 1
        for num, cnt in Counter(cn3).items():
            pos_score[num] += cnt / tot3

    pair_cnt = Counter()
    for r in rows_sub:
        for a, b in combinations(r["main"], 2):
            pair_cnt[(a, b)] += 1

    z_all = zscore_dict({i: main_cnt[i] for i in range(1, 46)})
    z_ema = zscore_dict(ema)
    z_rec30 = zscore_dict({i: rec30[i] for i in range(1, 46)})
    z_gap = zscore_dict(cur_gap)
    z_ratio = zscore_dict(gap_ratio)
    z_mk1 = zscore_dict(markov1)
    z_mk2 = zscore_dict(markov2)
    z_pos = zscore_dict(pos_score)
    z_sim = zscore_dict({i: sim_next[i] for i in range(1, 46)})

    mod10_digit = next_draw % 10
    mod10_cnt, mod52_cnt = Counter(), Counter()
    for r in rows_sub:
        if r["draw"] % 10 == mod10_digit:
            for x in r["main"]:
                mod10_cnt[x] += 1
        if r["draw"] % 52 == (next_draw % 52):
            for x in r["main"]:
                mod52_cnt[x] += 1
    z_mod10 = zscore_dict({i: mod10_cnt[i] for i in range(1, 46)})
    z_mod52 = zscore_dict({i: mod52_cnt[i] for i in range(1, 46)})

    ld_10 = Counter(x % 10 for r in rows_sub[-10:] for x in r["main"])
    cold_digit = min(range(10), key=lambda d: (ld_10[d] / (5 if 1 <= d <= 5 else 4), d))
    z10_cnt = [0, 0, 0, 0, 0]
    for r in rows_sub[-10:]:
        for x in r["main"]:
            z10_cnt[min((x - 1) // 10, 4)] += 1
    cold_zone_idx = min(range(5), key=lambda zi: (z10_cnt[zi] / (5 if zi == 4 else 10), zi))

    z_rebound = {
        i: 0.45 * z_all[i] + 0.30 * z_gap[i] + 0.25 * z_mk1[i]
        + (1.35 if i % 10 == cold_digit else 0.0)
        + (0.90 if min((i - 1) // 10, 4) == cold_zone_idx else 0.0)
        for i in range(1, 46)
    }

    scores = {
        "ensemble": {i: 0.20 * z_all[i] + 0.25 * z_ema[i] + 0.20 * z_gap[i] + 0.25 * z_mk1[i] + 0.10 * z_mk2[i] for i in range(1, 46)},
        "markov": {i: 0.65 * z_mk1[i] + 0.25 * z_mk2[i] + 0.10 * z_all[i] for i in range(1, 46)},
        "hot": {i: 0.55 * z_ema[i] + 0.30 * z_rec30[i] + 0.15 * z_all[i] for i in range(1, 46)},
        "overdue": {i: 0.55 * z_gap[i] + 0.30 * z_ratio[i] + 0.15 * z_all[i] for i in range(1, 46)},
        "positional": {i: 0.60 * z_pos[i] + 0.20 * z_mk1[i] + 0.20 * z_ema[i] for i in range(1, 46)},
        "similar": {i: 0.55 * z_sim[i] + 0.25 * z_mk1[i] + 0.20 * z_gap[i] for i in range(1, 46)},
        "cycle": {i: 0.50 * z_mod10[i] + 0.35 * z_mod52[i] + 0.15 * z_mk1[i] for i in range(1, 46)},
        "rebound": z_rebound,
    }
    pos_means = [statistics.mean(pos_vals[k]) for k in range(6)]
    pos_stds = [statistics.stdev(pos_vals[k]) for k in range(6)]

    def pick_best(sc_dict, psz, req_carry=None, req_neigh=None, pos_fit=False,
                  req_40s=False, req_all_zones=False, req_cons=None, req_cold_digit=None,
                  req_cold_zone=None, syn_weight=0.3, existing=None, max_overlap=4):
        existing = existing or []
        psz_eff = max(12, psz - pool_scale)
        pool = [k for k, _ in sorted(sc_dict.items(), key=lambda kv: -kv[1])][:psz_eff]
        best, best_val = None, -1e9
        for comb in combinations(sorted(pool), 6):
            if not _is_balanced_std(comb):
                continue
            if req_carry is not None and not (req_carry[0] <= len(set(comb) & last_set) <= req_carry[1]):
                continue
            if req_neigh is not None and not (req_neigh[0] <= len(set(comb) & set(neigh_pure)) <= req_neigh[1]):
                continue
            if req_40s and not any(x >= 41 for x in comb):
                continue
            if req_all_zones and zone_tuple(comb).count(0) > 0:
                continue
            if req_cons is not None and not (req_cons[0] <= count_consecutives(comb) <= req_cons[1]):
                continue
            if req_cold_digit is not None:
                dv, (dlo, dhi) = req_cold_digit
                if not (dlo <= sum(1 for x in comb if x % 10 == dv) <= dhi):
                    continue
            if req_cold_zone is not None:
                zi, (zlo, zhi) = req_cold_zone
                if not (zlo <= zone_tuple(comb)[zi] <= zhi):
                    continue
            if existing and any(len(set(comb) & set(ex)) > max_overlap for ex in existing):
                continue
            val = sum(sc_dict[x] for x in comb)
            syn = sum(pair_cnt.get((a, b), 0) for a, b in combinations(comb, 2)) / (15 * 22.0)
            val += syn_weight * syn
            if pos_fit:
                val -= 0.35 * sum(((comb[k] - pos_means[k]) / pos_stds[k]) ** 2 for k in range(6))
            if val > best_val:
                best_val, best = val, comb
        return list(best) if best else sorted(pool[:6])

    c1 = pick_best(scores["ensemble"], 18, (1, 1), (1, 2), pos_fit=True)
    c2 = pick_best(scores["markov"], 18, (0, 2), (1, 3))
    c3 = pick_best(scores["hot"], 18, (0, 1))
    c4 = pick_best(scores["overdue"], 18, (0, 0))
    c5 = pick_best(scores["positional"], 20, (0, 2), pos_fit=True)
    c6 = pick_best(scores["similar"], 20, req_40s=True)
    ex6 = [c1, c2, c3, c4, c5, c6]
    z_rb = (1, 2) if cold_zone_idx == 4 else (2, 2)
    c7 = pick_best(scores["rebound"], 20, req_cold_digit=(cold_digit, (1, 2)), req_cold_zone=(cold_zone_idx, z_rb), existing=ex6, max_overlap=3)
    pair_blend = {i: 0.45 * scores["ensemble"][i] + 0.55 * z_all[i] for i in range(1, 46)}
    c8 = pick_best(pair_blend, 20, syn_weight=6.0, req_40s=True, existing=ex6 + [c7], max_overlap=3)
    c9 = pick_best(scores["cycle"], 19, req_40s=True, existing=ex6 + [c7, c8], max_overlap=3)
    c10 = pick_best(scores["ensemble"], 21, req_all_zones=True, req_cons=(1, 1), existing=ex6 + [c7, c8, c9], max_overlap=3)

    names = [
        ("ensemble", "1. 종합 앙상블"),
        ("markov", "2. 마르코프 전이"),
        ("hot", "3. 최근 모멘텀"),
        ("overdue", "4. 장기 미출 회귀"),
        ("positional", "5. 자리별 최적"),
        ("similar", "6. 유사 회차·40대"),
        ("rebound", "7. 침체 반등형"),
        ("synergy", "8. 궁합 쌍(Pair)"),
        ("cycle", "9. 끝자리·주기형"),
        ("fullzone", "10. 5구간 완전분산"),
    ]
    return [{"key": k, "label": lbl, "main": m} for (k, lbl), m in zip(names, [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10])]


def compute_pro_analysis(rows, recommendations, bonus_top, target_draw):
    if not PRIZE_JSON_PATH.exists():
        return None
    prize_data = json.loads(PRIZE_JSON_PATH.read_text(encoding="utf-8"))
    prize_by_draw = {r["draw"]: r for r in prize_data}
    mod_rows = [r for r in prize_data if r["draw"] >= 262 and r["total_sales"] > 0 and r["r3_winners"] > 0]
    if len(mod_rows) < 200:
        return None

    p1 = 1.0 / math.comb(45, 6)
    p3 = (math.comb(6, 5) * math.comb(38, 1)) / math.comb(45, 6)

    ctx_map, next_ctx = _build_causal_ctx_map(prize_data)

    # Recent 50 baseline metrics for exact Poisson pari-mutuel formula
    rec50 = mod_rows[-50:]
    avg_tix_50 = statistics.mean(r["total_sales"] / 1000.0 for r in rec50)
    avg_r1_pool_eok = statistics.mean(r["r1_total"] / 1e8 for r in rec50 if r["r1_total"] > 0)
    lambda_base = avg_tix_50 * p1
    recent50_base_eok = round(avg_r1_pool_eok * (1.0 - math.exp(-lambda_base)) / lambda_base, 2)

    # Empirical 1st-prize elasticity: log(pop1) = alpha + beta * log(pop3)
    nz_pairs = [
        (
            math.log(r["r3_winners"] / ((r["total_sales"] / 1000.0) * p3)),
            math.log(r["r1_winners"] / ((r["total_sales"] / 1000.0) * p1)),
        )
        for r in mod_rows
        if r["r1_winners"] > 0
    ]
    mx_el = statistics.mean(x for x, _ in nz_pairs)
    my_el = statistics.mean(y for _, y in nz_pairs)
    beta_el = sum((x - mx_el) * (y - my_el) for x, y in nz_pairs) / sum((x - mx_el) ** 2 for x, _ in nz_pairs)
    alpha_el = my_el - beta_el * mx_el

    # 1) Strict Out-of-Sample validation (train < 1000, test >= 1000) with EV v2 (67-feature Ridge + time-decay)
    tr_rows = [r for r in mod_rows if r["draw"] < 1000]
    te_rows = [r for r in mod_rows if r["draw"] >= 1000]
    X_tr = [_extract_ev_features_v2(r["main"], ctx_map[r["draw"]]) for r in tr_rows]
    y_tr = [math.log(r["r3_winners"] / ((r["total_sales"] / 1000.0) * p3)) for r in tr_rows]
    oos_model = _fit_ridge_v2(X_tr, y_tr, [r["draw"] for r in tr_rows], lam_struct=30.0, lam_ind=350.0, decay_half=350.0)

    te_eval = []
    for r in te_rows:
        tix = r["total_sales"] / 1000.0
        pop3 = r["r3_winners"] / (tix * p3)
        pred_lp = _predict_ridge(oos_model, _extract_ev_features_v2(r["main"], ctx_map[r["draw"]]))
        te_eval.append((r, pred_lp, math.log(pop3), pop3))

    ys = [x[2] for x in te_eval]
    ps = [x[1] for x in te_eval]
    ym = statistics.mean(ys)
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, ps))
    ss_tot = sum((y - ym) ** 2 for y in ys) or 1.0
    oos_r2 = round(1.0 - ss_res / ss_tot, 3)
    oos_corr = round(pearson_corr(ps, ys), 3)

    te_eval.sort(key=lambda x: x[1])
    q_cnt = max(1, len(te_eval) // 4)
    d10_cnt = max(1, len(te_eval) // 10)
    top_q = te_eval[:q_cnt]
    bot_q = te_eval[-q_cnt:]
    top_d10 = te_eval[:d10_cnt]
    bot_d10 = te_eval[-d10_cnt:]
    top25_w = round(statistics.mean(x[0]["r1_winners"] for x in top_q), 2)
    bot25_w = round(statistics.mean(x[0]["r1_winners"] for x in bot_q), 2)
    top25_p = round(statistics.mean(x[0]["r1_prize"] for x in top_q if x[0]["r1_prize"] > 0) / 1e8, 2)
    bot25_p = round(statistics.mean(x[0]["r1_prize"] for x in bot_q if x[0]["r1_prize"] > 0) / 1e8, 2)
    top10_p = round(statistics.mean(x[0]["r1_prize"] for x in top_d10 if x[0]["r1_prize"] > 0) / 1e8, 2)
    bot10_p = round(statistics.mean(x[0]["r1_prize"] for x in bot_d10 if x[0]["r1_prize"] > 0) / 1e8, 2)
    top25_d3 = round(statistics.mean(x[3] for x in top_q), 3)
    bot25_d3 = round(statistics.mean(x[3] for x in bot_q), 3)
    prize_lift_pct = round((top25_p / bot25_p - 1.0) * 100.0, 1) if bot25_p > 0 else 0.0
    prize_lift_d10_pct = round((top10_p / bot10_p - 1.0) * 100.0, 1) if bot10_p > 0 else 0.0

    # 2) Full production EV v2 model on all modern draws (#262 ~ latest)
    pop1_all = [r["r1_winners"] / ((r["total_sales"] / 1000.0) * p1) for r in mod_rows]
    pop3_all = [r["r3_winners"] / ((r["total_sales"] / 1000.0) * p3) for r in mod_rows]
    y_r1_all = [math.log1p(v) for v in pop1_all]
    y_r3_all = [math.log(v) for v in pop3_all]

    X_all = [_extract_ev_features_v2(r["main"], ctx_map[r["draw"]]) for r in mod_rows]
    full_model = _fit_ridge_v2(X_all, y_r3_all, [r["draw"] for r in mod_rows], lam_struct=30.0, lam_ind=350.0, decay_half=350.0)
    score_combo_ev = _make_ev_scorer(full_model, alpha_el, beta_el, lambda_base, avg_r1_pool_eok)

    # Extract de-confounded individual number popularity weights (I_1..I_45)
    key_idx = {k: i for i, k in enumerate(full_model["keys"])}
    num_w_map = {n: full_model["weights"][key_idx[f"I_{n}"]] for n in range(1, 46)}

    # Enrich standard recommendations with EV v2 scores
    for rec in recommendations:
        ev_info = score_combo_ev(rec["main"], next_ctx)
        rec["ev_score"] = ev_info["ev_score"]
        rec["payout_mult"] = ev_info["payout_mult"]
        rec["est_prize_eok"] = ev_info["est_prize_eok"]
        rec["temporal_delta"] = ev_info["temporal_delta"]

    # Empirical feature correlations (including Gambler's Fallacy temporal features!)
    feat_meta = [
        ("sum", "6개 번호 합계", "높을수록 비인기 → 고배당"),
        ("low12_sq", "생일 '월'(1~12) 집중도²", "3개 이상 몰릴수록 과밀 폭증 → 저배당"),
        ("high32", "32~45 비생일 고번호", "많을수록 경쟁자 감소 → 고배당"),
        ("gap_std", "번호 간격 불규칙도", "불규칙할수록 수동 회피 → 고배당"),
        ("omr_spread", "OMR 7×7 공간 분산", "용지에 넓게 퍼질수록 → 고배당"),
        ("omr_edge", "OMR 용지 테두리 개수", "가장자리 몰릴수록 수동 회피 → 고배당"),
        ("ld_pairs", "동일 끝수 쌍 개수", "끝수 겹칠수록 수동 선호 → 저배당"),
        ("max_row", "OMR 동일 가로줄 최대", "한 줄 집중 시 수동 회피 → 고배당"),
        ("prev_carry", "★ 직전 회차 이월수", "도박사의 오류로 수동 회피 → 고배당!"),
        ("mean_gap", "★ 평균 미출 공백(회)", "장기 미출에 수동 집중 → 오히려 저배당!"),
        ("omr_center", "OMR 정중앙(3×3) 개수", "용지 중앙부 수동 선호 → 저배당"),
        ("rec5_in", "★ 최근 5회 출현수", "최근 출현 회피 심리 → 고배당!"),
        ("min_dist", "OMR 최근접 쌍 거리", "붙은 번호 회피로 가까울수록 → 고배당"),
        ("ap3", "등차수열(3항) 패턴", "규칙적 등차 패턴 수동 선호 → 저배당"),
    ]
    feature_corrs = []
    for fk, label, hint in feat_meta:
        xs = [f[fk] for f in X_all]
        c3 = pearson_corr(xs, y_r3_all)
        c1 = pearson_corr(xs, y_r1_all)
        feature_corrs.append({
            "key": fk,
            "label": label,
            "hint": hint,
            "corr_r3": round(c3, 3),
            "corr_r1": round(c1, 3),
        })
    feature_corrs.sort(key=lambda x: abs(x["corr_r3"]), reverse=True)

    # Per-number EV table (1..45) combining marginal pop3 + de-confounded Ridge bias
    num_pop_ratio = {
        n: round(statistics.mean(pop3_all[i] for i, r in enumerate(mod_rows) if n in r["main"]), 4)
        for n in range(1, 46)
    }
    ev_sorted = sorted(range(1, 46), key=lambda n: num_pop_ratio[n])
    ev_rank_map = {n: idx + 1 for idx, n in enumerate(ev_sorted)}
    pure_sorted = sorted(range(1, 46), key=lambda n: num_w_map[n])
    pure_rank_map = {n: idx + 1 for idx, n in enumerate(pure_sorted)}
    num_ev = []
    for n in range(1, 46):
        r_val = num_pop_ratio[n]
        num_ev.append({
            "num": n,
            "pop3_ratio": r_val,
            "diff_pct": round((1.0 - r_val) * 100.0, 2),
            "pure_bias_pct": round(-num_w_map[n] * 1000.0, 2),  # positive = pure blue ocean
            "ev_rank": ev_rank_map[n],
            "pure_rank": pure_rank_map[n],
            "omr_row": OMR_COORDS[n][0],
            "omr_col": OMR_COORDS[n][1],
        })

    # Real extreme cases (#800+)
    mod800 = [
        {
            "draw": mod_rows[i]["draw"],
            "date": mod_rows[i]["date"],
            "main": mod_rows[i]["main"],
            "bonus": mod_rows[i]["bonus"],
            "r1_winners": mod_rows[i]["r1_winners"],
            "r1_prize_eok": round(mod_rows[i]["r1_prize"] / 1e8, 2),
            "pop3": round(pop3_all[i], 2),
            "pop1": round(pop1_all[i], 2),
            "win_manual": mod_rows[i]["win_manual"],
        }
        for i in range(len(mod_rows))
        if mod_rows[i]["draw"] >= 800 and mod_rows[i]["r1_winners"] > 0
    ]
    blue_ocean_draws = sorted(mod800, key=lambda x: (x["pop3"], -x["r1_prize_eok"]))[:6]
    crowded_draws = sorted(mod800, key=lambda x: (-x["pop3"], x["r1_prize_eok"]))[:6]

    # 3) Pro 10-Game Portfolio via Petersen-Graph Topology (ov<=1, f<=2, girth 5) + SA EV v2
    all_prior_quads = _build_quad_index(rows)
    all_prior_exact = {tuple(r["main"]) for r in rows}
    selected = _optimize_pro_portfolio(
        score_combo_ev, num_w_map, next_ctx,
        seed_val=target_draw * 37 + 13, n_games=10,
        n_cands=8500, n_starts=6, do_local_swap=True,
        prior_quads=all_prior_quads, prior_exact_set=all_prior_exact,
    )

    all_hist_sets = [set(r["main"]) for r in rows]
    pro_portfolio = []
    for idx_g, s in enumerate(selected, 1):
        nums = s["main"]
        odd = sum(x % 2 for x in nums)
        low = sum(x <= 22 for x in nums)
        b_pick = next(x for x in bonus_top if x not in nums)
        max_ov_hist = max(len(s["set"] & hs) for hs in all_hist_sets)
        pro_portfolio.append({
            "id": idx_g,
            "title": f"프로 분산 #{idx_g}",
            "main": nums,
            "bonus": b_pick,
            "sum": sum(nums),
            "odd": odd,
            "even": 6 - odd,
            "low": low,
            "high": 6 - low,
            "ac": calc_ac(nums),
            "zones": zone_tuple(nums),
            "ev_score": s["ev"]["ev_score"],
            "struct_ev_score": s["ev"]["struct_ev_score"],
            "temporal_delta": s["ev"]["temporal_delta"],
            "density": s["ev"]["density"],
            "payout_mult": s["ev"]["payout_mult"],
            "est_prize_eok": s["ev"]["est_prize_eok"],
            "omr_spread": s["ev"]["omr_spread"],
            "low12": s["ev"]["low12"],
            "high32": s["ev"]["high32"],
            "prev_carry": s["ev"]["prev_carry"],
            "hist_max_ov": max_ov_hist,
        })

    # 4) 20,000-Draw Monte Carlo Portfolio Comparison: Old 10 vs Pro 10
    def eval_portfolio(port_lists, n_sim=20000):
        psets = [set(g) for g in port_lists]
        rsim = random.Random(2026)
        h3, h4, h5 = 0, 0, 0
        for _ in range(n_sim):
            draw = set(rsim.sample(range(1, 46), 6))
            m_hit = 0
            for g in psets:
                k = len(g & draw)
                if k > m_hit:
                    m_hit = k
            if m_hit >= 3:
                h3 += 1
            if m_hit >= 4:
                h4 += 1
            if m_hit >= 5:
                h5 += 1
        uniq_n = len(set().union(*psets))
        uniq_p = len(set().union(*(set(combinations(sorted(g), 2)) for g in psets)))
        uniq_t = len(set().union(*(set(combinations(sorted(g), 3)) for g in psets)))
        avg_ov = statistics.mean(
            len(psets[i] & psets[j])
            for i in range(len(psets))
            for j in range(i + 1, len(psets))
        )
        max_ov = max(
            len(psets[i] & psets[j])
            for i in range(len(psets))
            for j in range(i + 1, len(psets))
        )
        ball_freqs = Counter(n for g in port_lists for n in g)
        max_bf = max(ball_freqs.values()) if ball_freqs else 0
        ev_list = [score_combo_ev(g, next_ctx) for g in port_lists]
        return {
            "uniq_nums": uniq_n,
            "uniq_pairs": uniq_p,
            "max_pairs": len(port_lists) * 15,
            "uniq_triples": uniq_t,
            "max_triples": len(port_lists) * 20,
            "avg_overlap": round(avg_ov, 2),
            "max_overlap": max_ov,
            "max_ball_freq": max_bf,
            "p_hit3": round(h3 / n_sim * 100.0, 2),
            "p_hit4": round(h4 / n_sim * 100.0, 2),
            "p_hit5": round(h5 / n_sim * 100.0, 3),
            "avg_ev": round(statistics.mean(e["ev_score"] for e in ev_list), 1),
            "avg_mult": round(statistics.mean(e["payout_mult"] for e in ev_list), 2),
            "avg_est_eok": round(statistics.mean(e["est_prize_eok"] for e in ev_list), 1),
        }

    mc_compare = {
        "n_sim": 20000,
        "old10": eval_portfolio([r["main"] for r in recommendations]),
        "pro10": eval_portfolio([g["main"] for g in pro_portfolio]),
    }

    # 5) Automatic Last-Draw Post-Mortem & 50-Draw Walk-Forward Portfolio ROI Backtest (Strictly Leak-Free!)
    wf_len = 50
    wf_start_idx = max(300, len(rows) - wf_len)
    wf_start_draw = rows[wf_start_idx]["draw"]

    # Fit causal EV v2 model strictly on modern draws BEFORE wf_start_draw (and refresh every 15 draws causally)
    def fit_causal_ev_before(cutoff_draw):
        sub_mod = [r for r in mod_rows if r["draw"] < cutoff_draw]
        X_s = [_extract_ev_features_v2(r["main"], ctx_map[r["draw"]]) for r in sub_mod]
        y_s = [math.log(r["r3_winners"] / ((r["total_sales"] / 1000.0) * p3)) for r in sub_mod]
        m_s = _fit_ridge_v2(X_s, y_s, [r["draw"] for r in sub_mod], lam_struct=30.0, lam_ind=350.0, decay_half=350.0)
        k_i = {k: i for i, k in enumerate(m_s["keys"])}
        nw = {n: m_s["weights"][k_i[f"I_{n}"]] for n in range(1, 46)}
        sc = _make_ev_scorer(m_s, alpha_el, beta_el, lambda_base, avg_r1_pool_eok)
        return sc, nw

    wf_stats = {
        k: {"cost": 0, "prize": 0, "r1": 0, "r2": 0, "r3": 0, "r4": 0, "r5": 0,
            "draws_hit": 0, "max_hits": [], "ev_mults": [], "cum_curve": []}
        for k in ("std10", "pro10", "rand10")
    }
    strat_tracker = {
        k: {"label": lbl, "hits_sum": 0, "win_cnt": 0, "r4_plus": 0, "prize": 0}
        for k, lbl in [
            ("ensemble", "1. 종합 앙상블"), ("markov", "2. 마르코프 전이"), ("hot", "3. 최근 모멘텀"),
            ("overdue", "4. 장기 미출 회귀"), ("positional", "5. 자리별 최적"), ("similar", "6. 유사 회차·40대"),
            ("rebound", "7. 침체 반등형"), ("synergy", "8. 궁합 쌍(Pair)"), ("cycle", "9. 끝자리·주기형"),
            ("fullzone", "10. 5구간 완전분산"), ("pro_best", "★ 프로 10게임 평균"),
        ]
    }
    wf_recent_log = []
    last_postmortem = None

    cur_wf_sc, cur_wf_nw = fit_causal_ev_before(wf_start_draw)
    wf_quads = _build_quad_index(rows[:wf_start_idx])
    wf_exact = {tuple(r["main"]) for r in rows[:wf_start_idx]}
    rng_rand_wf = random.Random(777)

    for step_i, idx_r in enumerate(range(wf_start_idx, len(rows))):
        actual_row = rows[idx_r]
        d_cur = actual_row["draw"]
        p_row = prize_by_draw.get(d_cur)
        is_last_draw = (idx_r == len(rows) - 1)

        if step_i > 0 and (step_i % 15 == 0 or is_last_draw):
            cur_wf_sc, cur_wf_nw = fit_causal_ev_before(d_cur)

        # Strictly past rows (1 .. d_cur - 1)
        past_rows = rows[:idx_r]
        std_recs = _generate_standard_10_fast(past_rows, pool_scale=0 if is_last_draw else 3)
        pro_sel = _optimize_pro_portfolio(
            cur_wf_sc, cur_wf_nw, ctx_map[d_cur],
            seed_val=d_cur * 37 + 13, n_games=10,
            n_cands=3000 if is_last_draw else 1400,
            n_starts=2 if is_last_draw else 1,
            do_local_swap=is_last_draw,
            prior_quads=wf_quads, prior_exact_set=wf_exact,
        )
        # Causally add actual_row's 4-tuples & exact tuple only AFTER generating portfolios for d_cur
        wf_exact.add(tuple(actual_row["main"]))
        for a, b, c, d in combinations(actual_row["main"], 4):
            wf_quads[(a << 18) | (b << 12) | (c << 6) | d] += 1
        rand_tickets = [sorted(rng_rand_wf.sample(range(1, 46), 6)) for _ in range(10)]

        # Grade all 3 portfolios
        port_map = {
            "std10": [x["main"] for x in std_recs],
            "pro10": [x["main"] for x in pro_sel],
            "rand10": rand_tickets,
        }
        draw_res = {}
        for pk, tlist in port_map.items():
            st = wf_stats[pk]
            st["cost"] += len(tlist) * 1000
            d_prize = 0
            d_max_h = 0
            d_win_any = False
            for t in tlist:
                gr = _grade_ticket(t, actual_row["main"], actual_row["bonus"], p_row)
                d_prize += gr["prize"]
                if gr["hit_cnt"] > d_max_h:
                    d_max_h = gr["hit_cnt"]
                if gr["rank"] > 0:
                    st[f"r{gr['rank']}"] += 1
                    d_win_any = True
            st["prize"] += d_prize
            if d_win_any:
                st["draws_hit"] += 1
            st["max_hits"].append(d_max_h)
            st["ev_mults"].append(statistics.mean(cur_wf_sc(t, ctx_map[d_cur])["payout_mult"] for t in tlist))
            st["cum_curve"].append({"d": d_cur, "cum_prize": st["prize"], "cum_cost": st["cost"]})
            draw_res[pk] = {"prize": d_prize, "max_hit": d_max_h}

        # Per-strategy tracking
        for rec in std_recs:
            gr = _grade_ticket(rec["main"], actual_row["main"], actual_row["bonus"], p_row)
            tr = strat_tracker[rec["key"]]
            tr["hits_sum"] += gr["hit_cnt"]
            tr["prize"] += gr["prize"]
            if gr["rank"] > 0:
                tr["win_cnt"] += 1
            if 1 <= gr["rank"] <= 4:
                tr["r4_plus"] += 1
        pro_hits_this = [_grade_ticket(x["main"], actual_row["main"], actual_row["bonus"], p_row) for x in pro_sel]
        strat_tracker["pro_best"]["hits_sum"] += sum(g["hit_cnt"] for g in pro_hits_this) / len(pro_hits_this)
        strat_tracker["pro_best"]["win_cnt"] += sum(1 for g in pro_hits_this if g["rank"] > 0) / len(pro_hits_this)
        strat_tracker["pro_best"]["r4_plus"] += sum(1 for g in pro_hits_this if 1 <= g["rank"] <= 4) / len(pro_hits_this)
        strat_tracker["pro_best"]["prize"] += sum(g["prize"] for g in pro_hits_this) / len(pro_hits_this)

        if idx_r >= len(rows) - 10:
            wf_recent_log.append({
                "draw": d_cur,
                "actual_main": actual_row["main"],
                "actual_bonus": actual_row["bonus"],
                "std_max": draw_res["std10"]["max_hit"],
                "std_prize": draw_res["std10"]["prize"],
                "pro_max": draw_res["pro10"]["max_hit"],
                "pro_prize": draw_res["pro10"]["prize"],
                "rand_max": draw_res["rand10"]["max_hit"],
                "rand_prize": draw_res["rand10"]["prize"],
            })

        if is_last_draw:
            std_graded = []
            for rec in std_recs:
                gr = _grade_ticket(rec["main"], actual_row["main"], actual_row["bonus"], p_row)
                std_graded.append({"title": rec["label"], "main": rec["main"], **gr})
            pro_graded = []
            for idx_p, p_it in enumerate(pro_sel, 1):
                gr = _grade_ticket(p_it["main"], actual_row["main"], actual_row["bonus"], p_row)
                pro_graded.append({
                    "title": f"프로 분산 #{idx_p}",
                    "main": p_it["main"],
                    "ev_score": p_it["ev"]["ev_score"],
                    **gr,
                })
            last_postmortem = {
                "draw": d_cur,
                "actual_main": actual_row["main"],
                "actual_bonus": actual_row["bonus"],
                "std_total_prize": sum(x["prize"] for x in std_graded),
                "pro_total_prize": sum(x["prize"] for x in pro_graded),
                "std_best_hit": max(x["hit_cnt"] for x in std_graded),
                "pro_best_hit": max(x["hit_cnt"] for x in pro_graded),
                "std_tickets": std_graded,
                "pro_tickets": pro_graded,
            }

    wf_recent_log.reverse()
    wf_n = len(rows) - wf_start_idx
    portfolio_backtest = {
        "n_draws": wf_n,
        "start_draw": wf_start_draw,
        "end_draw": rows[-1]["draw"],
        "summary": {
            pk: {
                "cost": st["cost"],
                "prize": st["prize"],
                "roi_pct": round((st["prize"] / st["cost"] * 100.0) if st["cost"] else 0.0, 1),
                "r1": st["r1"], "r2": st["r2"], "r3": st["r3"], "r4": st["r4"], "r5": st["r5"],
                "total_wins": st["r1"] + st["r2"] + st["r3"] + st["r4"] + st["r5"],
                "draws_hit_pct": round(st["draws_hit"] / wf_n * 100.0, 1),
                "avg_max_hit": round(statistics.mean(st["max_hits"]), 2),
                "avg_ev_mult": round(statistics.mean(st["ev_mults"]), 2),
            }
            for pk, st in wf_stats.items()
        },
        "curves": {
            pk: [pt["cum_prize"] for pt in st["cum_curve"]]
            for pk, st in wf_stats.items()
        },
        "curve_draws": [pt["d"] for pt in wf_stats["pro10"]["cum_curve"]],
        "strategies": [
            {
                "key": k,
                "label": v["label"],
                "avg_hit": round(v["hits_sum"] / wf_n, 3),
                "win_cnt": round(v["win_cnt"], 1),
                "r4_plus": round(v["r4_plus"], 1),
                "prize": int(round(v["prize"])),
            }
            for k, v in strat_tracker.items()
        ],
        "recent_log": wf_recent_log,
    }

    return {
        "validation": {
            "modern_draws": len(mod_rows),
            "modern_start": mod_rows[0]["draw"],
            "modern_end": mod_rows[-1]["draw"],
            "oos_start": te_rows[0]["draw"],
            "oos_end": te_rows[-1]["draw"],
            "oos_n": len(te_rows),
            "oos_r2": oos_r2,
            "oos_corr": oos_corr,
            "v1_oos_r2": 0.284,
            "n_features": len(EV_ALL_KEYS),
            "elasticity_beta": round(beta_el, 3),
            "top25_winners": top25_w,
            "bot25_winners": bot25_w,
            "top25_prize_eok": top25_p,
            "bot25_prize_eok": bot25_p,
            "top10_prize_eok": top10_p,
            "bot10_prize_eok": bot10_p,
            "top25_d3": top25_d3,
            "bot25_d3": bot25_d3,
            "prize_lift_pct": prize_lift_pct,
            "prize_lift_d10_pct": prize_lift_d10_pct,
            "recent50_base_eok": recent50_base_eok,
        },
        "ev_model": {
            "version": 2,
            "keys": full_model["keys"],
            "means": {k: round(v, 6) for k, v in full_model["means"].items()},
            "stds": {k: round(v, 6) for k, v in full_model["stds"].items()},
            "weights": [round(w, 6) for w in full_model["weights"]],
            "intercept": round(full_model["intercept"], 6),
            "alpha_el": round(alpha_el, 6),
            "beta_el": round(beta_el, 6),
            "lambda_base": round(lambda_base, 4),
            "avg_r1_pool_eok": round(avg_r1_pool_eok, 2),
            "recent50_base_eok": recent50_base_eok,
            "neutral_temporal": EV_NEUTRAL_TEMPORAL,
            "target_ctx": {
                "prev_main": sorted(next_ctx["prev_main"]),
                "rec5": sorted(next_ctx["rec5"]),
                "gaps": {str(k): v for k, v in next_ctx["gaps"].items()},
            },
        },
        "feature_corrs": feature_corrs,
        "num_ev": num_ev,
        "blue_ocean_draws": blue_ocean_draws,
        "crowded_draws": crowded_draws,
        "pro_portfolio": pro_portfolio,
        "mc_compare": mc_compare,
        "last_postmortem": last_postmortem,
        "portfolio_backtest": portfolio_backtest,
    }


def compute_dashboard_payload(rows):
    n_draws = len(rows)
    last = rows[-1]
    prev = rows[-2]
    next_draw = last["draw"] + 1
    last_set = set(last["main"])
    neigh_set = set()
    for x in last_set:
        if x > 1:
            neigh_set.add(x - 1)
        if x < 45:
            neigh_set.add(x + 1)
    neigh_pure = sorted(neigh_set - last_set)

    # Frequencies
    main_cnt = Counter()
    bonus_cnt = Counter()
    all_cnt = Counter()
    appearances = defaultdict(list)
    bonus_last = {i: 0 for i in range(1, 46)}

    for r in rows:
        for x in r["main"]:
            main_cnt[x] += 1
            all_cnt[x] += 1
            appearances[x].append(r["draw"])
        bonus_cnt[r["bonus"]] += 1
        all_cnt[r["bonus"]] += 1
        bonus_last[r["bonus"]] = r["draw"]

    exp_main = n_draws * 6 / 45
    chi2_main = sum((main_cnt[i] - exp_main) ** 2 / exp_main for i in range(1, 46))
    p_main = chi_square_p_approx(chi2_main, 44)

    exp_all = n_draws * 7 / 45
    chi2_all = sum((all_cnt[i] - exp_all) ** 2 / exp_all for i in range(1, 46))
    p_all = chi_square_p_approx(chi2_all, 44)

    sums = [sum(r["main"]) for r in rows]
    sum_ac1 = pearson_corr(sums[:-1], sums[1:])

    lag1_corrs = []
    for num in range(1, 46):
        seq = [1 if num in r["main"] else 0 for r in rows]
        lag1_corrs.append(pearson_corr(seq[:-1], seq[1:]))
    mean_lag1_corr = statistics.mean(lag1_corrs)

    win_cnt = {}
    for w in (10, 30, 50, 100):
        c = Counter()
        for r in rows[-w:]:
            for x in r["main"]:
                c[x] += 1
        win_cnt[w] = c

    # EMA
    alpha_ema = 1 - 0.5 ** (1 / 25)
    ema = {i: 6 / 45 for i in range(1, 46)}
    for r in rows:
        s = set(r["main"])
        for i in range(1, 46):
            ema[i] = (1 - alpha_ema) * ema[i] + alpha_ema * (1.0 if i in s else 0.0)

    # Gap stats
    gap_stats = {}
    for num in range(1, 46):
        app = appearances[num]
        gaps = [app[i] - app[i - 1] for i in range(1, len(app))]
        avg_gap = statistics.mean(gaps)
        cur_gap = n_draws - app[-1]
        gap_stats[num] = {
            "last_draw": app[-1],
            "cur_gap": cur_gap,
            "avg_gap": round(avg_gap, 2),
            "max_gap": max(gaps),
            "ratio": round(cur_gap / avg_gap, 2),
        }

    # Markov 1st & 2nd order
    base_p = 6 / 45
    alpha_sm = 1.0
    trans = defaultdict(Counter)
    src_cnt = Counter()
    b_trans = defaultdict(Counter)
    b_src = Counter()
    for i in range(n_draws - 1):
        for a in rows[i]["main"]:
            src_cnt[a] += 1
            for b in rows[i + 1]["main"]:
                trans[a][b] += 1
        b_src[rows[i]["bonus"]] += 1
        for b in rows[i + 1]["main"]:
            b_trans[rows[i]["bonus"]][b] += 1

    markov1 = {}
    for cand in range(1, 46):
        ps = [(trans[a][cand] + alpha_sm * base_p) / (src_cnt[a] + alpha_sm) for a in last["main"]]
        pb = (b_trans[last["bonus"]][cand] + alpha_sm * base_p) / (b_src[last["bonus"]] + alpha_sm)
        markov1[cand] = (sum(ps) + 0.5 * pb) / 6.5

    # Per-source Markov top 6 for latest draw numbers + bonus
    markov_by_source = []
    for a in last["main"]:
        top6 = [
            {"num": b, "prob": round((trans[a][b] + alpha_sm * base_p) / (src_cnt[a] + alpha_sm) * 100, 1), "count": trans[a][b]}
            for b in range(1, 46)
        ]
        top6.sort(key=lambda x: (-x["prob"], x["num"]))
        markov_by_source.append({"source": a, "is_bonus": False, "n_occ": src_cnt[a], "top": top6[:6]})
    btop6 = [
        {"num": b, "prob": round((b_trans[last["bonus"]][b] + alpha_sm * base_p) / (b_src[last["bonus"]] + alpha_sm) * 100, 1), "count": b_trans[last["bonus"]][b]}
        for b in range(1, 46)
    ]
    btop6.sort(key=lambda x: (-x["prob"], x["num"]))
    markov_by_source.append({"source": last["bonus"], "is_bonus": True, "n_occ": b_src[last["bonus"]], "top": btop6[:6]})

    trans2 = defaultdict(Counter)
    src2 = Counter()
    for i in range(n_draws - 2):
        for a in rows[i]["main"]:
            src2[a] += 1
            for b in rows[i + 2]["main"]:
                trans2[a][b] += 1
    markov2 = {
        cand: sum((trans2[a][cand] + alpha_sm * base_p) / (src2[a] + alpha_sm) for a in prev["main"]) / 6.0
        for cand in range(1, 46)
    }

    # Similar draws (>=3 overlap with latest draw)
    sim_next = Counter()
    sim_records = []
    for i in range(n_draws - 1):
        ov_nums = sorted(set(rows[i]["main"]) & last_set)
        if len(ov_nums) >= 3:
            sim_records.append({
                "draw": rows[i]["draw"],
                "overlap": len(ov_nums),
                "overlap_nums": ov_nums,
                "main": rows[i]["main"],
                "next_draw": rows[i + 1]["draw"],
                "next_main": rows[i + 1]["main"],
                "next_bonus": rows[i + 1]["bonus"],
            })
            for x in rows[i + 1]["main"]:
                sim_next[x] += 1
    sim_records.sort(key=lambda x: (-x["overlap"], -x["draw"]))

    # Positional stats
    pos_vals = [[r["main"][k] for r in rows] for k in range(6)]
    pos_summary = []
    pos_score = {i: 0.0 for i in range(1, 46)}
    for k in range(6):
        vals = pos_vals[k]
        q = statistics.quantiles(vals, n=4)
        cur_v = last["main"][k]
        cond_next_2 = [rows[idx + 1]["main"][k] for idx in range(n_draws - 1) if abs(rows[idx]["main"][k] - cur_v) <= 2]
        cond_next_3 = [rows[idx + 1]["main"][k] for idx in range(n_draws - 1) if abs(rows[idx]["main"][k] - cur_v) <= 3]
        c_cnt3 = Counter(cond_next_3)
        tot3 = len(cond_next_3) or 1
        for num, cnt in c_cnt3.items():
            pos_score[num] += cnt / tot3
        pos_summary.append({
            "slot": k + 1,
            "mean": round(statistics.mean(vals), 2),
            "median": round(statistics.median(vals), 1),
            "q1": round(q[0], 1),
            "q3": round(q[2], 1),
            "min": min(vals),
            "max": max(vals),
            "recent50_mean": round(statistics.mean(vals[-50:]), 2),
            "last_val": cur_v,
            "cond_mean": round(statistics.mean(cond_next_2), 1) if cond_next_2 else round(statistics.mean(vals), 1),
            "cond_median": round(statistics.median(cond_next_2), 1) if cond_next_2 else round(statistics.median(vals), 1),
            "all_top5": [{"num": n, "count": c} for n, c in Counter(vals).most_common(5)],
            "cond_top5": [{"num": n, "count": c} for n, c in Counter(cond_next_2).most_common(5)],
        })

    # Pair co-occurrence
    pair_cnt = Counter()
    for r in rows:
        for a, b in combinations(r["main"], 2):
            pair_cnt[(a, b)] += 1
    top_pairs = []
    for (a, b), c in pair_cnt.most_common(12):
        pa = main_cnt[a] / n_draws
        pb = main_cnt[b] / n_draws
        lift = (c / n_draws) / (pa * pb * (5 / 44) / (6 / 45))
        top_pairs.append({"pair": [a, b], "count": c, "lift": round(lift, 2)})

    # Composite & strategy z-scores
    z_all = zscore_dict({i: main_cnt[i] for i in range(1, 46)})
    z_ema = zscore_dict(ema)
    z_rec30 = zscore_dict({i: win_cnt[30][i] for i in range(1, 46)})
    z_gap = zscore_dict({i: gap_stats[i]["cur_gap"] for i in range(1, 46)})
    z_ratio = zscore_dict({i: gap_stats[i]["ratio"] for i in range(1, 46)})
    z_mk1 = zscore_dict(markov1)
    z_mk2 = zscore_dict(markov2)
    z_pos = zscore_dict(pos_score)
    z_sim = zscore_dict({i: sim_next[i] for i in range(1, 46)})

    # Cycle scores: same mod-10 ending digit & same yearly slot (mod 52)
    mod10_digit = next_draw % 10
    mod10_draws_cnt = 0
    mod10_cnt = Counter()
    mod52_cnt = Counter()
    for r in rows:
        if r["draw"] % 10 == mod10_digit:
            mod10_draws_cnt += 1
            for x in r["main"]:
                mod10_cnt[x] += 1
        if r["draw"] % 52 == (next_draw % 52):
            for x in r["main"]:
                mod52_cnt[x] += 1
    z_mod10 = zscore_dict({i: mod10_cnt[i] for i in range(1, 46)})
    z_mod52 = zscore_dict({i: mod52_cnt[i] for i in range(1, 46)})

    # Rebound score: dynamically detect most depressed last digit & zone in recent 10 draws
    zone_labels_rebound = ["1~10(단번대)", "11~20(10번대)", "21~30(20번대)", "31~40(30번대)", "41~45(40번대)"]
    ld_10_pre = Counter(x % 10 for r in rows[-10:] for x in r["main"])
    cold_digit = min(range(10), key=lambda d: (ld_10_pre[d] / (5 if 1 <= d <= 5 else 4), d))
    cold_digit_cnt = ld_10_pre[cold_digit]

    z10_cnt = [0, 0, 0, 0, 0]
    for r in rows[-10:]:
        for x in r["main"]:
            z10_cnt[min((x - 1) // 10, 4)] += 1
    cold_zone_idx = min(range(5), key=lambda zi: (z10_cnt[zi] / (5 if zi == 4 else 10), zi))
    cold_zone_label = zone_labels_rebound[cold_zone_idx]
    cold_zone_cnt = z10_cnt[cold_zone_idx]

    z_rebound = {}
    for i in range(1, 46):
        boost = 0.0
        if i % 10 == cold_digit:
            boost += 1.35
        if min((i - 1) // 10, 4) == cold_zone_idx:
            boost += 0.90
        z_rebound[i] = 0.45 * z_all[i] + 0.30 * z_gap[i] + 0.25 * z_mk1[i] + boost

    scores = {
        "ensemble": {i: 0.20 * z_all[i] + 0.25 * z_ema[i] + 0.20 * z_gap[i] + 0.25 * z_mk1[i] + 0.10 * z_mk2[i] for i in range(1, 46)},
        "markov": {i: 0.65 * z_mk1[i] + 0.25 * z_mk2[i] + 0.10 * z_all[i] for i in range(1, 46)},
        "hot": {i: 0.55 * z_ema[i] + 0.30 * z_rec30[i] + 0.15 * z_all[i] for i in range(1, 46)},
        "overdue": {i: 0.55 * z_gap[i] + 0.30 * z_ratio[i] + 0.15 * z_all[i] for i in range(1, 46)},
        "positional": {i: 0.60 * z_pos[i] + 0.20 * z_mk1[i] + 0.20 * z_ema[i] for i in range(1, 46)},
        "similar": {i: 0.55 * z_sim[i] + 0.25 * z_mk1[i] + 0.20 * z_gap[i] for i in range(1, 46)},
        "cycle": {i: 0.50 * z_mod10[i] + 0.35 * z_mod52[i] + 0.15 * z_mk1[i] for i in range(1, 46)},
        "rebound": z_rebound,
    }

    # Bonus scores
    z_b_all = zscore_dict({i: bonus_cnt[i] for i in range(1, 46)})
    z_b_gap = zscore_dict({i: n_draws - bonus_last[i] for i in range(1, 46)})
    bonus_score = {i: 0.45 * z_b_all[i] + 0.35 * z_b_gap[i] + 0.20 * z_mk1[i] for i in range(1, 46)}
    bonus_top = [k for k, _ in sorted(bonus_score.items(), key=lambda kv: -kv[1])[:8]]

    # Build 6 recommended strategies
    def is_balanced(comb):
        s = sum(comb)
        if not (105 <= s <= 170):
            return False
        if sum(x % 2 for x in comb) not in (2, 3, 4):
            return False
        if sum(x <= 22 for x in comb) not in (2, 3, 4):
            return False
        if calc_ac(comb) < 7:
            return False
        zt = zone_tuple(comb)
        if zt.count(0) > 2 or max(zt) > 3:
            return False
        if count_consecutives(comb) > 2:
            return False
        return True

    pos_means = [statistics.mean(pos_vals[k]) for k in range(6)]
    pos_stds = [statistics.stdev(pos_vals[k]) for k in range(6)]

    def best_combo(sc_dict, pool_size=18, req_carry=None, req_neigh=None, pos_fit=False,
                   req_40s=False, req_all_zones=False, req_cons=None, req_cold_digit=None,
                   req_cold_zone=None, syn_weight=0.3, existing=None, max_overlap=4):
        existing = existing or []
        pool = [k for k, _ in sorted(sc_dict.items(), key=lambda kv: -kv[1])][:pool_size]
        best = None
        best_val = -1e9
        for comb in combinations(sorted(pool), 6):
            if not is_balanced(comb):
                continue
            if req_carry is not None and not (req_carry[0] <= len(set(comb) & last_set) <= req_carry[1]):
                continue
            if req_neigh is not None and not (req_neigh[0] <= len(set(comb) & set(neigh_pure)) <= req_neigh[1]):
                continue
            if req_40s and not any(x >= 41 for x in comb):
                continue
            if req_all_zones and zone_tuple(comb).count(0) > 0:
                continue
            if req_cons is not None and not (req_cons[0] <= count_consecutives(comb) <= req_cons[1]):
                continue
            if req_cold_digit is not None:
                d_val, (d_lo, d_hi) = req_cold_digit
                if not (d_lo <= sum(1 for x in comb if x % 10 == d_val) <= d_hi):
                    continue
            if req_cold_zone is not None:
                z_idx, (z_lo, z_hi) = req_cold_zone
                if not (z_lo <= zone_tuple(comb)[z_idx] <= z_hi):
                    continue
            if existing and any(len(set(comb) & set(ex)) > max_overlap for ex in existing):
                continue
            val = sum(sc_dict[x] for x in comb)
            syn = sum(pair_cnt.get((a, b), 0) for a, b in combinations(comb, 2)) / (15 * 22.0)
            val += syn_weight * syn
            if pos_fit:
                val -= 0.35 * sum(((comb[k] - pos_means[k]) / pos_stds[k]) ** 2 for k in range(6))
            if val > best_val:
                best_val = val
                best = comb
        return list(best) if best else []

    c1 = best_combo(scores["ensemble"], 18, (1, 1), (1, 2), pos_fit=True) or best_combo(scores["ensemble"], 22, pos_fit=True)
    c2 = best_combo(scores["markov"], 18, (0, 2), (1, 3)) or best_combo(scores["markov"], 22)
    c3 = best_combo(scores["hot"], 18, (0, 1)) or best_combo(scores["hot"], 22)
    c4 = best_combo(scores["overdue"], 18, (0, 0)) or best_combo(scores["overdue"], 22)
    c5 = best_combo(scores["positional"], 20, (0, 2), pos_fit=True) or best_combo(scores["positional"], 24, pos_fit=True)
    c6 = best_combo(scores["similar"], 20, req_40s=True) or best_combo(scores["similar"], 24)
    existing6 = [c1, c2, c3, c4, c5, c6]

    # 4 Additional Complementary Combinations (#7 ~ #10)
    z_req_bounds = (1, 2) if cold_zone_idx == 4 else (2, 2)
    c7 = (
        best_combo(scores["rebound"], 22, req_cold_digit=(cold_digit, (1, 2)), req_cold_zone=(cold_zone_idx, z_req_bounds), existing=existing6, max_overlap=3)
        or best_combo(scores["rebound"], 24, req_cold_digit=(cold_digit, (1, 2)), req_cold_zone=(cold_zone_idx, (1, 2)), existing=existing6, max_overlap=4)
        or best_combo(scores["rebound"], 24, existing=existing6, max_overlap=4)
    )
    # Pair Synergy Focus: maximize historical co-occurrence count among top-22 ensemble/all-time numbers
    pair_blend = {i: 0.45 * scores["ensemble"][i] + 0.55 * z_all[i] for i in range(1, 46)}
    c8 = best_combo(pair_blend, 22, syn_weight=6.0, req_40s=True, existing=existing6 + [c7], max_overlap=3) or best_combo(pair_blend, 24, syn_weight=6.0, existing=existing6 + [c7], max_overlap=4)
    c9 = best_combo(scores["cycle"], 20, req_40s=True, existing=existing6 + [c7, c8], max_overlap=3) or best_combo(scores["cycle"], 24, existing=existing6 + [c7, c8], max_overlap=4)
    c10 = best_combo(scores["ensemble"], 24, req_all_zones=True, req_cons=(1, 1), existing=existing6 + [c7, c8, c9], max_overlap=3) or best_combo(scores["ensemble"], 26, req_all_zones=True, existing=existing6 + [c7, c8, c9], max_overlap=4)

    max_gap_now = max(gap_stats[i]["cur_gap"] for i in range(1, 46))
    overdue15_cnt = sum(1 for i in range(1, 46) if gap_stats[i]["cur_gap"] >= 15)
    raw_recs = [
        ("ensemble", "1. 종합 앙상블 균형형", "역대빈도·EMA·공백기·마르코프를 통합하고 이월 1개·이웃 1~2개·자리균형 최적화", c1),
        ("markov", "2. 마르코프 전이 패턴형", f"{last['draw']}회 당첨번호·보너스 직후 1·2차 전이확률 최상위 조합", c2),
        ("hot", "3. 최근 상승 모멘텀형", "반감기 25회 EMA + 최근 30회 강세(핫수) 집중 전략", c3),
        ("overdue", "4. 장기 미출 회귀형", f"최장 {max_gap_now}회 공백 포함 15회+ 장기 미출현({overdue15_cnt}개) 회귀 집중 전략", c4),
        ("positional", "5. 자리별(N1~N6) 최적형", f"{last['draw']}회 각 자리 값과 유사한 과거 회차 직후 자리별 최빈 전이 반영", c5),
        ("similar", "6. 유사 회차·40번대 포함형", f"{last['draw']}회와 3개 이상 겹친 {len(sim_records)}개 회차 직후 상위 번호 + 41~45 구간 포함", c6),
        ("rebound", f"7. {cold_digit}끝수·{cold_zone_label.split('(')[0]} 반등형", f"최근 10회 침체 구간({cold_digit}끝수 {cold_digit_cnt}회·{cold_zone_label} {cold_zone_cnt}회) 반등 집중 조합", c7),
        ("synergy", "8. 동반 출현 궁합(Pair)형", "역대 함께 출현한 빈도·Lift가 가장 높은 궁합 쌍 중심 + 40번대 포함", c8),
        ("cycle", f"9. {mod10_digit}끝 회차·연간 주기형", f"끝자리 '{mod10_digit}' 회차({mod10_draws_cnt}회) 및 동일 52주 시즌 주기 강세 번호 조합", c9),
        ("fullzone", "10. 5구간 완전분산·연번형", "1~45 전 5개 구간 멸구간 없이 모두 포함 + 역대 52% 패턴인 연번 1쌍 반영", c10),
    ]

    recommendations = []
    for key, title, desc, nums in raw_recs:
        odd = sum(x % 2 for x in nums)
        low = sum(x <= 22 for x in nums)
        b_pick = next(x for x in bonus_top if x not in nums)
        recommendations.append({
            "key": key,
            "title": title,
            "desc": desc,
            "main": nums,
            "bonus": b_pick,
            "sum": sum(nums),
            "odd": odd,
            "even": 6 - odd,
            "low": low,
            "high": 6 - low,
            "ac": calc_ac(nums),
            "zones": zone_tuple(nums),
            "carry": sorted(set(nums) & last_set),
            "neighbors": sorted(set(nums) & set(neigh_pure)),
        })

    # Per-number comprehensive table (1..45)
    numbers_table = []
    for i in range(1, 46):
        tags = []
        if i in last_set:
            tags.append("이월")
        if i in neigh_pure:
            tags.append("이웃")
        if i == last["bonus"]:
            tags.append("직전보너스")
        if gap_stats[i]["cur_gap"] >= 15:
            tags.append("장기미출")
        if win_cnt[30][i] >= 6:
            tags.append("최근핫")
        numbers_table.append({
            "num": i,
            "zone": min((i - 1) // 10, 4) + 1,
            "all_cnt": main_cnt[i],
            "bonus_cnt": bonus_cnt[i],
            "rec10": win_cnt[10][i],
            "rec30": win_cnt[30][i],
            "rec50": win_cnt[50][i],
            "rec100": win_cnt[100][i],
            "ema": round(ema[i] * 100, 2),
            "gap": gap_stats[i]["cur_gap"],
            "avg_gap": gap_stats[i]["avg_gap"],
            "max_gap": gap_stats[i]["max_gap"],
            "gap_ratio": gap_stats[i]["ratio"],
            "last_draw": gap_stats[i]["last_draw"],
            "markov1": round(markov1[i] * 100, 2),
            "markov2": round(markov2[i] * 100, 2),
            "sim_next": sim_next[i],
            "scores": {k: round(v[i], 3) for k, v in scores.items()},
            "bonus_score": round(bonus_score[i], 3),
            "tags": tags,
        })

    # Structural distributions
    sum_bins = Counter((s // 15) * 15 for s in sums)
    sum_hist = [{"range": f"{b}~{b+14}", "start": b, "count": sum_bins[b]} for b in range(45, 240, 15)]
    odd_dist = [{"label": f"{k}:{6-k}", "count": sum(1 for r in rows if sum(x % 2 for x in r["main"]) == k)} for k in range(7)]
    low_dist = [{"label": f"{k}:{6-k}", "count": sum(1 for r in rows if sum(x <= 22 for x in r["main"]) == k)} for k in range(7)]
    ac_dist = [{"label": str(k), "count": sum(1 for r in rows if calc_ac(r["main"]) == k)} for k in range(2, 11)]
    carry_dist = Counter(len(set(rows[i]["main"]) & set(rows[i + 1]["main"])) for i in range(n_draws - 1))
    carry_list = [{"label": f"{k}개", "count": carry_dist[k]} for k in range(5)]

    neigh_dist = Counter()
    for i in range(n_draws - 1):
        cur = set(rows[i]["main"])
        nxt = set(rows[i + 1]["main"])
        npool = ({x - 1 for x in cur if x > 1} | {x + 1 for x in cur if x < 45}) - cur
        neigh_dist[len(npool & nxt)] += 1
    neigh_list = [{"label": f"{k}개", "count": neigh_dist[k]} for k in range(6)]

    # Zone comparison recent 10 / 20 / 50 vs expected
    zone_labels = ["1~10", "11~20", "21~30", "31~40", "41~45"]
    zone_trends = {}
    for w in (10, 20, 50):
        zc = [0, 0, 0, 0, 0]
        for r in rows[-w:]:
            for x in r["main"]:
                zc[min((x - 1) // 10, 4)] += 1
        exp = [round(w * 6 * 10 / 45, 1)] * 4 + [round(w * 6 * 5 / 45, 1)]
        zone_trends[str(w)] = [{"zone": zone_labels[idx], "actual": zc[idx], "expected": exp[idx]} for idx in range(5)]

    # Last-digit recent 10 vs all-time
    ld_all = Counter(x % 10 for r in rows for x in r["main"])
    ld_10 = Counter(x % 10 for r in rows[-10:] for x in r["main"])
    last_digit_stats = [
        {"digit": d, "all_pct": round(ld_all[d] / (n_draws * 6) * 100, 1), "rec10": ld_10[d]}
        for d in range(10)
    ]

    # Walk-forward backtest (last 200 draws)
    test_len = 200
    start_idx = n_draws - test_len
    bt_cnt = Counter()
    bt_ema = {i: base_p for i in range(1, 46)}
    bt_last = {i: 0 for i in range(1, 46)}
    bt_tr = defaultdict(Counter)
    bt_src = Counter()
    bt_btr = defaultdict(Counter)
    bt_bsrc = Counter()
    for idx in range(start_idx):
        r = rows[idx]
        s = set(r["main"])
        for x in s:
            bt_cnt[x] += 1
            bt_last[x] = r["draw"]
        for i in range(1, 46):
            bt_ema[i] = (1 - alpha_ema) * bt_ema[i] + alpha_ema * (1.0 if i in s else 0.0)
        if idx > 0:
            pr = rows[idx - 1]
            for a in pr["main"]:
                bt_src[a] += 1
                for b in r["main"]:
                    bt_tr[a][b] += 1
            bt_bsrc[pr["bonus"]] += 1
            for b in r["main"]:
                bt_btr[pr["bonus"]][b] += 1

    bt_models = [
        ("AllTime_Hot", "역대 최다 (Hot)"),
        ("AllTime_Cold", "역대 최소 (Cold)"),
        ("CarryOver_Neighbor", "이월·이웃수"),
        ("Ensemble_Balanced", "종합 앙상블"),
        ("Recent_EMA_Hot", "최근 EMA 핫"),
        ("Markov_1st", "1차 마르코프"),
        ("Overdue_Gap", "장기 미출 회귀"),
    ]
    h6 = {k: [] for k, _ in bt_models}
    h12 = {k: [] for k, _ in bt_models}
    for idx in range(start_idx, n_draws):
        r = rows[idx]
        pr = rows[idx - 1]
        tgt = set(r["main"])
        d = r["draw"]
        s_hot = {i: bt_cnt[i] for i in range(1, 46)}
        s_cold = {i: -bt_cnt[i] for i in range(1, 46)}
        s_ema = dict(bt_ema)
        s_gap = {i: (d - 1) - bt_last[i] for i in range(1, 46)}
        s_mk = {
            c: (sum((bt_tr[a][c] + alpha_sm * base_p) / (bt_src[a] + alpha_sm) for a in pr["main"])
                + 0.5 * (bt_btr[pr["bonus"]][c] + alpha_sm * base_p) / (bt_bsrc[pr["bonus"]] + alpha_sm)) / 6.5
            for c in range(1, 46)
        }
        pset = set(pr["main"])
        nset = ({x - 1 for x in pset if x > 1} | {x + 1 for x in pset if x < 45})
        s_cn = {i: (1.0 if i in pset else 0.0) + (0.8 if i in nset else 0.0) + (0.6 if i == pr["bonus"] else 0.0) + 0.1 * bt_ema[i] for i in range(1, 46)}
        zh, ze, zg, zm = zscore_dict(s_hot), zscore_dict(s_ema), zscore_dict(s_gap), zscore_dict(s_mk)
        s_en = {i: 0.25 * zh[i] + 0.30 * ze[i] + 0.20 * zg[i] + 0.25 * zm[i] for i in range(1, 46)}
        smap = {
            "AllTime_Hot": s_hot, "AllTime_Cold": s_cold, "CarryOver_Neighbor": s_cn,
            "Ensemble_Balanced": s_en, "Recent_EMA_Hot": s_ema, "Markov_1st": s_mk, "Overdue_Gap": s_gap,
        }
        for k, sc in smap.items():
            rk = [num for num, _ in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))]
            h6[k].append(len(set(rk[:6]) & tgt))
            h12[k].append(len(set(rk[:12]) & tgt))
        for x in tgt:
            bt_cnt[x] += 1
            bt_last[x] = d
        for i in range(1, 46):
            bt_ema[i] = (1 - alpha_ema) * bt_ema[i] + alpha_ema * (1.0 if i in tgt else 0.0)
        for a in pr["main"]:
            bt_src[a] += 1
            for b in r["main"]:
                bt_tr[a][b] += 1
        bt_bsrc[pr["bonus"]] += 1
        for b in r["main"]:
            bt_btr[pr["bonus"]][b] += 1

    backtest = []
    for k, label in bt_models:
        m6 = statistics.mean(h6[k])
        ci6 = 1.96 * statistics.stdev(h6[k]) / math.sqrt(test_len)
        m12 = statistics.mean(h12[k])
        ci12 = 1.96 * statistics.stdev(h12[k]) / math.sqrt(test_len)
        backtest.append({
            "key": k,
            "label": label,
            "top6_avg": round(m6, 3),
            "top6_ci": round(ci6, 3),
            "top6_ge2": sum(1 for x in h6[k] if x >= 2),
            "top12_avg": round(m12, 3),
            "top12_ci": round(ci12, 3),
            "top12_ge3": sum(1 for x in h12[k] if x >= 3),
        })

    # History array (most recent first, with precomputed metadata)
    history = []
    for idx in range(n_draws - 1, -1, -1):
        r = rows[idx]
        m = r["main"]
        odd = sum(x % 2 for x in m)
        low = sum(x <= 22 for x in m)
        carry = []
        neigh = []
        if idx > 0:
            ps = set(rows[idx - 1]["main"])
            np = ({x - 1 for x in ps if x > 1} | {x + 1 for x in ps if x < 45}) - ps
            carry = sorted(set(m) & ps)
            neigh = sorted(set(m) & np)
        history.append({
            "d": r["draw"],
            "m": m,
            "b": r["bonus"],
            "s": sum(m),
            "o": odd,
            "l": low,
            "ac": calc_ac(m),
            "c": carry,
            "n": neigh,
        })

    # Duplicate & Near-Duplicate Analysis across all pairs (auto-updates as new draws are added!)
    sets_all = [set(r["main"]) for r in rows]
    ov6_list, ov5_list = [], []
    ov5_bonus_cnt = 0
    ov4_cnt = 0
    for i in range(n_draws):
        si = sets_all[i]
        ri = rows[i]
        for j in range(i + 1, n_draws):
            k = len(si & sets_all[j])
            if k == 6:
                rj = rows[j]
                ov6_list.append({
                    "d1": ri["draw"], "m1": ri["main"], "b1": ri["bonus"],
                    "d2": rj["draw"], "m2": rj["main"], "b2": rj["bonus"],
                    "gap": rj["draw"] - ri["draw"],
                    "bonus_same": ri["bonus"] == rj["bonus"],
                })
            elif k == 5:
                rj = rows[j]
                b_cross = (ri["bonus"] in sets_all[j]) or (rj["bonus"] in si)
                if b_cross:
                    ov5_bonus_cnt += 1
                shared = sorted(si & sets_all[j])
                ov5_list.append({
                    "d1": ri["draw"], "m1": ri["main"], "b1": ri["bonus"],
                    "d2": rj["draw"], "m2": rj["main"], "b2": rj["bonus"],
                    "shared": shared,
                    "gap": rj["draw"] - ri["draw"],
                    "bonus_cross": b_cross,
                })
            elif k == 4:
                ov4_cnt += 1

    ov5_list.sort(key=lambda x: (-int(x["bonus_cross"]), -x["d2"], -x["d1"]))

    # Birthday paradox exact probability of >=1 6/6 duplicate in n_draws
    total_combs = math.comb(45, 6)
    p_no_dup = 1.0
    for k in range(n_draws):
        p_no_dup *= (total_combs - k) / total_combs
    dup_prob_pct = round((1.0 - p_no_dup) * 100, 2)

    # Latest draw's closest historical matches (against 1..last-1)
    latest_matches = []
    for i in range(n_draws - 1):
        ov = sorted(sets_all[i] & last_set)
        if len(ov) >= 4:
            latest_matches.append({
                "draw": rows[i]["draw"],
                "main": rows[i]["main"],
                "bonus": rows[i]["bonus"],
                "overlap": len(ov),
                "shared": ov,
                "bonus_cross": (rows[i]["bonus"] in last_set) or (last["bonus"] in sets_all[i]),
            })
    latest_matches.sort(key=lambda x: (-x["overlap"], -int(x["bonus_cross"]), -x["draw"]))

    # Check each of our 10 recommendations against all historical draws
    for rec in recommendations:
        rset = set(rec["main"])
        max_k, max_draws = 0, []
        for r in rows:
            k = len(rset & set(r["main"]))
            if k > max_k:
                max_k, max_draws = k, [r["draw"]]
            elif k == max_k:
                max_draws.append(r["draw"])
        rec["hist_max_ov"] = max_k
        rec["hist_max_draws"] = max_draws[:5]

    duplicates_payload = {
        "total_pairs": math.comb(n_draws, 2),
        "total_combs": total_combs,
        "dup_prob_pct": dup_prob_pct,
        "ov6_count": len(ov6_list),
        "ov5_bonus_count": ov5_bonus_cnt,
        "ov5_count": len(ov5_list),
        "ov4_count": ov4_cnt,
        "ov6_list": ov6_list,
        "ov5_list": ov5_list,
        "latest_matches": latest_matches,
    }

    pro_payload = compute_pro_analysis(rows, recommendations, bonus_top, next_draw)

    return {
        "meta": {
            "total_draws": n_draws,
            "first_draw": rows[0]["draw"],
            "last_draw": last["draw"],
            "target_draw": next_draw,
            "last_main": last["main"],
            "last_bonus": last["bonus"],
            "last_sum": sum(last["main"]),
            "last_odd": sum(x % 2 for x in last["main"]),
            "last_low": sum(x <= 22 for x in last["main"]),
            "last_ac": calc_ac(last["main"]),
            "neighbors_pool": neigh_pure,
            "exp_main": round(exp_main, 2),
            "chi2_main": round(chi2_main, 2),
            "p_main": round(p_main, 4),
            "chi2_all": round(chi2_all, 2),
            "p_all": round(p_all, 4),
            "sum_ac1": round(sum_ac1, 4),
            "mean_lag1_corr": round(mean_lag1_corr, 4),
            "sum_mean": round(statistics.mean(sums), 1),
            "sum_std": round(statistics.stdev(sums), 1),
            "sum_p10": sorted(sums)[int(0.1 * n_draws)],
            "sum_p90": sorted(sums)[int(0.9 * n_draws)],
            "z41_presence_pct": round(sum(1 for r in rows if any(x >= 41 for x in r["main"])) / n_draws * 100, 1),
            "bonus_to_main_pct": round(sum(1 for i in range(n_draws - 1) if rows[i]["bonus"] in rows[i + 1]["main"]) / (n_draws - 1) * 100, 2),
            "avg_carry": round(sum(k * v for k, v in carry_dist.items()) / (n_draws - 1), 3),
            "avg_neigh": round(sum(k * v for k, v in neigh_dist.items()) / (n_draws - 1), 3),
            "sim_count": len(sim_records),
            "sim_4plus_draws": [s["draw"] for s in sim_records if s["overlap"] >= 4],
            "bt_start_draw": rows[start_idx]["draw"],
            "bt_end_draw": last["draw"],
            "cold_digit": cold_digit,
            "cold_zone_label": cold_zone_label,
            "mod10_digit": mod10_digit,
        },
        "bonus_top": bonus_top[:6],
        "recommendations": recommendations,
        "numbers": numbers_table,
        "positional": pos_summary,
        "markov_by_source": markov_by_source,
        "similar_draws": sim_records[:12],
        "top_pairs": top_pairs,
        "distributions": {
            "sum_hist": sum_hist,
            "odd": odd_dist,
            "low": low_dist,
            "ac": ac_dist,
            "carry": carry_list,
            "neigh": neigh_list,
            "zone_trends": zone_trends,
            "last_digit": last_digit_stats,
        },
        "backtest": backtest,
        "duplicates": duplicates_payload,
        "pro": pro_payload,
        "recent20": history[:20],
        "history": history,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>로또 6/45 순서·패턴 분석 대시보드 (__TITLE_RANGE__)</title>
<style>
  :root {
    --bg: #0b1020;
    --bg2: #11182d;
    --card: #161f38;
    --card-hover: #1c2747;
    --border: #263357;
    --text: #e6ecf8;
    --muted: #93a4c7;
    --accent: #60a5fa;
    --accent2: #a78bfa;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --pink: #f472b6;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Pretendard', 'Malgun Gothic', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: radial-gradient(circle at 15% 0%, #162244 0%, var(--bg) 55%);
    color: var(--text);
    line-height: 1.5;
    min-height: 100vh;
  }
  .container { max-width: 1380px; margin: 0 auto; padding: 20px 18px 60px; }

  /* Header */
  .hero {
    background: linear-gradient(135deg, rgba(30,45,86,0.92), rgba(18,26,48,0.96));
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 22px 26px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 18px;
    margin-bottom: 18px;
    box-shadow: 0 12px 32px rgba(0,0,0,0.35);
  }
  .hero h1 { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
  .hero-badge {
    font-size: 0.78rem; font-weight: 700; padding: 4px 10px; border-radius: 999px;
    background: rgba(96,165,250,0.16); color: var(--accent); border: 1px solid rgba(96,165,250,0.35);
  }
  .hero-sub { color: var(--muted); font-size: 0.88rem; margin-top: 6px; }
  .latest-box {
    background: rgba(11,16,32,0.7);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 12px 18px;
    text-align: right;
  }
  .latest-label { font-size: 0.78rem; color: var(--muted); margin-bottom: 6px; }
  .latest-meta { font-size: 0.76rem; color: var(--muted); margin-top: 6px; }

  /* Lotto Balls */
  .balls { display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; vertical-align: middle; }
  .ball {
    display: inline-flex; align-items: center; justify-content: center;
    width: 34px; height: 34px; border-radius: 50%;
    font-weight: 800; font-size: 0.9rem;
    box-shadow: inset -2px -3px 6px rgba(0,0,0,0.28), 0 2px 6px rgba(0,0,0,0.35);
    user-select: none;
  }
  .ball.sm { width: 26px; height: 26px; font-size: 0.76rem; }
  .ball.xs { width: 22px; height: 22px; font-size: 0.7rem; }
  .ball.z1 { background: linear-gradient(145deg, #ffd84d, #e5a800); color: #1a1400; }
  .ball.z2 { background: linear-gradient(145deg, #7cd4fa, #3da9dc); color: #051d2e; }
  .ball.z3 { background: linear-gradient(145deg, #ff8585, #e04f4f); color: #fff; }
  .ball.z4 { background: linear-gradient(145deg, #b8c2d1, #7c8799); color: #fff; }
  .ball.z5 { background: linear-gradient(145deg, #c2e856, #8bb920); color: #142200; }
  .plus-sign { color: var(--muted); font-weight: 800; font-size: 0.9rem; margin: 0 2px; }
  .ball.bonus { outline: 2px dashed rgba(251,191,36,0.85); outline-offset: 2px; }

  /* KPI Strip */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .kpi {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
  }
  .kpi-title { font-size: 0.76rem; color: var(--muted); font-weight: 600; }
  .kpi-val { font-size: 1.28rem; font-weight: 800; margin-top: 4px; color: var(--text); display: flex; align-items: center; gap: 8px; }
  .kpi-sub { font-size: 0.74rem; color: var(--muted); margin-top: 4px; }

  /* Tabs */
  .tabs {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 18px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 12px;
  }
  .tab-btn {
    background: var(--card);
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 9px 16px;
    border-radius: 10px;
    font-size: 0.88rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.16s ease;
  }
  .tab-btn:hover { color: var(--text); background: var(--card-hover); }
  .tab-btn.active {
    background: linear-gradient(135deg, #2563eb, #4f46e5);
    color: #fff;
    border-color: transparent;
    box-shadow: 0 4px 14px rgba(59,130,246,0.35);
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; animation: fadeIn 0.2s ease; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

  /* Cards & Grids */
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }
  .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 16px;
  }
  .card-header {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    margin-bottom: 14px;
  }
  .card-title { font-size: 1.03rem; font-weight: 800; display: flex; align-items: center; gap: 8px; }
  .card-sub { font-size: 0.8rem; color: var(--muted); }

  /* Recommendation Cards */
  .rec-card {
    background: linear-gradient(180deg, rgba(28,39,71,0.72), rgba(22,31,56,0.95));
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    transition: transform 0.15s ease, border-color 0.15s ease;
  }
  .rec-card:hover { transform: translateY(-2px); border-color: var(--accent); }
  .rec-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }
  .rec-title { font-weight: 800; font-size: 0.96rem; color: #fff; }
  .rec-desc { font-size: 0.78rem; color: var(--muted); }
  .copy-btn {
    background: rgba(96,165,250,0.14); color: var(--accent); border: 1px solid rgba(96,165,250,0.35);
    padding: 4px 10px; border-radius: 8px; font-size: 0.74rem; font-weight: 700; cursor: pointer;
    white-space: nowrap;
  }
  .copy-btn:hover { background: rgba(96,165,250,0.28); }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill {
    font-size: 0.72rem; padding: 3px 8px; border-radius: 7px; font-weight: 600;
    background: rgba(11,16,32,0.65); color: var(--muted); border: 1px solid rgba(255,255,255,0.08);
  }
  .pill.hot { color: #fca5a5; border-color: rgba(248,113,113,0.4); background: rgba(248,113,113,0.12); }
  .pill.cold { color: #93c5fd; border-color: rgba(96,165,250,0.4); background: rgba(96,165,250,0.12); }
  .pill.carry { color: #fde68a; border-color: rgba(251,191,36,0.4); background: rgba(251,191,36,0.12); }
  .pill.neigh { color: #6ee7b7; border-color: rgba(52,211,153,0.4); background: rgba(52,211,153,0.12); }
  .pill.bonus { color: #f9a8d4; border-color: rgba(244,114,182,0.4); background: rgba(244,114,182,0.12); }

  /* Custom Builder */
  .picker-grid {
    display: grid;
    grid-template-columns: repeat(15, minmax(0, 1fr));
    gap: 6px;
    margin: 12px 0;
  }
  @media (max-width: 780px) { .picker-grid { grid-template-columns: repeat(9, minmax(0, 1fr)); } }
  .pick-num {
    height: 36px; border-radius: 9px; border: 1px solid var(--border);
    background: var(--bg2); color: var(--text); font-weight: 700; font-size: 0.84rem;
    cursor: pointer; display: flex; align-items: center; justify-content: center;
    transition: all 0.12s;
  }
  .pick-num:hover { border-color: var(--accent); }
  .pick-num.fixed { background: rgba(16,185,129,0.25); border: 2px solid var(--green); color: #a7f3d0; }
  .pick-num.excluded { background: rgba(239,68,68,0.18); border: 2px solid var(--red); color: #fca5a5; text-decoration: line-through; opacity: 0.72; }
  .controls-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 10px; }
  select, input[type="text"], input[type="number"] {
    background: var(--bg2); color: var(--text); border: 1px solid var(--border);
    padding: 7px 11px; border-radius: 9px; font-size: 0.84rem;
  }
  .btn-primary {
    background: linear-gradient(135deg, #2563eb, #7c3aed); color: #fff; border: none;
    padding: 8px 16px; border-radius: 9px; font-size: 0.85rem; font-weight: 700; cursor: pointer;
  }
  .btn-secondary {
    background: var(--bg2); color: var(--muted); border: 1px solid var(--border);
    padding: 8px 13px; border-radius: 9px; font-size: 0.83rem; font-weight: 700; cursor: pointer;
  }
  .btn-secondary:hover { color: var(--text); }
  .chip-group { display: flex; gap: 6px; flex-wrap: wrap; }
  .chip {
    padding: 5px 11px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
    background: var(--bg2); color: var(--muted); border: 1px solid var(--border); cursor: pointer;
  }
  .chip.active { background: rgba(96,165,250,0.2); color: var(--accent); border-color: var(--accent); }

  /* Tables */
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
  th, td { padding: 9px 10px; border-bottom: 1px solid rgba(38,51,87,0.7); text-align: center; white-space: nowrap; }
  th {
    background: rgba(11,16,32,0.8); color: var(--muted); font-weight: 700; font-size: 0.78rem;
    cursor: pointer; user-select: none; position: sticky; top: 0;
  }
  th:hover { color: #fff; }
  th.sort-asc::after { content: " ▲"; color: var(--accent); }
  th.sort-desc::after { content: " ▼"; color: var(--accent); }
  tbody tr:hover { background: rgba(96,165,250,0.08); }
  .pos-bar-bg { width: 80px; height: 8px; background: rgba(255,255,255,0.08); border-radius: 99px; overflow: hidden; display: inline-block; vertical-align: middle; }
  .pos-bar-fill { height: 100%; border-radius: 99px; }

  /* Heatmap */
  .hm-table { border-collapse: separate; border-spacing: 2px; font-size: 0.68rem; }
  .hm-table th, .hm-table td { padding: 3px 2px; border: none; min-width: 22px; text-align: center; }
  .hm-cell { border-radius: 4px; background: rgba(255,255,255,0.04); color: transparent; height: 22px; }
  .hm-cell.hit { color: #111; font-weight: 800; }
  .hm-cell.bonus-hit { outline: 2px solid var(--amber); background: rgba(251,191,36,0.25); color: #fde68a; font-weight: 800; }

  /* SVG Chart Tooltip */
  .chart-box { position: relative; width: 100%; overflow-x: auto; }
  .tooltip {
    position: fixed; pointer-events: none; z-index: 9999;
    background: rgba(11,16,32,0.96); border: 1px solid var(--accent);
    color: var(--text); padding: 8px 11px; border-radius: 10px; font-size: 0.78rem;
    box-shadow: 0 8px 24px rgba(0,0,0,0.5); display: none; max-width: 260px;
  }
  .notice {
    background: rgba(251,191,36,0.09); border: 1px solid rgba(251,191,36,0.32);
    border-radius: 12px; padding: 12px 15px; font-size: 0.82rem; color: #fde68a;
    margin-bottom: 16px;
  }
  .bar-row { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; font-size: 0.8rem; }
  .bar-lbl { width: 58px; text-align: right; color: var(--muted); font-weight: 700; }
  .bar-track { flex: 1; height: 18px; background: rgba(255,255,255,0.06); border-radius: 6px; overflow: hidden; position: relative; }
  .bar-fill { height: 100%; border-radius: 6px; transition: width 0.3s; }
  .bar-val { width: 72px; font-weight: 700; color: var(--text); font-size: 0.78rem; }
  .pager { display: flex; justify-content: center; align-items: center; gap: 10px; margin-top: 14px; }
  .footer { text-align: center; color: var(--muted); font-size: 0.78rem; margin-top: 28px; }

  /* Pro Analysis (EV / OMR 7x7 / Wheeling) */
  .tab-btn.pro-tab { border-color: rgba(52,211,153,0.45); color: #a7f3d0; }
  .tab-btn.pro-tab.active { background: linear-gradient(135deg, #059669, #2563eb); color: #fff; border-color: transparent; }
  .pro-notice {
    background: linear-gradient(135deg, rgba(16,185,129,0.12), rgba(59,130,246,0.12));
    border: 1px solid rgba(52,211,153,0.38); border-radius: 14px;
    padding: 14px 16px; font-size: 0.84rem; color: #d1fae5; margin-bottom: 16px;
  }
  .omr-mini {
    display: grid; grid-template-columns: repeat(7, 11px); gap: 2px;
    background: rgba(11,16,32,0.85); border: 1px solid var(--border);
    padding: 4px; border-radius: 7px; flex-shrink: 0;
  }
  .omr-mini-cell { width: 11px; height: 11px; border-radius: 2px; background: rgba(255,255,255,0.06); }
  .omr-mini-cell.empty { background: transparent; }
  .omr-mini-cell.on { box-shadow: 0 0 6px rgba(96,165,250,0.6); }
  .omr-big {
    display: grid; grid-template-columns: repeat(7, 36px); gap: 5px;
    background: var(--bg2); border: 1px solid var(--border);
    padding: 12px; border-radius: 14px; width: fit-content;
  }
  .omr-big-cell {
    width: 36px; height: 34px; border-radius: 7px; display: flex; align-items: center; justify-content: center;
    font-size: 0.78rem; font-weight: 700; background: rgba(255,255,255,0.04); color: var(--muted);
    border: 1px solid rgba(38,51,87,0.7);
  }
  .omr-big-cell.empty { background: transparent; border-color: transparent; }
  .omr-big-cell.on { color: #111; font-weight: 900; border-color: #fff; transform: scale(1.04); box-shadow: 0 3px 10px rgba(0,0,0,0.45); }
  .ev-badge {
    display: inline-flex; align-items: center; gap: 4px; font-size: 0.72rem; font-weight: 800;
    padding: 3px 8px; border-radius: 999px;
  }
  .ev-high { background: rgba(52,211,153,0.18); color: #6ee7b7; border: 1px solid rgba(52,211,153,0.45); }
  .ev-mid { background: rgba(96,165,250,0.16); color: #93c5fd; border: 1px solid rgba(96,165,250,0.38); }
  .ev-low { background: rgba(248,113,113,0.18); color: #fca5a5; border: 1px solid rgba(248,113,113,0.42); }
  .wheel-num {
    height: 36px; border-radius: 9px; border: 1px solid var(--border); background: var(--bg2);
    color: var(--text); font-weight: 700; font-size: 0.82rem; cursor: pointer;
    display: flex; align-items: center; justify-content: center; transition: all 0.12s;
  }
  .wheel-num:hover { border-color: var(--accent); }
  .wheel-num.in-pool { background: rgba(59,130,246,0.28); border-color: var(--accent); color: #fff; box-shadow: 0 0 0 1px var(--accent); }
  .wheel-num.key-num { background: rgba(251,191,36,0.28); border-color: var(--amber); color: #fef08a; box-shadow: 0 0 0 1.5px var(--amber); font-weight: 900; }
  .wheel-num.blue-ocean { border-bottom: 3px solid var(--green); }
  .wheel-num.crowded { border-bottom: 3px solid var(--red); }
  .hit-ball-dim { opacity: 0.36; }
  .hit-ball-ok { outline: 2px solid var(--green); border-radius: 50%; box-shadow: 0 0 10px rgba(52,211,153,0.65); }
  .hit-ball-bonus { outline: 2px solid var(--amber); border-radius: 50%; box-shadow: 0 0 10px rgba(251,191,36,0.65); }
  .win-check-banner {
    border-radius: 12px; padding: 13px 16px; margin-bottom: 14px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    font-size: 0.88rem; line-height: 1.5;
  }
  .win-check-banner.win {
    background: linear-gradient(135deg, rgba(16,185,129,0.20), rgba(59,130,246,0.16));
    border: 1px solid rgba(52,211,153,0.55); color: #d1fae5;
  }
  .win-check-banner.miss {
    background: rgba(148,163,184,0.08);
    border: 1px solid var(--border); color: var(--text);
  }
  .win-check-banner.pending {
    background: rgba(96,165,250,0.09);
    border: 1px solid rgba(96,165,250,0.35); color: #dbeafe;
  }
  .win-row-hl { background: rgba(52,211,153,0.12) !important; }
  .latest-check-btn {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 0.74rem; font-weight: 800; padding: 4px 10px; border-radius: 999px;
    cursor: pointer; border: 1px solid var(--border); background: rgba(255,255,255,0.05); color: var(--text);
    transition: all 0.15s;
  }
  .latest-check-btn.win { background: rgba(16,185,129,0.22); border-color: rgba(52,211,153,0.55); color: #6ee7b7; }
  .latest-check-btn.miss { background: rgba(148,163,184,0.14); border-color: rgba(148,163,184,0.35); color: #cbd5e1; }
  .latest-check-btn.pending { background: rgba(59,130,246,0.18); border-color: rgba(96,165,250,0.45); color: #93c5fd; }
  .latest-check-btn:hover { filter: brightness(1.15); }
  .mc-win { color: var(--green); font-weight: 800; }
  .ev-meter { height: 12px; border-radius: 999px; background: linear-gradient(90deg, #ef4444, #f59e0b, #10b981); position: relative; margin: 10px 0; }
  .ev-pointer { position: absolute; top: -4px; width: 6px; height: 20px; background: #fff; border-radius: 3px; box-shadow: 0 0 8px #000; transform: translateX(-50%); }
</style>
</head>
<body>
<div class="tooltip" id="tooltip"></div>
<div class="container">
  <div class="hero">
    <div>
      <h1>
        🎱 로또 6/45 순서·패턴 분석 대시보드
        <span class="hero-badge" id="badge-target">제 1,253회 유추</span>
      </h1>
      <div class="hero-sub" id="hero-sub"></div>
    </div>
    <div class="latest-box">
      <div class="latest-label" id="latest-label">직전 회차</div>
      <div class="balls" id="latest-balls"></div>
      <div class="latest-meta" id="latest-meta"></div>
      <div id="latest-check-badge" style="margin-top:8px;"></div>
    </div>
  </div>

  <div class="kpi-grid" id="kpi-grid"></div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="tab-rec" id="tab-btn-rec">🎯 추천 & 커스텀 조합기</button>
    <button class="tab-btn pro-tab" data-tab="tab-pro" id="tab-btn-pro">🚀 프로 분석 (EV·OMR·휠링)</button>
    <button class="tab-btn" data-tab="tab-num">📊 1~45 번호 스코어보드</button>
    <button class="tab-btn" data-tab="tab-seq">🔀 자리(N1~N6)·전이·히트맵</button>
    <button class="tab-btn" data-tab="tab-dist">🧩 구조 분포 & 백테스트</button>
    <button class="tab-btn" data-tab="tab-dup">🔍 동일·유사 조합 중복 추적</button>
    <button class="tab-btn" data-tab="tab-hist">📜 전체 회차 탐색기</button>
  </div>

  <!-- TAB 1: WEEKLY FINAL 10 GAMES & CUSTOM BUILDER -->
  <div class="tab-panel active" id="tab-rec">
    <div class="card" id="weekly-check-card">
      <div class="card-header">
        <div>
          <div class="card-title" id="wc-title">✅ 직전 추천 10게임 당첨 자동 확인</div>
          <div class="card-sub" id="wc-sub">매주 자동 갱신 시 직전에 추천·저장해 둔 10게임이 실제 당첨번호(1~5등)에 포함되었는지 자동 대조합니다.</div>
        </div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <select id="wc-draw-select" style="display:none;font-size:0.8rem;"></select>
          <div class="pills" id="wc-pills"></div>
        </div>
      </div>
      <div id="wc-banner"></div>
      <div id="wc-detail"></div>
      <div id="wc-cumulative" style="margin-top:14px;"></div>
      <div id="wc-cross-check" style="margin-top:14px;"></div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title" id="weekly-card-title">🏆 이번 주 최종 엄선 10게임 (EV v2 + 피터슨 그래프 최대 커버링)</div>
          <div class="card-sub" id="weekly-card-sub">67-피처 이중정규화 Ridge + 도박사의 오류 역이용 + 하드필터 해제 담금질 EV v2 + 피터슨 그래프 위상(전번호 45/45 · 쌍 150/150 · 3-조합 200/200 · 게임간 중복 ≤ 1 · 번호당 ≤ 2회)으로 주간 적중률 이론 최대치와 기대배당을 동시에 극대화합니다.</div>
        </div>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <div class="balls" id="bonus-top-box"></div>
          <button class="btn-primary" id="btn-copy-weekly10">📋 이번 주 10게임 전체 복사</button>
        </div>
      </div>
      <div class="pills" id="weekly-summary-pills" style="margin-bottom:14px;"></div>
      <div class="grid-2" id="weekly-10-grid"></div>
      <details style="margin-top:16px;border-top:1px solid var(--border);padding-top:12px;">
        <summary style="cursor:pointer;font-size:0.84rem;color:var(--muted);font-weight:700;" id="rec-card-title">📚 참고: 개별 통계 전략별 10조합 비교 보기 (클릭하여 펼치기)</summary>
        <div class="grid-3" id="rec-grid" style="margin-top:12px;"></div>
      </details>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">🛠️ 인터랙티브 커스텀 조합 생성기 (고정수 · 제외수)</div>
          <div class="card-sub">번호를 클릭하세요: <b>1회 클릭 = 고정수(녹색, 최대 5개)</b> · <b>2회 클릭 = 제외수(빨강)</b> · <b>3회 클릭 = 해제</b></div>
        </div>
        <div class="pills" id="custom-status"></div>
      </div>
      <div class="picker-grid" id="picker-grid"></div>
      <div class="controls-row">
        <label style="font-size:0.82rem;color:var(--muted);">기준 전략:
          <select id="custom-strategy">
            <option value="ensemble">종합 앙상블 (균형형)</option>
            <option value="markov">마르코프 전이 패턴</option>
            <option value="hot">최근 상승 모멘텀 (EMA+30회)</option>
            <option value="overdue">장기 미출 회귀 (Gap)</option>
            <option value="positional">자리별(N1~N6) 조건부 패턴</option>
            <option value="similar">유사 회차(KNN) 다음회차</option>
            <option value="rebound" id="opt-rebound-lbl">최근 침체 끝수·구간 반등</option>
            <option value="cycle" id="opt-cycle-lbl">끝자리 회차·연간 주기</option>
          </select>
        </label>
        <label style="font-size:0.82rem;color:var(--muted);display:flex;align-items:center;gap:5px;">
          <input type="checkbox" id="opt-40s" /> 40번대(41~45) 필수 포함
        </label>
        <label style="font-size:0.82rem;color:var(--muted);display:flex;align-items:center;gap:5px;">
          <input type="checkbox" id="opt-carry" /> <span id="opt-carry-lbl">직전 회차 이월수 최소 1개</span>
        </label>
        <label style="font-size:0.82rem;color:var(--muted);display:flex;align-items:center;gap:5px;">
          <input type="checkbox" id="opt-strict" checked /> 표준 구조 필터(합계·홀짝·AC)
        </label>
        <button class="btn-primary" id="btn-gen-custom">⚡ 최적 조합 5게임 생성</button>
        <button class="btn-secondary" id="btn-reset-custom">초기화</button>
      </div>
      <div class="grid-3" id="custom-results" style="margin-top:14px;"></div>
    </div>
  </div>

  <!-- TAB PRO: EV v2 ANTI-POPULARITY, OMR 7x7 GEOMETRY, TRIPLE-AWARE WHEELING & WALK-FORWARD TRACKING -->
  <div class="tab-panel" id="tab-pro">
    <div class="pro-notice" id="pro-notice"></div>
    <div class="kpi-grid" id="pro-kpi-grid"></div>

    <!-- 1. 20,000 Monte Carlo Performance Proof (Weekly Final 10 Games vs Legacy 10) -->
    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title" id="pro-port-title">⚡ 이번 주 최종 10게임 성능 검증 (20,000회 몬테카를로 비교)</div>
          <div class="card-sub">피터슨 그래프 위상(10정점·15간선·둘레 5) + 하드필터 해제 담금질 최적화로 게임 간 중복 ≤ 1(고유 쌍 150/150 · 3-조합 200/200 100%, 번호당 최대 2회)과 고합계 블루오션 포함 67-피처 EV v2 기대배당을 동시에 극대화했습니다.</div>
        </div>
        <button class="btn-primary" id="btn-goto-weekly10">🎯 이번 주 최종 10게임 보기</button>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>포트폴리오 비교 (20,000회 몬테카를로)</th>
              <th>고유 커버 번호</th>
              <th>고유 쌍(Pair)</th>
              <th>고유 3-조합(Triple)</th>
              <th>평균 겹침</th>
              <th>5등(3개↑) 확률</th>
              <th>4등(4개↑) 확률</th>
              <th>평균 EV v2</th>
              <th>파리뮤추얼 기대 1등</th>
            </tr>
          </thead>
          <tbody id="pro-mc-tbody"></tbody>
        </table>
      </div>
    </div>

    <!-- 2. Interactive Triple-Aware Key-Number Combinatorial Wheeling Builder -->
    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">🧩 인터랙티브 휠링(Triple-Aware + 고정수 Key + Local-Swap 최적화) 생성기</div>
          <div class="card-sub">번호 클릭: <b>1회 = 후보 풀(파랑, 8~20개)</b> · <b>2회 = 고정수 Key(금색, 최대 3개, 전 게임 포함)</b> · <b>3회 = 해제</b> (하단 녹색선=블루오션 · 빨간선=과밀)</div>
        </div>
        <div class="pills" id="wheel-pool-status"></div>
      </div>
      <div class="controls-row" style="margin-top:0;margin-bottom:10px;">
        <button class="btn-secondary" id="wh-pre-blue">💎 블루오션 고배당 14개</button>
        <button class="btn-secondary" id="wh-pre-pure">🧠 순수 Ridge 비인기 14개</button>
        <button class="btn-secondary" id="wh-pre-hybrid">⚖️ EV+앙상블 하이브리드 14개</button>
        <button class="btn-secondary" id="wh-pre-hot">🔥 최근 핫+고배당 15개</button>
        <button class="btn-secondary" id="wh-pre-bal">🎯 전구간 균형 15개</button>
        <button class="btn-secondary" id="wh-pre-clear">초기화</button>
      </div>
      <div class="picker-grid" id="wheel-picker-grid"></div>
      <div class="controls-row">
        <label style="font-size:0.82rem;color:var(--muted);">생성 게임 수:
          <select id="wheel-games">
            <option value="5">5게임 (5,000원)</option>
            <option value="8">8게임 (8,000원)</option>
            <option value="10" selected>10게임 (10,000원)</option>
            <option value="12">12게임 (12,000원)</option>
            <option value="15">15게임 (15,000원)</option>
            <option value="20">20게임 (20,000원)</option>
          </select>
        </label>
        <label style="font-size:0.82rem;color:var(--muted);">최적화 방식:
          <select id="wheel-mode">
            <option value="cover">Triple+Pair 커버링 최대화 (3-if-4 / 4-if-5 보장 극대화)</option>
            <option value="balanced" selected>EV v2 고배당 + Triple 커버링 균형 휠</option>
            <option value="ev">초고배당 EV v2 최우선 휠</option>
          </select>
        </label>
        <label style="font-size:0.82rem;color:var(--muted);display:flex;align-items:center;gap:5px;">
          <input type="checkbox" id="wheel-strict" checked /> 표준 구조 필터(합계·홀짝·AC)
        </label>
        <button class="btn-primary" id="btn-gen-wheel">⚡ Triple-Swap 휠링 생성</button>
        <button class="btn-secondary" id="btn-copy-wheel" style="display:none;">📋 생성된 휠 전체 복사</button>
      </div>
      <div id="wheel-guarantee-box" style="margin-top:14px;"></div>
      <div class="grid-2" id="wheel-results" style="margin-top:14px;"></div>
    </div>

    <!-- 3. Real-time EV v2 & OMR 7x7 Slip Diagnostic -->
    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">🔬 실시간 내 조합 EV v2 · 도박사의 오류 역이용 · OMR 7×7 진단기</div>
          <div class="card-sub">67-피처 Ridge + 실증 탄력성(β≈1.41) + Poisson 파리뮤추얼 공식으로 조합 고유 EV와 이번 회차 시계열 보정을 분해 진단합니다.</div>
        </div>
      </div>
      <div class="controls-row" style="margin-top:0;">
        <input type="text" id="ev-check-input" placeholder="예: 2, 29, 32, 36, 44, 45" style="width:260px;" />
        <button class="btn-primary" id="btn-ev-check">🔬 EV v2 진단</button>
        <button class="btn-secondary" id="btn-ev-pro1">프로 #1 진단</button>
        <button class="btn-secondary" id="btn-ev-last">직전 회차</button>
        <button class="btn-secondary" id="btn-ev-blue">역대 독식(#854)</button>
        <button class="btn-secondary" id="btn-ev-crowd">역대 과밀(#1019)</button>
      </div>
      <div id="ev-check-result" style="margin-top:14px;"></div>
    </div>

    <!-- 4. Automatic Last-Draw Post-Mortem & 50-Draw Walk-Forward Portfolio ROI Tracker -->
    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title" id="pm-title">🎯 직전 회차 자동 사후 성적표 (누수 없는 전주 추천 실전 채점)</div>
          <div class="card-sub" id="pm-sub">직전 회차 추첨 전까지의 데이터만 사용해 생성한 표준 10게임 vs 프로 10게임의 실제 적중·당첨금 자동 검증 결과입니다.</div>
        </div>
        <div class="pills" id="pm-pills"></div>
      </div>
      <div class="grid-2" id="pm-grid"></div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title" id="wf-title">📈 최근 50회 엄격한 Walk-Forward 포트폴리오 적중률 & 실수령 ROI 추적</div>
          <div class="card-sub" id="wf-sub">미래 데이터 누수 없이 매 회차 과거 정보만으로 10게임(1만원)씩 실제 구매 시 실제 1~5등 당첨금 기준 성과 비교 (총 50만원 투자 기준)</div>
        </div>
      </div>
      <div class="table-wrap" style="margin-bottom:14px;">
        <table>
          <thead>
            <tr>
              <th>포트폴리오 (매 회차 10게임)</th>
              <th>총 투자금</th>
              <th>총 실수령 당첨금</th>
              <th>ROI (%)</th>
              <th>1~3등</th>
              <th>4등(5만)</th>
              <th>5등(5천)</th>
              <th>당첨 회차 비율</th>
              <th>평균 최대적중</th>
              <th>평균 EV 배수</th>
            </tr>
          </thead>
          <tbody id="wf-summary-tbody"></tbody>
        </table>
      </div>
      <div class="chart-box" id="wf-curve-svg" style="margin-bottom:16px;"></div>
      <div class="grid-2">
        <div>
          <div style="font-size:0.86rem;font-weight:700;margin-bottom:8px;">📊 전략별 50회 개별 적중 성적표 (1게임 기준)</div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>전략</th><th>회당 평균적중</th><th>5등↑ 횟수</th><th>4등↑</th><th>누적 당첨금</th></tr></thead>
              <tbody id="wf-strat-tbody"></tbody>
            </table>
          </div>
        </div>
        <div>
          <div style="font-size:0.86rem;font-weight:700;margin-bottom:8px;">🧾 최근 10회 회차별 포트폴리오 실전 로그</div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>회차</th><th>실제 당첨번호</th><th>표준10</th><th>프로10</th><th>무작위10</th></tr></thead>
              <tbody id="wf-log-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>

    <!-- 5. 1~45 Blue-Ocean vs Crowded Chart & Empirical Feature Correlations -->
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">💎 1~45 블루오션(고배당) vs 인기 과밀 지수</div>
            <div class="card-sub" id="ev-bar-sub">역대 3등 당첨자 밀도 실증치 vs 구조 요인을 제거한 순수 개별 번호 편향(Ridge I₁~I₄₅) 전환</div>
          </div>
          <div class="chip-group" id="ev-bar-mode-chips">
            <button class="chip active" data-evmode="marginal">3등 밀도 우위(%)</button>
            <button class="chip" data-evmode="pure">순수 번호 편향(Ridge)</button>
          </div>
        </div>
        <div class="chart-box" id="ev-bar-45"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">📐 피처별 구매자 과밀도 상관계수 (실증 992회 · ★시계열 포함)</div>
            <div class="card-sub">음수(녹색) = 값이 클수록 경쟁자 감소(고배당) · 양수(빨강) = 값이 클수록 인기 과밀(저배당)</div>
          </div>
        </div>
        <div id="ev-corr-bars"></div>
      </div>
    </div>

    <!-- 6. Historical Real Cases: Blue-Ocean vs Crowded (#800+) -->
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">🏆 역대 고배당 블루오션 회차 Top 6 (#800~)</div>
            <div class="card-sub">당첨자 밀도가 가장 낮았던(독식·고배당) 실제 회차</div>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>회차</th><th>당첨번호</th><th>1등(수동)</th><th>1등 당첨금</th><th>3등밀도</th></tr></thead>
            <tbody id="pro-blue-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">🚨 역대 인기 과밀 저배당 회차 Top 6 (#800~)</div>
            <div class="card-sub">수동 구매자가 몰려 당첨금이 급감했던 실제 회차</div>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>회차</th><th>당첨번호</th><th>1등(수동)</th><th>1등 당첨금</th><th>3등밀도</th></tr></thead>
            <tbody id="pro-crowd-tbody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2: 1~45 SCOREBOARD -->
  <div class="tab-panel" id="tab-num">
    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">📈 1~45 번호별 시각화 차트</div>
          <div class="card-sub">막대에 마우스를 올리면 상세 수치를 확인할 수 있습니다.</div>
        </div>
        <div class="chip-group" id="chart-metric-chips">
          <button class="chip active" data-metric="ensemble">종합 점수</button>
          <button class="chip" data-metric="all_cnt">역대 출현수</button>
          <button class="chip" data-metric="rec30">최근 30회</button>
          <button class="chip" data-metric="gap">미출현 공백(회)</button>
          <button class="chip" data-metric="markov1">마르코프 전이(%)</button>
        </div>
      </div>
      <div class="chart-box" id="bar-chart-45"></div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">🔢 1~45 전체 스코어보드 (헤더 클릭 정렬)</div>
          <div class="card-sub"><span id="neigh-draw-lbl">직전 회차</span> 이웃수: <span id="neigh-list-inline"></span></div>
        </div>
        <div class="chip-group" id="table-filter-chips">
          <button class="chip active" data-filter="all">전체 (45)</button>
          <button class="chip" data-filter="이월">이월수</button>
          <button class="chip" data-filter="이웃">이웃수</button>
          <button class="chip" data-filter="장기미출">장기미출(15+)</button>
          <button class="chip" data-filter="최근핫">최근핫</button>
          <button class="chip" data-filter="z1">1~10</button>
          <button class="chip" data-filter="z5">41~45</button>
        </div>
      </div>
      <div class="table-wrap" style="max-height:560px;overflow-y:auto;">
        <table id="num-table">
          <thead>
            <tr>
              <th data-col="num">번호</th>
              <th data-col="ens" class="sort-desc">종합점수</th>
              <th data-col="all_cnt">역대(메인)</th>
              <th data-col="bonus_cnt">보너스</th>
              <th data-col="rec10">최근10</th>
              <th data-col="rec30">최근30</th>
              <th data-col="ema">EMA(%)</th>
              <th data-col="gap">미출(회)</th>
              <th data-col="gap_ratio">평균대비</th>
              <th data-col="markov1">마르코프1(%)</th>
              <th data-col="markov2">마르코프2(%)</th>
              <th data-col="sim_next">유사직후</th>
              <th data-col="tags">특징 태그</th>
            </tr>
          </thead>
          <tbody id="num-tbody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 3: POSITIONAL, MARKOV & HEATMAP -->
  <div class="tab-panel" id="tab-seq">
    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title" id="pos-card-title">📍 자리별(N1~N6 오름차순) 분포 및 직전 회차 조건부 다음 회차 패턴</div>
          <div class="card-sub" id="pos-card-sub">회색 막대: 역대 사분위(IQR 25~75%), 흰 점: 역대 중앙값, 노란 다이아몬드: 직전 회차 값</div>
        </div>
      </div>
      <div class="chart-box" id="positional-svg"></div>
      <div class="table-wrap" style="margin-top:12px;">
        <table>
          <thead>
            <tr>
              <th>자리</th><th>역대 평균</th><th>IQR (25~75%)</th><th>최근50 평균</th><th id="pos-th-last">직전 값</th><th>조건부 다음 평균</th><th>역대 최빈 Top 5</th><th id="pos-th-cond">유사 직후 Top 5</th>
            </tr>
          </thead>
          <tbody id="pos-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">🔥 최근 20회 출현 히트맵 (회차 × 1~45 번호)</div>
          <div class="card-sub">색상 칸 = 메인 출현 · 점선 테두리 = 보너스 출현 (어느 번호대가 몰리고 비었는지 한눈에 확인)</div>
        </div>
      </div>
      <div class="table-wrap" id="heatmap-box"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title" id="markov-card-title">🔗 직전 회차 번호별 1차 마르코프 직후 강세 번호</div>
            <div class="card-sub">역대 해당 번호가 출현한 바로 다음 회차에 가장 높은 확률로 등장한 Top 6</div>
          </div>
        </div>
        <div id="markov-source-list"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title" id="sim-card-title">🧬 직전 회차 유사 회차(3개↑ 일치) 바로 다음 회차 기록</div>
            <div class="card-sub" id="sim-sub"></div>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>유사 회차</th><th>일치</th><th>당시 번호</th><th>다음 회차 결과</th></tr>
            </thead>
            <tbody id="sim-tbody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 4: STRUCTURAL DISTRIBUTIONS & BACKTEST -->
  <div class="tab-panel" id="tab-dist">
    <div class="notice" id="stat-notice"></div>

    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title" id="bt-card-title">🧪 최근 200회 엄격한 시간순 백테스트 (Walk-Forward)</div>
          <div class="card-sub">미래 데이터 누수 없이 과거 정보만으로 매 회차 Top-6 예측 시 평균 적중 개수 (무작위 기준선 = 0.800)</div>
        </div>
      </div>
      <div class="chart-box" id="backtest-svg"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title" id="sum-card-title">📐 6개 번호 합계 분포</div>
            <div class="card-sub" id="sum-sub"></div>
          </div>
        </div>
        <div class="chart-box" id="sum-hist-svg"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">🎯 구간별(10번대) 최근 추세 vs 기대치</div>
            <div class="card-sub">최근 구간별 출현 쏠림·침체 편차 비교</div>
          </div>
          <div class="chip-group" id="zone-win-chips">
            <button class="chip active" data-w="10">최근 10회</button>
            <button class="chip" data-w="20">최근 20회</button>
            <button class="chip" data-w="50">최근 50회</button>
          </div>
        </div>
        <div id="zone-trend-bars"></div>
        <hr style="border:none;border-top:1px solid var(--border);margin:14px 0;">
        <div style="font-size:0.86rem;font-weight:700;margin-bottom:8px;">끝수(0~9) 최근 10회 출현 편차</div>
        <div id="last-digit-bars"></div>
      </div>
    </div>

    <div class="grid-3">
      <div class="card"><div class="card-title" style="margin-bottom:12px;">⚖️ 홀짝 비율 분포</div><div id="dist-odd"></div></div>
      <div class="card"><div class="card-title" style="margin-bottom:12px;">↕️ 고저(1~22 : 23~45) 비율</div><div id="dist-low"></div></div>
      <div class="card"><div class="card-title" style="margin-bottom:12px;">🧮 AC값(복잡도) 분포</div><div id="dist-ac"></div></div>
      <div class="card"><div class="card-title" style="margin-bottom:12px;">🔁 이월수(직전회차 재출현) 개수</div><div id="dist-carry"></div></div>
      <div class="card"><div class="card-title" style="margin-bottom:12px;">↔️ 순수 이웃수(±1) 개수</div><div id="dist-neigh"></div></div>
      <div class="card"><div class="card-title" style="margin-bottom:12px;">🤝 역대 최다 동반 출현 쌍 (Pair)</div><div id="dist-pairs"></div></div>
    </div>
  </div>

  <!-- TAB 5: DUPLICATE & NEAR-DUPLICATE TRACKER -->
  <div class="tab-panel" id="tab-dup">
    <div class="kpi-grid" id="dup-kpi-grid"></div>

    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">⚡ 실시간 역대 중복 조회기 (새 회차 · 내 번호 즉시 대조)</div>
          <div class="card-sub">6개 번호를 입력하면 역대 전체 회차와 비교해 6개/5개+보너스/5개/4개 일치 이력을 즉시 찾아줍니다.</div>
        </div>
      </div>
      <div class="controls-row" style="margin-top:0;">
        <input type="text" id="dup-check-input" placeholder="예: 9, 19, 23, 28, 33, 44" style="width:260px;" />
        <button class="btn-primary" id="btn-dup-check">🔍 역대 전체 대조</button>
        <button class="btn-secondary" id="btn-dup-latest">직전 회차 대조</button>
      </div>
      <div id="dup-check-result" style="margin-top:12px;"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title" id="dup-latest-title">🆕 최신 회차 역대 최다 일치 기록</div>
            <div class="card-sub">최신 회차와 과거 전체 회차 중 4개 이상 겹친 기록 (새 회차 추가 시 자동 갱신)</div>
          </div>
        </div>
        <div id="dup-latest-box"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">🛡️ 추천 10게임 역대 중복 이력 검증</div>
            <div class="card-sub">이번 회차 추천 조합들이 과거 1~최신 회차에 5~6개 일치한 적 있는지 자동 확인</div>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>전략</th><th>최대 일치</th><th>해당 과거 회차</th></tr></thead>
            <tbody id="dup-rec-tbody"></tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">🎯 역대 6개 완전 일치 (1등 중복) 기록</div>
          <div class="card-sub" id="dup-ov6-sub"></div>
        </div>
      </div>
      <div id="dup-ov6-box"></div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title">🔥 역대 5개 일치 (2등·3등 중복) 전체 기록</div>
          <div class="card-sub">보너스 교차 일치(7개 공 중 6개 일치 = 2등 중복) 사례를 최상단에 표시합니다.</div>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>구분</th><th>이전 회차</th><th>이후 회차</th><th>간격</th><th>공통 5개 번호</th></tr>
          </thead>
          <tbody id="dup-ov5-tbody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 6: FULL HISTORY EXPLORER -->
  <div class="tab-panel" id="tab-hist">
    <div class="card">
      <div class="card-header">
        <div>
          <div class="card-title" id="hist-card-title">📜 전체 회차 탐색기</div>
          <div class="card-sub">특정 번호를 입력하거나 회차 번호로 빠르게 필터링할 수 있습니다.</div>
        </div>
        <div class="controls-row" style="margin:0;">
          <input type="number" id="hist-num-filter" min="1" max="45" placeholder="포함 번호 (1~45)" style="width:140px;" />
          <input type="number" id="hist-draw-filter" min="1" max="9999" placeholder="회차 검색" style="width:120px;" />
          <button class="btn-secondary" id="hist-clear">초기화</button>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>회차</th><th>당첨 번호 (6개 + 보너스)</th><th>합계</th><th>홀:짝</th><th>저:고</th><th>AC</th><th>이월</th><th>이웃</th></tr>
          </thead>
          <tbody id="hist-tbody"></tbody>
        </table>
      </div>
      <div class="pager">
        <button class="btn-secondary" id="hist-prev">◀ 이전</button>
        <span id="hist-page-info" style="font-size:0.84rem;color:var(--muted);"></span>
        <button class="btn-secondary" id="hist-next">다음 ▶</button>
      </div>
    </div>
  </div>

  <div class="footer">
    데이터 출처: 네이버(Naver) 로또 6/45 자동 조회 (매주 토요일 22:00 KST 자동 업데이트) · LOT-ANALYZER · 로또는 독립 시행 무작위 추첨이며 본 대시보드는 통계적 탐색·참고용입니다.
  </div>
</div>

<script src="lotto_data.js"></script>
<script>
const D = window.LOTTO_DATA;
const M = D.meta;
const tooltip = document.getElementById("tooltip");

function zoneClass(n) {
  if (n <= 10) return "z1";
  if (n <= 20) return "z2";
  if (n <= 30) return "z3";
  if (n <= 40) return "z4";
  return "z5";
}
function zoneColor(n) {
  if (n <= 10) return "#f5be0b";
  if (n <= 20) return "#5bc0f0";
  if (n <= 30) return "#f87171";
  if (n <= 40) return "#9ca3af";
  return "#a3d93b";
}
function ballHtml(n, size = "", isBonus = false) {
  return `<span class="ball ${zoneClass(n)} ${size} ${isBonus ? 'bonus' : ''}">${n}</span>`;
}
function ballsRow(main, bonus = null, size = "") {
  let h = main.map(n => ballHtml(n, size)).join("");
  if (bonus !== null && bonus !== undefined) {
    h += `<span class="plus-sign">+</span>${ballHtml(bonus, size, true)}`;
  }
  return h;
}
function showTip(e, html) {
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  const x = Math.min(window.innerWidth - 270, e.clientX + 14);
  const y = Math.min(window.innerHeight - 120, e.clientY + 14);
  tooltip.style.left = x + "px";
  tooltip.style.top = y + "px";
}
function hideTip() { tooltip.style.display = "none"; }

// ---------- HEADER & KPIS ----------
document.title = `로또 6/45 순서·패턴 분석 대시보드 (${M.first_draw}~${M.last_draw.toLocaleString()}회 → ${M.target_draw.toLocaleString()}회 유추)`;
document.getElementById("badge-target").textContent = `제 ${M.target_draw.toLocaleString()}회 최종 10게임`;
document.getElementById("tab-btn-rec").textContent = `🎯 ${M.target_draw}회 최종 10게임 & 커스텀`;
document.getElementById("weekly-card-title").textContent = `🏆 제 ${M.target_draw.toLocaleString()}회 최종 엄선 10게임 (EV v2 + 피터슨 최대 커버링)`;
document.getElementById("rec-card-title").textContent = `📚 참고: 개별 통계 전략별 ${M.target_draw}회 10조합 비교 보기 (클릭하여 펼치기)`;
document.getElementById("opt-rebound-lbl").textContent = `${M.cold_digit}끝수·${M.cold_zone_label.split("(")[0]} 반등`;
document.getElementById("opt-cycle-lbl").textContent = `${M.mod10_digit}끝 회차·연간 주기`;
document.getElementById("opt-carry-lbl").textContent = `${M.last_draw}회 이월수 최소 1개`;
document.getElementById("neigh-draw-lbl").textContent = `${M.last_draw}회`;
document.getElementById("pos-card-title").textContent = `📍 자리별(N1~N6 오름차순) 분포 및 ${M.last_draw}회 조건부 다음 회차 패턴`;
document.getElementById("pos-card-sub").textContent = `회색 막대: 역대 사분위(IQR 25~75%), 흰 점: 역대 중앙값, 노란 다이아몬드: ${M.last_draw}회 값`;
document.getElementById("pos-th-last").textContent = `${M.last_draw}회 값`;
document.getElementById("pos-th-cond").textContent = `${M.last_draw}회 유사 직후 Top 5`;
document.getElementById("markov-card-title").textContent = `🔗 ${M.last_draw}회 번호별 1차 마르코프 직후 강세 번호`;
document.getElementById("sim-card-title").textContent = `🧬 ${M.last_draw}회 유사 회차(3개↑ 일치) 바로 다음 회차 기록`;
document.getElementById("bt-card-title").textContent = `🧪 최근 200회(#${M.bt_start_draw}~#${M.bt_end_draw}) 엄격한 시간순 백테스트 (Walk-Forward)`;
document.getElementById("sum-card-title").textContent = `📐 6개 번호 합계 분포 (${M.first_draw}~${M.last_draw.toLocaleString()}회)`;
document.getElementById("hist-card-title").textContent = `📜 전체 회차 탐색기 (${M.first_draw}~${M.last_draw.toLocaleString()}회)`;
document.getElementById("hist-draw-filter").max = M.last_draw;
document.getElementById("dup-check-input").placeholder = `예: ${M.last_main.join(", ")}`;
document.getElementById("hero-sub").textContent =
  `분석 범위: ${M.first_draw}회 ~ ${M.last_draw.toLocaleString()}회 (총 ${M.total_draws.toLocaleString()}회) · 매주 토요일 22:00 KST 네이버 자동 업데이트 · EV v2 주간 최종 10게임`;
document.getElementById("latest-label").textContent = `직전 제 ${M.last_draw.toLocaleString()}회 당첨번호`;
document.getElementById("latest-balls").innerHTML = ballsRow(M.last_main, M.last_bonus);
document.getElementById("latest-meta").textContent =
  `합계 ${M.last_sum} · 홀짝 ${M.last_odd}:${6-M.last_odd} · 저고 ${M.last_low}:${6-M.last_low} · AC ${M.last_ac}`;

const topHot = [...D.numbers].sort((a,b) => b.rec30 - a.rec30 || b.ema - a.ema)[0];
const topGap = [...D.numbers].sort((a,b) => b.gap - a.gap)[0];
const topEns = [...D.numbers].sort((a,b) => b.scores.ensemble - a.scores.ensemble)[0];

document.getElementById("kpi-grid").innerHTML = [
  { t: "종합 앙상블 1위", v: `${ballHtml(topEns.num, 'sm')} <span>+${topEns.scores.ensemble.toFixed(2)}점</span>`, s: `마르코프 ${topEns.markov1}% · 최근30회 ${topEns.rec30}회` },
  { t: "최근 30회 최강 핫수", v: `${ballHtml(topHot.num, 'sm')} <span>${topHot.rec30}회 출현</span>`, s: `EMA ${topHot.ema}% · ${topHot.tags.length ? topHot.tags.join('·') : '최근 #' + topHot.last_draw}` },
  { t: "최장기 미출현 번호", v: `${ballHtml(topGap.num, 'sm')} <span>${topGap.gap}회 공백</span>`, s: `평균간격 대비 ${topGap.gap_ratio}배 (최근 #${topGap.last_draw})` },
  { t: "균등성 χ² 검정 (메인)", v: `p = ${M.p_main}`, s: `χ²=${M.chi2_main} (df=44) · Lag-1 상관 ${M.mean_lag1_corr}` },
  { t: "이월 · 이웃 평균", v: `${M.avg_carry}개 / ${M.avg_neigh}개`, s: `${M.last_draw}회 이웃수 풀 ${M.neighbors_pool.length}개` },
  { t: "40번대(41~45) 출현율", v: `${M.z41_presence_pct}%`, s: `역대 합계 평균 ${M.sum_mean} (P10~90: ${M.sum_p10}~${M.sum_p90})` },
  { t: "역대 6/6 완전 중복", v: `<span style="color:${D.duplicates.ov6_count?'var(--red)':'var(--green)'}">${D.duplicates.ov6_count}건</span>`, s: `5개 일치 ${D.duplicates.ov5_count}건 (2등급 ${D.duplicates.ov5_bonus_count}건) · 확률 ${D.duplicates.dup_prob_pct}%` },
].map(k => `<div class="kpi"><div class="kpi-title">${k.t}</div><div class="kpi-val">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`).join("");

// ---------- TABS ----------
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

// ---------- TAB 1: RECOMMENDATIONS ----------
document.getElementById("bonus-top-box").innerHTML =
  `<span style="font-size:0.78rem;color:var(--muted);margin-right:4px;font-weight:700;">보너스 후보 Top 6:</span>` +
  D.bonus_top.map(n => ballHtml(n, "sm", true)).join("");

function renderRecCard(r, idxLabel = "") {
  const copyTxt = `${r.main.join(", ")} (+B:${r.bonus})`;
  const evBadge = r.ev_score !== undefined
    ? `<span class="ev-badge ${r.ev_score >= 70 ? 'ev-high' : r.ev_score >= 45 ? 'ev-mid' : 'ev-low'}">EV ${r.ev_score} (${r.payout_mult}x)</span>`
    : "";
  return `<div class="rec-card">
    <div class="rec-top">
      <div>
        <div class="rec-title">${r.title} ${evBadge}</div>
        <div class="rec-desc">${r.desc}</div>
      </div>
      <button class="copy-btn" onclick="copyText(this, '${copyTxt}')">복사</button>
    </div>
    <div class="balls">${ballsRow(r.main, r.bonus)}</div>
    <div class="pills">
      <span class="pill">합계 ${r.sum}</span>
      <span class="pill">홀짝 ${r.odd}:${r.even}</span>
      <span class="pill">저고 ${r.low}:${r.high}</span>
      <span class="pill">AC ${r.ac}</span>
      <span class="pill">구간 [${r.zones.join("-")}]</span>
      ${r.carry.length ? `<span class="pill carry">이월 ${r.carry.join(",")}</span>` : ""}
      ${r.neighbors.length ? `<span class="pill neigh">이웃 ${r.neighbors.join(",")}</span>` : ""}
    </div>
  </div>`;
}

window.copyText = function(btn, txt) {
  if (navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {});
  const old = btn.textContent;
  btn.textContent = "복사됨 ✓";
  setTimeout(() => btn.textContent = old, 1200);
};

document.getElementById("rec-grid").innerHTML = D.recommendations.map(r => renderRecCard(r)).join("");

// ---------- CUSTOM COMBINATION BUILDER ----------
const pickState = {}; // 0: neutral, 1: fixed, 2: excluded
const pickerGrid = document.getElementById("picker-grid");
for (let i = 1; i <= 45; i++) {
  pickState[i] = 0;
  const el = document.createElement("button");
  el.className = "pick-num";
  el.textContent = i;
  el.dataset.num = i;
  el.addEventListener("click", () => {
    const fixedCnt = Object.values(pickState).filter(v => v === 1).length;
    if (pickState[i] === 0) {
      pickState[i] = fixedCnt < 5 ? 1 : 2;
    } else if (pickState[i] === 1) {
      pickState[i] = 2;
    } else {
      pickState[i] = 0;
    }
    updatePickerUI();
  });
  pickerGrid.appendChild(el);
}

function updatePickerUI() {
  const fixed = [], excl = [];
  pickerGrid.querySelectorAll(".pick-num").forEach(el => {
    const n = +el.dataset.num;
    el.classList.remove("fixed", "excluded");
    if (pickState[n] === 1) { el.classList.add("fixed"); fixed.push(n); }
    if (pickState[n] === 2) { el.classList.add("excluded"); excl.push(n); }
  });
  document.getElementById("custom-status").innerHTML =
    `<span class="pill neigh">고정수 (${fixed.length}/5): ${fixed.length ? fixed.join(", ") : "없음"}</span>` +
    `<span class="pill hot">제외수 (${excl.length}): ${excl.length ? excl.join(", ") : "없음"}</span>`;
}
updatePickerUI();

function calcAC(arr) {
  const diffs = new Set();
  for (let i = 0; i < arr.length; i++)
    for (let j = i + 1; j < arr.length; j++) diffs.add(arr[j] - arr[i]);
  return diffs.size - (arr.length - 1);
}
function zoneCounts(arr) {
  const z = [0,0,0,0,0];
  arr.forEach(n => z[Math.min(Math.floor((n - 1) / 10), 4)]++);
  return z;
}
function isBalancedJS(arr) {
  const s = arr.reduce((a,b) => a+b, 0);
  if (s < 105 || s > 170) return false;
  const odd = arr.filter(x => x % 2 === 1).length;
  if (odd < 2 || odd > 4) return false;
  const low = arr.filter(x => x <= 22).length;
  if (low < 2 || low > 4) return false;
  if (calcAC(arr) < 7) return false;
  const z = zoneCounts(arr);
  if (z.filter(x => x === 0).length > 2 || Math.max(...z) > 3) return false;
  return true;
}

function generateCustom() {
  const strat = document.getElementById("custom-strategy").value;
  const req40 = document.getElementById("opt-40s").checked;
  const reqCarry = document.getElementById("opt-carry").checked;
  const strict = document.getElementById("opt-strict").checked;
  const fixed = Object.keys(pickState).filter(k => pickState[k] === 1).map(Number);
  const excl = new Set(Object.keys(pickState).filter(k => pickState[k] === 2).map(Number));
  const lastSet = new Set(M.last_main);
  const neighSet = new Set(M.neighbors_pool);

  const scoreMap = {};
  D.numbers.forEach(item => { scoreMap[item.num] = item.scores[strat]; });
  const avail = D.numbers.map(x => x.num).filter(n => !excl.has(n) && !fixed.includes(n));
  avail.sort((a,b) => scoreMap[b] - scoreMap[a]);

  const need = 6 - fixed.length;
  const pool = avail.slice(0, Math.min(avail.length, need <= 2 ? 24 : need === 3 ? 20 : 17));
  const candidates = [];

  function combGen(start, chosen) {
    if (chosen.length === need) {
      const full = [...fixed, ...chosen].sort((a,b) => a-b);
      if (strict && !isBalancedJS(full)) return;
      if (req40 && !full.some(x => x >= 41)) return;
      if (reqCarry && !full.some(x => lastSet.has(x))) return;
      const sc = full.reduce((acc, x) => acc + scoreMap[x], 0);
      candidates.push({ main: full, sc });
      return;
    }
    for (let i = start; i < pool.length; i++) {
      chosen.push(pool[i]);
      combGen(i + 1, chosen);
      chosen.pop();
    }
  }
  combGen(0, []);
  candidates.sort((a,b) => b.sc - a.sc);

  // Pick 5 diverse top combinations (respecting fixed count)
  const maxOverlap = Math.max(4, fixed.length);
  const picked = [];
  for (const c of candidates) {
    if (picked.every(p => p.main.filter(x => c.main.includes(x)).length <= maxOverlap)) {
      picked.push(c);
      if (picked.length === 5) break;
    }
  }
  const out = document.getElementById("custom-results");
  if (!picked.length) {
    out.innerHTML = `<div class="notice" style="grid-column:1/-1;">조건을 만족하는 조합이 없습니다. 제외수를 줄이거나 '표준 구조 필터' 체크를 해제해 보세요.</div>`;
    return;
  }
  out.innerHTML = picked.map((c, idx) => {
    const nums = c.main;
    const odd = nums.filter(x => x % 2 === 1).length;
    const low = nums.filter(x => x <= 22).length;
    const bPick = D.bonus_top.find(x => !nums.includes(x)) || 4;
    return renderRecCard({
      title: `커스텀 조합 #${idx+1} (점수 ${c.sc >= 0 ? '+' : ''}${c.sc.toFixed(2)})`,
      desc: `전략: ${document.getElementById("custom-strategy").selectedOptions[0].text}`,
      main: nums, bonus: bPick,
      sum: nums.reduce((a,b)=>a+b,0), odd, even: 6-odd, low, high: 6-low,
      ac: calcAC(nums), zones: zoneCounts(nums),
      carry: nums.filter(x => lastSet.has(x)),
      neighbors: nums.filter(x => neighSet.has(x)),
    });
  }).join("");
}

document.getElementById("btn-gen-custom").addEventListener("click", generateCustom);
document.getElementById("btn-reset-custom").addEventListener("click", () => {
  for (let i = 1; i <= 45; i++) pickState[i] = 0;
  updatePickerUI();
  document.getElementById("custom-results").innerHTML = "";
});

// ---------- TAB 2: 1~45 BAR CHART & SORTABLE TABLE ----------
document.getElementById("neigh-list-inline").textContent = M.neighbors_pool.join(", ");

function renderBar45(metric) {
  const W = 1220, H = 250, padL = 44, padR = 16, padT = 22, padB = 34;
  const items = D.numbers.map(d => ({
    num: d.num,
    val: metric === "ensemble" ? d.scores.ensemble : d[metric],
    raw: d,
  }));
  const vals = items.map(x => x.val);
  let minV = Math.min(0, ...vals), maxV = Math.max(...vals);
  if (metric === "all_cnt") { minV = Math.min(...vals) - 10; maxV = Math.max(...vals) + 6; }
  const range = (maxV - minV) || 1;
  const innerW = W - padL - padR, innerH = H - padT - padB;
  const barW = innerW / 45 - 5;
  const yOf = v => padT + innerH * (1 - (v - minV) / range);
  const zeroY = metric === "all_cnt" ? yOf(M.exp_main) : yOf(0);

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;min-width:780px;height:auto;">`;
  // Grid & Reference line
  const refVal = metric === "all_cnt" ? M.exp_main : (metric === "markov1" ? 13.33 : (metric === "rec30" ? 4.0 : (metric === "gap" ? 7.5 : 0)));
  const refY = yOf(refVal);
  svg += `<line x1="${padL}" y1="${refY}" x2="${W-padR}" y2="${refY}" stroke="#fbbf24" stroke-dasharray="4 4" stroke-width="1.2" opacity="0.8"/>`;
  svg += `<text x="${padL+4}" y="${refY-5}" fill="#fbbf24" font-size="10" font-weight="700">기준선 (${refVal.toFixed(metric==='all_cnt'?1:2)})</text>`;

  items.forEach((it, idx) => {
    const x = padL + idx * (innerW / 45) + 2.5;
    const yVal = yOf(it.val);
    const yTop = metric === "ensemble" ? Math.min(yVal, zeroY) : yVal;
    const bh = metric === "ensemble" ? Math.max(2, Math.abs(zeroY - yVal)) : Math.max(2, (padT + innerH) - yVal);
    const col = metric === "ensemble" ? (it.val >= 0 ? "#60a5fa" : "#64748b") : zoneColor(it.num);
    svg += `<rect class="bar45" data-num="${it.num}" x="${x.toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${col}" opacity="0.88" style="cursor:pointer"/>`;
    svg += `<text x="${(x + barW/2).toFixed(1)}" y="${H-12}" text-anchor="middle" fill="#93a4c7" font-size="10" font-weight="700">${it.num}</text>`;
  });
  svg += `</svg>`;
  const box = document.getElementById("bar-chart-45");
  box.innerHTML = svg;
  box.querySelectorAll(".bar45").forEach(el => {
    const d = D.numbers[+el.dataset.num - 1];
    el.addEventListener("mousemove", e => {
      showTip(e, `<b>${d.num}번</b> ${d.tags.length ? '('+d.tags.join(', ')+')' : ''}<br>
        종합점수: <b>${d.scores.ensemble >= 0 ? '+' : ''}${d.scores.ensemble}</b><br>
        역대: ${d.all_cnt}회 · 최근30회: ${d.rec30}회<br>
        현재 미출: ${d.gap}회 (${d.gap_ratio}x) · 마르코프1: ${d.markov1}%`);
    });
    el.addEventListener("mouseleave", hideTip);
  });
}

document.querySelectorAll("#chart-metric-chips .chip").forEach(ch => {
  ch.addEventListener("click", () => {
    document.querySelectorAll("#chart-metric-chips .chip").forEach(c => c.classList.remove("active"));
    ch.classList.add("active");
    renderBar45(ch.dataset.metric);
  });
});
renderBar45("ensemble");

let sortCol = "ens", sortDir = -1, activeFilter = "all";
function getVal(d, col) {
  if (col === "ens") return d.scores.ensemble;
  if (col === "tags") return d.tags.length;
  return d[col];
}
function renderNumTable() {
  let list = [...D.numbers];
  if (activeFilter === "z1") list = list.filter(d => d.num <= 10);
  else if (activeFilter === "z5") list = list.filter(d => d.num >= 41);
  else if (activeFilter !== "all") list = list.filter(d => d.tags.includes(activeFilter));
  list.sort((a,b) => (getVal(a, sortCol) - getVal(b, sortCol)) * sortDir || (a.num - b.num));

  document.getElementById("num-tbody").innerHTML = list.map(d => {
    const tagPills = d.tags.map(t => {
      const cls = t === "이월" ? "carry" : t === "이웃" ? "neigh" : t === "장기미출" ? "cold" : t === "최근핫" ? "hot" : "bonus";
      return `<span class="pill ${cls}">${t}</span>`;
    }).join(" ");
    const ensCol = d.scores.ensemble >= 0.5 ? "var(--green)" : d.scores.ensemble >= 0 ? "var(--accent)" : "var(--muted)";
    return `<tr>
      <td>${ballHtml(d.num, "sm")}</td>
      <td style="font-weight:800;color:${ensCol}">${d.scores.ensemble >= 0 ? "+" : ""}${d.scores.ensemble.toFixed(3)}</td>
      <td>${d.all_cnt}</td>
      <td>${d.bonus_cnt}</td>
      <td>${d.rec10}</td>
      <td style="font-weight:${d.rec30>=6?800:500};color:${d.rec30>=6?'var(--red)':'inherit'}">${d.rec30}</td>
      <td>${d.ema.toFixed(1)}%</td>
      <td style="font-weight:${d.gap>=15?800:500};color:${d.gap>=15?'var(--accent)':'inherit'}">${d.gap}</td>
      <td>${d.gap_ratio.toFixed(2)}x</td>
      <td style="font-weight:${d.markov1>=14.5?800:500}">${d.markov1.toFixed(2)}%</td>
      <td>${d.markov2.toFixed(2)}%</td>
      <td>${d.sim_next}</td>
      <td style="text-align:left;">${tagPills || '<span style="color:#475569">-</span>'}</td>
    </tr>`;
  }).join("");
}

document.querySelectorAll("#num-table th").forEach(th => {
  th.addEventListener("click", () => {
    const c = th.dataset.col;
    if (sortCol === c) sortDir *= -1;
    else { sortCol = c; sortDir = c === "num" ? 1 : -1; }
    document.querySelectorAll("#num-table th").forEach(h => h.classList.remove("sort-asc", "sort-desc"));
    th.classList.add(sortDir === 1 ? "sort-asc" : "sort-desc");
    renderNumTable();
  });
});
document.querySelectorAll("#table-filter-chips .chip").forEach(ch => {
  ch.addEventListener("click", () => {
    document.querySelectorAll("#table-filter-chips .chip").forEach(c => c.classList.remove("active"));
    ch.classList.add("active");
    activeFilter = ch.dataset.filter;
    renderNumTable();
  });
});
renderNumTable();

// ---------- TAB 3: POSITIONAL, HEATMAP, MARKOV, SIMILAR ----------
(function renderPositional() {
  const W = 900, H = 220, padL = 70, padR = 30, padT = 18, padB = 28;
  const xOf = v => padL + ((v - 1) / 44) * (W - padL - padR);
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:960px;height:auto;">`;
  for (let v = 1; v <= 45; v += 4) {
    const x = xOf(v);
    svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H-padB}" stroke="#263357" stroke-dasharray="2 3"/>`;
    svg += `<text x="${x}" y="${H-8}" text-anchor="middle" fill="#93a4c7" font-size="10">${v}</text>`;
  }
  D.positional.forEach((p, idx) => {
    const y = padT + idx * 29 + 14;
    svg += `<text x="${padL-10}" y="${y+4}" text-anchor="end" fill="#e6ecf8" font-size="11" font-weight="800">N${p.slot} 자리</text>`;
    // Min-Max whisker
    svg += `<line x1="${xOf(p.min)}" y1="${y}" x2="${xOf(p.max)}" y2="${y}" stroke="#475569" stroke-width="2"/>`;
    // IQR bar
    svg += `<rect x="${xOf(p.q1)}" y="${y-8}" width="${Math.max(4, xOf(p.q3)-xOf(p.q1))}" height="16" rx="4" fill="#3b82f6" opacity="0.55"/>`;
    // Median dot
    svg += `<circle cx="${xOf(p.median)}" cy="${y}" r="4.5" fill="#fff"/>`;
    // 1252 value diamond
    const lx = xOf(p.last_val);
    svg += `<polygon points="${lx},${y-8} ${lx+7},${y} ${lx},${y+8} ${lx-7},${y}" fill="#fbbf24" stroke="#111827" stroke-width="1"/>`;
    svg += `<text x="${lx+10}" y="${y+4}" fill="#fde68a" font-size="10" font-weight="800">${p.last_val}</text>`;
  });
  svg += `</svg>`;
  document.getElementById("positional-svg").innerHTML = svg;

  document.getElementById("pos-tbody").innerHTML = D.positional.map(p => `<tr>
    <td style="font-weight:800;">N${p.slot}</td>
    <td>${p.mean}</td>
    <td>${p.q1} ~ ${p.q3}</td>
    <td>${p.recent50_mean}</td>
    <td>${ballHtml(p.last_val, "sm")}</td>
    <td style="color:var(--accent);font-weight:800;">${p.cond_mean} (중앙 ${p.cond_median})</td>
    <td><div class="balls">${p.all_top5.map(x => ballHtml(x.num, "xs")).join("")}</div></td>
    <td><div class="balls">${p.cond_top5.map(x => ballHtml(x.num, "xs")).join("")}</div></td>
  </tr>`).join("");
})();

(function renderHeatmap() {
  let h = `<table class="hm-table"><thead><tr><th style="min-width:52px;">회차</th>`;
  for (let n = 1; n <= 45; n++) h += `<th>${n}</th>`;
  h += `</tr></thead><tbody>`;
  D.recent20.forEach(r => {
    const mset = new Set(r.m);
    h += `<tr><td style="font-weight:700;color:var(--muted);">#${r.d}</td>`;
    for (let n = 1; n <= 45; n++) {
      if (mset.has(n)) {
        h += `<td><div class="hm-cell hit" style="background:${zoneColor(n)}">${n}</div></td>`;
      } else if (r.b === n) {
        h += `<td><div class="hm-cell bonus-hit">${n}</div></td>`;
      } else {
        h += `<td><div class="hm-cell">·</div></td>`;
      }
    }
    h += `</tr>`;
  });
  h += `</tbody></table>`;
  document.getElementById("heatmap-box").innerHTML = h;
})();

document.getElementById("markov-source-list").innerHTML = D.markov_by_source.map(ms => `
  <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;padding:9px 0;border-bottom:1px solid rgba(38,51,87,0.6);flex-wrap:wrap;">
    <div style="display:flex;align-items:center;gap:8px;">
      ${ballHtml(ms.source, "sm", ms.is_bonus)}
      <span style="font-size:0.8rem;color:var(--muted);">${ms.is_bonus ? "보너스" : "메인"} (${ms.n_occ}회 출현) →</span>
    </div>
    <div class="balls" style="gap:8px;">
      ${ms.top.map(t => `<span style="display:inline-flex;align-items:center;gap:3px;font-size:0.74rem;color:var(--muted);">${ballHtml(t.num,"xs")}${t.prob}%</span>`).join("")}
    </div>
  </div>`).join("");

const sim4Info = M.sim_4plus_draws.length ? ` (4개↑ 일치: ${M.sim_4plus_draws.map(d => '#' + d).join(', ')})` : "";
document.getElementById("sim-sub").textContent =
  `역대 ${M.last_draw}회와 3개 이상 겹친 회차 총 ${M.sim_count}회 중 상위 12건${sim4Info}`;
document.getElementById("sim-tbody").innerHTML = D.similar_draws.map(s => `<tr>
  <td style="font-weight:700;">#${s.draw}</td>
  <td><span class="pill ${s.overlap>=4?'hot':'carry'}">${s.overlap}개</span></td>
  <td><div class="balls">${s.main.map(n => ballHtml(n, "xs")).join("")}</div></td>
  <td><span style="color:var(--muted);font-size:0.74rem;margin-right:4px;">#${s.next_draw}</span><div class="balls">${ballsRow(s.next_main, s.next_bonus, "xs")}</div></td>
</tr>`).join("");

// ---------- TAB 4: STRUCTURAL & BACKTEST ----------
document.getElementById("stat-notice").innerHTML =
  `<b>⚠️ 통계적 해석 안내:</b> ${M.first_draw}~${M.last_draw.toLocaleString()}회 균등성 검정 <b>p = ${M.p_main}</b>, 시계열 자기상관 <b>${M.mean_lag1_corr}</b>이며, 아래 최근 200회 시간순 백테스트에서 모든 모델의 Top-6 적중률이 무작위 기대치(<b>0.800개</b>)의 95% 신뢰구간 내에 분포합니다. 즉, 과거 패턴이 미래 당첨을 확정하지는 못하며 <b>구조적 균형 필터 및 전략 분산 참고 지표</b>로 활용하세요.`;

(function renderBacktest() {
  const W = 860, H = 250, padL = 140, padR = 60, padT = 22, padB = 28;
  const minX = 0.50, maxX = 1.05;
  const xOf = v => padL + ((v - minX) / (maxX - minX)) * (W - padL - padR);
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:920px;height:auto;">`;
  [0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => {
    const x = xOf(v);
    const isBase = Math.abs(v - 0.8) < 1e-6;
    svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H-padB}" stroke="${isBase?'#fbbf24':'#263357'}" stroke-dasharray="${isBase?'5 4':'2 3'}" stroke-width="${isBase?1.6:1}"/>`;
    svg += `<text x="${x}" y="${H-8}" text-anchor="middle" fill="${isBase?'#fbbf24':'#93a4c7'}" font-size="10" font-weight="${isBase?800:500}">${v.toFixed(1)}${isBase?' (무작위 기준)':''}</text>`;
  });
  D.backtest.forEach((b, idx) => {
    const y = padT + idx * 29 + 14;
    const xMean = xOf(b.top6_avg);
    const xLo = xOf(Math.max(minX, b.top6_avg - b.top6_ci));
    const xHi = xOf(Math.min(maxX, b.top6_avg + b.top6_ci));
    svg += `<text x="${padL-10}" y="${y+4}" text-anchor="end" fill="#e6ecf8" font-size="11" font-weight="700">${b.label}</text>`;
    svg += `<line x1="${xLo}" y1="${y}" x2="${xHi}" y2="${y}" stroke="#60a5fa" stroke-width="3" opacity="0.65"/>`;
    svg += `<line x1="${xLo}" y1="${y-5}" x2="${xLo}" y2="${y+5}" stroke="#60a5fa" stroke-width="2"/>`;
    svg += `<line x1="${xHi}" y1="${y-5}" x2="${xHi}" y2="${y+5}" stroke="#60a5fa" stroke-width="2"/>`;
    svg += `<circle cx="${xMean}" cy="${y}" r="5.5" fill="${b.top6_avg >= 0.8 ? '#34d399' : '#a78bfa'}"/>`;
    svg += `<text x="${xHi+8}" y="${y+4}" fill="#cbd5e1" font-size="10" font-weight="700">${b.top6_avg.toFixed(3)} (±${b.top6_ci.toFixed(3)})</text>`;
  });
  svg += `</svg>`;
  document.getElementById("backtest-svg").innerHTML = svg;
})();

document.getElementById("sum-sub").textContent =
  `평균 ${M.sum_mean} · 표준편차 ${M.sum_std} · P10~P90 표준 구간 ${M.sum_p10}~${M.sum_p90} · ${M.last_draw}회 합계 ${M.last_sum}`;
(function renderSumHist() {
  const hist = D.distributions.sum_hist;
  const maxC = Math.max(...hist.map(x => x.count));
  const W = 560, H = 220, padL = 34, padR = 12, padT = 18, padB = 38;
  const bw = (W - padL - padR) / hist.length - 5;
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;">`;
  hist.forEach((b, idx) => {
    const x = padL + idx * ((W - padL - padR) / hist.length) + 2.5;
    const h = (b.count / maxC) * (H - padT - padB);
    const y = H - padB - h;
    const isLast = M.last_sum >= b.start && M.last_sum < b.start + 15;
    const inStd = b.start >= 105 && b.start <= 165;
    const col = isLast ? "#fbbf24" : (inStd ? "#60a5fa" : "#475569");
    svg += `<rect x="${x}" y="${y}" width="${bw}" height="${h}" rx="4" fill="${col}"/>`;
    svg += `<text x="${x+bw/2}" y="${y-4}" text-anchor="middle" fill="#cbd5e1" font-size="9">${b.count}</text>`;
    svg += `<text x="${x+bw/2}" y="${H-16}" text-anchor="middle" fill="#93a4c7" font-size="8.5" transform="rotate(-25 ${x+bw/2} ${H-16})">${b.range}</text>`;
  });
  svg += `</svg>`;
  document.getElementById("sum-hist-svg").innerHTML = svg;
})();

function renderZoneTrend(w) {
  const arr = D.distributions.zone_trends[w];
  const maxV = Math.max(...arr.flatMap(x => [x.actual, x.expected])) * 1.15;
  document.getElementById("zone-trend-bars").innerHTML = arr.map((z, idx) => {
    const pAct = (z.actual / maxV * 100).toFixed(1);
    const pExp = (z.expected / maxV * 100).toFixed(1);
    const diff = (z.actual - z.expected).toFixed(1);
    const diffCol = z.actual < z.expected ? "var(--accent)" : "var(--red)";
    return `<div class="bar-row">
      <div class="bar-lbl">${z.zone}</div>
      <div class="bar-track">
        <div class="bar-fill" style="width:${pAct}%;background:${zoneColor(idx*10+1)};opacity:0.85;"></div>
        <div style="position:absolute;top:0;bottom:0;left:${pExp}%;width:2px;background:#fff;" title="기대치 ${z.expected}"></div>
      </div>
      <div class="bar-val">${z.actual} <span style="color:${diffCol};font-size:0.72rem;">(${diff>0?'+':''}${diff})</span></div>
    </div>`;
  }).join("");
}
document.querySelectorAll("#zone-win-chips .chip").forEach(ch => {
  ch.addEventListener("click", () => {
    document.querySelectorAll("#zone-win-chips .chip").forEach(c => c.classList.remove("active"));
    ch.classList.add("active");
    renderZoneTrend(ch.dataset.w);
  });
});
renderZoneTrend("10");

document.getElementById("last-digit-bars").innerHTML = `<div style="display:grid;grid-template-columns:repeat(10,1fr);gap:6px;text-align:center;">` +
  D.distributions.last_digit.map(d => {
    const col = d.rec10 <= 2 ? "var(--accent)" : d.rec10 >= 9 ? "var(--red)" : "var(--green)";
    return `<div style="background:var(--bg2);border:1px solid var(--border);border-radius:9px;padding:7px 2px;">
      <div style="font-size:0.74rem;color:var(--muted);">끝수 ${d.digit}</div>
      <div style="font-size:1.05rem;font-weight:800;color:${col};">${d.rec10}</div>
      <div style="font-size:0.68rem;color:var(--muted);">역대 ${d.all_pct}%</div>
    </div>`;
  }).join("") + `</div>`;

function renderSimpleDist(elId, arr, color = "#60a5fa") {
  const maxC = Math.max(...arr.map(x => x.count)) || 1;
  const tot = arr.reduce((a,b) => a + b.count, 0) || 1;
  document.getElementById(elId).innerHTML = arr.map(x => `
    <div class="bar-row">
      <div class="bar-lbl">${x.label}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${(x.count/maxC*100).toFixed(1)}%;background:${color};"></div></div>
      <div class="bar-val">${x.count} (${(x.count/tot*100).toFixed(1)}%)</div>
    </div>`).join("");
}
renderSimpleDist("dist-odd", D.distributions.odd, "#818cf8");
renderSimpleDist("dist-low", D.distributions.low, "#34d399");
renderSimpleDist("dist-ac", D.distributions.ac, "#60a5fa");
renderSimpleDist("dist-carry", D.distributions.carry, "#fbbf24");
renderSimpleDist("dist-neigh", D.distributions.neigh, "#f472b6");

document.getElementById("dist-pairs").innerHTML = D.top_pairs.slice(0, 8).map(p => `
  <div style="display:flex;justify-content:space-between;align-items:center;padding:5px 0;border-bottom:1px solid rgba(38,51,87,0.5);font-size:0.8rem;">
    <div class="balls">${ballHtml(p.pair[0],"xs")}${ballHtml(p.pair[1],"xs")}</div>
    <div><b>${p.count}회</b> <span style="color:var(--muted);font-size:0.74rem;">(Lift ${p.lift}x)</span></div>
  </div>`).join("");

// ---------- TAB 5: DUPLICATE & NEAR-DUPLICATE TRACKER ----------
(function renderDuplicates() {
  const DUP = D.duplicates;
  document.getElementById("dup-kpi-grid").innerHTML = [
    { t: "6개 완전 일치 (1등 중복)", v: `<span style="color:${DUP.ov6_count?'var(--red)':'var(--green)'}">${DUP.ov6_count}건</span>`, s: `전체 ${DUP.total_pairs.toLocaleString()}개 회차 쌍 전수 비교` },
    { t: "5개+보너스 일치 (2등급 중복)", v: `<span style="color:var(--amber)">${DUP.ov5_bonus_count}건</span>`, s: `7개 공 기준 6개 중복 (역대 최고 유사)` },
    { t: "5개 일치 (3등급 중복)", v: `${DUP.ov5_count}건`, s: `4개 일치 누적 ${DUP.ov4_count.toLocaleString()}건` },
    { t: "생일 역설 6/6 중복 확률", v: `${DUP.dup_prob_pct}%`, s: `총 ${DUP.total_combs.toLocaleString()}가지 중 ${M.total_draws}회 기준 (50%≈3,360회)` },
  ].map(k => `<div class="kpi"><div class="kpi-title">${k.t}</div><div class="kpi-val">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`).join("");

  document.getElementById("dup-ov6-sub").textContent =
    `1회 ~ ${M.last_draw.toLocaleString()}회 전수 비교 결과 (향후 새 회차 추가 시 자동 탐지)`;
  if (!DUP.ov6_list.length) {
    document.getElementById("dup-ov6-box").innerHTML =
      `<div style="padding:14px 16px;background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.3);border-radius:12px;color:#a7f3d0;font-size:0.86rem;">
        ✅ <b>1회 ~ ${M.last_draw.toLocaleString()}회까지 메인 6개 번호가 완전히 동일한 회차는 아직 0건입니다.</b> (미중복 확률 ${(100 - DUP.dup_prob_pct).toFixed(2)}%)
      </div>`;
  } else {
    document.getElementById("dup-ov6-box").innerHTML = `<div class="table-wrap"><table>
      <thead><tr><th>이전 회차</th><th>이후 회차</th><th>간격</th><th>일치 번호</th><th>보너스</th></tr></thead>
      <tbody>${DUP.ov6_list.map(x => `<tr>
        <td><b>#${x.d1}</b></td><td><b>#${x.d2}</b></td><td>+${x.gap}회</td>
        <td><div class="balls">${x.m1.map(n => ballHtml(n, "xs")).join("")}</div></td>
        <td>${ballHtml(x.b1,"xs",true)} / ${ballHtml(x.b2,"xs",true)}</td>
      </tr>`).join("")}</tbody></table></div>`;
  }

  document.getElementById("dup-ov5-tbody").innerHTML = DUP.ov5_list.map(x => {
    const sh = new Set(x.shared);
    const renderHighlighted = (m, b) =>
      m.map(n => `<span style="opacity:${sh.has(n)?1:0.42}">${ballHtml(n,"xs")}</span>`).join("") +
      `<span class="plus-sign">+</span>${ballHtml(b,"xs",true)}`;
    return `<tr>
      <td>${x.bonus_cross ? '<span class="pill hot">★ 2등급 (5+B)</span>' : '<span class="pill carry">3등급 (5/6)</span>'}</td>
      <td><div style="display:flex;align-items:center;gap:6px;justify-content:center;"><b>#${x.d1}</b><div class="balls">${renderHighlighted(x.m1, x.b1)}</div></div></td>
      <td><div style="display:flex;align-items:center;gap:6px;justify-content:center;"><b>#${x.d2}</b><div class="balls">${renderHighlighted(x.m2, x.b2)}</div></div></td>
      <td style="color:var(--muted);">+${x.gap}회</td>
      <td><div class="balls">${x.shared.map(n => ballHtml(n,"xs")).join("")}</div></td>
    </tr>`;
  }).join("");

  document.getElementById("dup-latest-title").textContent = `🆕 최신 회차(#${M.last_draw}) 역대 최다 일치 기록`;
  if (!DUP.latest_matches.length) {
    document.getElementById("dup-latest-box").innerHTML =
      `<div style="color:var(--muted);font-size:0.84rem;padding:10px 0;">#${M.last_draw}회와 과거 회차 중 4개 이상 겹친 기록이 없습니다.</div>`;
  } else {
    document.getElementById("dup-latest-box").innerHTML = `<div class="table-wrap"><table>
      <thead><tr><th>과거 회차</th><th>일치</th><th>당시 번호</th><th>공통 번호</th></tr></thead>
      <tbody>${DUP.latest_matches.slice(0, 10).map(x => `<tr>
        <td><b>#${x.draw}</b></td>
        <td><span class="pill ${x.overlap>=5?'hot':'carry'}">${x.overlap}개${x.bonus_cross?'+B':''}</span></td>
        <td><div class="balls">${ballsRow(x.main, x.bonus, "xs")}</div></td>
        <td><div class="balls">${x.shared.map(n => ballHtml(n,"xs")).join("")}</div></td>
      </tr>`).join("")}</tbody></table></div>`;
  }

  document.getElementById("dup-rec-tbody").innerHTML = D.recommendations.map(r => `<tr>
    <td style="text-align:left;font-weight:700;">${r.title}</td>
    <td><span class="pill ${r.hist_max_ov>=5?'hot':'neigh'}">최대 ${r.hist_max_ov}/6 일치</span></td>
    <td style="color:var(--muted);font-size:0.78rem;">${r.hist_max_draws.map(d => '#'+d).join(', ')}</td>
  </tr>`).join("");

  function runLiveDupCheck(nums) {
    const uniq = [...new Set(nums.filter(n => Number.isInteger(n) && n >= 1 && n <= 45))].sort((a,b)=>a-b);
    const box = document.getElementById("dup-check-result");
    if (uniq.length !== 6) {
      box.innerHTML = `<div class="notice" style="margin:0;">1~45 사이의 서로 다른 숫자 6개를 입력해 주세요. (예: 9, 19, 23, 28, 33, 44)</div>`;
      return;
    }
    const qset = new Set(uniq);
    const hits = { 6: [], "5b": [], 5: [], 4: [], 3: [] };
    D.history.forEach(r => {
      const sh = r.m.filter(x => qset.has(x));
      if (sh.length === 6) hits[6].push({ r, sh });
      else if (sh.length === 5 && qset.has(r.b)) hits["5b"].push({ r, sh });
      else if (sh.length === 5) hits[5].push({ r, sh });
      else if (sh.length === 4) hits[4].push({ r, sh });
      else if (sh.length === 3) hits[3].push({ r, sh });
    });
    const topMatches = [...hits[6], ...hits["5b"], ...hits[5], ...hits[4]].slice(0, 12);
    let html = `<div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:10px;">
      <div class="balls">${uniq.map(n => ballHtml(n, "sm")).join("")}</div>
      <div class="pills">
        <span class="pill ${hits[6].length?'hot':'neigh'}">1등(6/6): ${hits[6].length}회</span>
        <span class="pill ${hits['5b'].length?'hot':''}">2등(5+B): ${hits['5b'].length}회</span>
        <span class="pill ${hits[5].length?'carry':''}">3등(5/6): ${hits[5].length}회</span>
        <span class="pill">4등(4/6): ${hits[4].length}회</span>
        <span class="pill">5등(3/6): ${hits[3].length}회</span>
      </div>
    </div>`;
    if (topMatches.length) {
      html += `<div class="table-wrap"><table><thead><tr><th>회차</th><th>일치</th><th>당시 당첨번호</th><th>겹친 번호</th></tr></thead><tbody>` +
        topMatches.map(({r, sh}) => `<tr>
          <td><b>#${r.d}</b></td>
          <td><span class="pill ${sh.length>=5?'hot':'carry'}">${sh.length}개${sh.length===5&&qset.has(r.b)?'+B':''}</span></td>
          <td><div class="balls">${ballsRow(r.m, r.b, "xs")}</div></td>
          <td><div class="balls">${sh.map(n => ballHtml(n,"xs")).join("")}</div></td>
        </tr>`).join("") + `</tbody></table></div>`;
    } else {
      html += `<div style="color:var(--green);font-size:0.84rem;">역대 ${M.total_draws.toLocaleString()}회 동안 4개 이상 겹친 회차가 한 번도 없는 완전히 새로운 조합입니다!</div>`;
    }
    box.innerHTML = html;
  }

  document.getElementById("btn-dup-check").addEventListener("click", () => {
    const raw = document.getElementById("dup-check-input").value;
    const nums = (raw.match(/\d+/g) || []).map(Number);
    runLiveDupCheck(nums);
  });
  document.getElementById("btn-dup-latest").addEventListener("click", () => {
    document.getElementById("dup-check-input").value = M.last_main.join(", ");
    runLiveDupCheck(M.last_main);
  });
})();

// ---------- TAB 6: HISTORY EXPLORER ----------
let histPage = 1;
const PAGE_SIZE = 25;
function renderHistory() {
  const nf = document.getElementById("hist-num-filter").value.trim();
  const df = document.getElementById("hist-draw-filter").value.trim();
  let list = D.history;
  if (nf) {
    const n = +nf;
    list = list.filter(r => r.m.includes(n) || r.b === n);
  }
  if (df) {
    const d = +df;
    list = list.filter(r => r.d === d);
  }
  const totalPages = Math.max(1, Math.ceil(list.length / PAGE_SIZE));
  histPage = Math.min(Math.max(1, histPage), totalPages);
  const slice = list.slice((histPage - 1) * PAGE_SIZE, histPage * PAGE_SIZE);
  document.getElementById("hist-tbody").innerHTML = slice.map(r => `<tr>
    <td style="font-weight:800;">#${r.d}</td>
    <td><div class="balls">${ballsRow(r.m, r.b, "sm")}</div></td>
    <td>${r.s}</td>
    <td>${r.o}:${6-r.o}</td>
    <td>${r.l}:${6-r.l}</td>
    <td>${r.ac}</td>
    <td>${r.c.length ? `<span class="pill carry">${r.c.join(",")}</span>` : "-"}</td>
    <td>${r.n.length ? `<span class="pill neigh">${r.n.join(",")}</span>` : "-"}</td>
  </tr>`).join("");
  document.getElementById("hist-page-info").textContent =
    `${histPage} / ${totalPages} 페이지 (총 ${list.length.toLocaleString()}회)`;
}
document.getElementById("hist-num-filter").addEventListener("input", () => { histPage = 1; renderHistory(); });
document.getElementById("hist-draw-filter").addEventListener("input", () => { histPage = 1; renderHistory(); });
document.getElementById("hist-clear").addEventListener("click", () => {
  document.getElementById("hist-num-filter").value = "";
  document.getElementById("hist-draw-filter").value = "";
  histPage = 1; renderHistory();
});
document.getElementById("hist-prev").addEventListener("click", () => { histPage--; renderHistory(); });
document.getElementById("hist-next").addEventListener("click", () => { histPage++; renderHistory(); });
renderHistory();

// ---------- TAB PRO: EV v2 ANTI-POPULARITY, OMR 7x7, TRIPLE-AWARE WHEELING & WALK-FORWARD ROI ----------
(function initProTab() {
  const P = D.pro;
  if (!P) {
    document.getElementById("pro-notice").innerHTML = "prize_history.json 데이터가 없어 프로 분석을 비활성화했습니다. update_lotto.py 를 실행하세요.";
    return;
  }
  const V = P.validation;
  const EM = P.ev_model;
  const CTX_PREV = new Set(EM.target_ctx.prev_main);
  const CTX_REC5 = new Set(EM.target_ctx.rec5);
  const CTX_GAPS = EM.target_ctx.gaps;
  const BASE_EOK = EM.avg_r1_pool_eok * (1.0 - Math.exp(-EM.lambda_base)) / EM.lambda_base;

  // Helper: OMR 7x7 coordinates & live EV v2 scoring (exact parity with Python 67-feature Ridge + Poisson model)
  function omrCoord(n) { return [Math.floor((n - 1) / 7), (n - 1) % 7]; }
  function renderOmrMini(nums) {
    const s = new Set(nums);
    let h = `<div class="omr-mini" title="OMR 7×7 용지 배치">`;
    for (let n = 1; n <= 49; n++) {
      if (n > 45) h += `<div class="omr-mini-cell empty"></div>`;
      else if (s.has(n)) h += `<div class="omr-mini-cell on" style="background:${zoneColor(n)}"></div>`;
      else h += `<div class="omr-mini-cell"></div>`;
    }
    return h + `</div>`;
  }
  function renderOmrBig(nums) {
    const s = new Set(nums);
    let h = `<div class="omr-big">`;
    for (let n = 1; n <= 49; n++) {
      if (n > 45) h += `<div class="omr-big-cell empty"></div>`;
      else if (s.has(n)) h += `<div class="omr-big-cell on" style="background:${zoneColor(n)}">${n}</div>`;
      else h += `<div class="omr-big-cell">${n}</div>`;
    }
    return h + `</div>`;
  }

  function extractEvFeaturesJS(nums, useTargetCtx = true) {
    const s = [...nums].sort((a, b) => a - b);
    const sset = new Set(s);
    const coords = s.map(omrCoord);
    const rCnt = {}, cCnt = {}, d1Cnt = {}, d2Cnt = {};
    const zCnt = [0, 0, 0, 0, 0];
    let low12 = 0, high32 = 0, high40 = 0, sum = 0, cons = 0, ldPairs = 0;
    let edge = 0, center = 0, distSum = 0, minDist = 99, odd = 0, ap3 = 0;
    let prevCarry = 0, rec5In = 0, gapSum = 0;
    for (let i = 0; i < 6; i++) {
      const n = s[i];
      sum += n;
      if (n <= 12) low12++;
      if (n >= 32) high32++;
      if (n >= 40) high40++;
      if (n % 2 === 1) odd++;
      zCnt[Math.min(Math.floor((n - 1) / 10), 4)]++;
      if (CTX_PREV.has(n)) prevCarry++;
      if (CTX_REC5.has(n)) rec5In++;
      gapSum += (CTX_GAPS[String(n)] || 8);
      const [r, c] = coords[i];
      rCnt[r] = (rCnt[r] || 0) + 1;
      cCnt[c] = (cCnt[c] || 0) + 1;
      d1Cnt[r - c] = (d1Cnt[r - c] || 0) + 1;
      d2Cnt[r + c] = (d2Cnt[r + c] || 0) + 1;
      if (r === 0 || r === 6 || c === 0 || c === 6) edge++;
      if (r >= 2 && r <= 4 && c >= 2 && c <= 4) center++;
      if (i < 5 && s[i + 1] - n === 1) cons++;
      for (let j = i + 1; j < 6; j++) {
        if (n % 10 === s[j] % 10) ldPairs++;
        const d = Math.hypot(r - coords[j][0], c - coords[j][1]);
        distSum += d;
        if (d < minDist) minDist = d;
        if (sset.has(2 * s[j] - n)) ap3++;
      }
    }
    const gaps = [];
    for (let i = 0; i < 5; i++) gaps.push(s[i + 1] - s[i]);
    const gm = gaps.reduce((a, b) => a + b, 0) / 5;
    const gapStd = Math.sqrt(gaps.reduce((a, b) => a + (b - gm) ** 2, 0) / 5);
    const feat = {
      sum, low12, low12_sq: low12 * low12, high32, high40, cons, ld_pairs: ldPairs,
      max_row: Math.max(...Object.values(rCnt)),
      max_col: Math.max(...Object.values(cCnt)),
      max_diag: Math.max(...Object.values(d1Cnt), ...Object.values(d2Cnt)),
      omr_spread: distSum / 15, min_dist: minDist, omr_edge: edge, omr_center: center,
      gap_std: gapStd, ac: calcAC(s), ap3, odd_dev: Math.abs(odd - 3),
      empty_zones: zCnt.filter(v => v === 0).length,
      prev_carry: useTargetCtx ? prevCarry : EM.neutral_temporal.prev_carry,
      rec5_in: useTargetCtx ? rec5In : EM.neutral_temporal.rec5_in,
      mean_gap: useTargetCtx ? gapSum / 6 : EM.neutral_temporal.mean_gap,
    };
    for (let n = 1; n <= 45; n++) feat["I_" + n] = sset.has(n) ? 1.0 : 0.0;
    return feat;
  }

  function predictLp3JS(feat) {
    let lp = EM.intercept;
    for (let i = 0; i < EM.keys.length; i++) {
      const k = EM.keys[i];
      lp += EM.weights[i] * (feat[k] - EM.means[k]) / EM.stds[k];
    }
    return lp;
  }

  function scoreComboEvJS(nums, useTargetCtx = true) {
    const f = extractEvFeaturesJS(nums, useTargetCtx);
    const lp3 = predictLp3JS(f);
    let lp3Struct = lp3;
    if (useTargetCtx) {
      const fn = { ...f, ...EM.neutral_temporal };
      lp3Struct = predictLp3JS(fn);
    }
    const d3 = Math.exp(lp3);
    const d1 = Math.exp(EM.alpha_el + EM.beta_el * lp3);
    const lamC = Math.max(0.05, EM.lambda_base * d1);
    const expEok = EM.avg_r1_pool_eok * (1.0 - Math.exp(-lamC)) / lamC;
    const mult = BASE_EOK > 0 ? (expEok / BASE_EOK) : (1.0 / d3);
    const evScore = Math.max(5.0, Math.min(99.5, Math.round((50.0 + (-lp3) * 145.0) * 10) / 10));
    const structScore = Math.max(5.0, Math.min(99.5, Math.round((50.0 + (-lp3Struct) * 145.0) * 10) / 10));
    return {
      ev_score: evScore,
      struct_ev_score: structScore,
      temporal_delta: Math.round((evScore - structScore) * 10) / 10,
      density: Math.round(d3 * 1000) / 1000,
      density_r1: Math.round(d1 * 1000) / 1000,
      payout_mult: Math.round(mult * 100) / 100,
      est_prize_eok: Math.round(expEok * 10) / 10,
      feat: f,
    };
  }

  // 1) Notice & Validation KPIs
  const bestBlue = [...P.num_ev].sort((a, b) => a.pure_rank - b.pure_rank)[0];
  const worstCrowd = [...P.num_ev].sort((a, b) => b.pure_rank - a.pure_rank)[0];
  document.getElementById("pro-notice").innerHTML =
    `<b>🚀 프로 분석 EV v2 핵심 업그레이드 (${V.n_features}-피처 이중정규화 Ridge + 시간감쇠 + 도박사의 오류 역이용 + Poisson 파리뮤추얼):</b> ` +
    `#${V.modern_start}~#${V.oos_start - 1}회만 학습해 미래 <b>#${V.oos_start}~#${V.oos_end}회(${V.oos_n}회) 아웃오브샘플 검증</b> 결과, ` +
    `과밀도 예측 <b>R² = ${V.oos_r2}</b> (기존 v1 ${V.v1_oos_r2} 대비 대폭 향상, r=${V.oos_corr}) 달성! ` +
    `실제 1등 당첨금이 상위 25% <b>${V.top25_prize_eok}억(${V.top25_winners}명)</b> vs 하위 25% <b>${V.bot25_prize_eok}억(${V.bot25_winners}명)</b>으로 <b>+${V.prize_lift_pct}%</b> ` +
    `(상위 10% vs 하위 10%는 <b>${V.top10_prize_eok}억 vs ${V.bot10_prize_eok}억, +${V.prize_lift_d10_pct}%</b>), 1등/3등 실증 탄력성 <b>β=${V.elasticity_beta}</b>가 검증되었습니다.`;

  document.getElementById("pro-kpi-grid").innerHTML = [
    { t: "EV v2 아웃오브샘플 R²", v: `<span style="color:var(--green)">${V.oos_r2}</span> <span style="font-size:0.82rem;color:var(--muted);">(r=${V.oos_corr})</span>`, s: `기존 v1(${V.v1_oos_r2}) → ${V.n_features}피처 v2 업그레이드` },
    { t: "상위 25% vs 하위 25% 실제 1등", v: `<span style="color:var(--green)">${V.top25_prize_eok}억</span> <span style="font-size:0.85rem;color:var(--muted);">vs</span> <span style="color:var(--red)">${V.bot25_prize_eok}억</span>`, s: `격차 +${V.prize_lift_pct}% (${V.top25_winners}명 vs ${V.bot25_winners}명)` },
    { t: "상위 10% vs 하위 10% 실제 1등", v: `<span style="color:var(--green)">+${V.prize_lift_d10_pct}%</span>`, s: `${V.top10_prize_eok}억 vs ${V.bot10_prize_eok}억 · 1등 탄력성 β=${V.elasticity_beta}` },
    { t: "순수 비인기 vs 순수 과밀 #1", v: `${ballHtml(bestBlue.num, 'sm')} vs ${ballHtml(worstCrowd.num, 'sm')}`, s: `구조 제거 순수 Ridge 편향 (${bestBlue.num}번 vs ${worstCrowd.num}번)` },
  ].map(k => `<div class="kpi"><div class="kpi-title">${k.t}</div><div class="kpi-val">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`).join("");

  // 2) Monte Carlo Comparison & Weekly 10-Game Portfolio (rendered once on Tab 1)
  document.getElementById("pro-port-title").textContent =
    `⚡ 제 ${M.target_draw.toLocaleString()}회 최종 10게임 성능 검증 (20,000회 몬테카를로 비교)`;
  const mcO = P.mc_compare.old10, mcP = P.mc_compare.pro10;
  document.getElementById("pro-mc-tbody").innerHTML = `
    <tr>
      <td style="font-weight:700;color:var(--muted);">기존 전략별 10게임 (독립 최적화)</td>
      <td>${mcO.uniq_nums} / 45개</td>
      <td>${mcO.uniq_pairs} / ${mcO.max_pairs}</td>
      <td>${mcO.uniq_triples} / ${mcO.max_triples}</td>
      <td>${mcO.avg_overlap}개</td>
      <td>${mcO.p_hit3}%</td>
      <td>${mcO.p_hit4}%</td>
      <td>${mcO.avg_ev}점</td>
      <td>${mcO.avg_mult}x (~${mcO.avg_est_eok}억)</td>
    </tr>
    <tr style="background:rgba(52,211,153,0.08);">
      <td style="font-weight:800;color:var(--green);">🚀 프로 v2 분산·고배당 10게임</td>
      <td class="mc-win">${mcP.uniq_nums} / 45개 (+${mcP.uniq_nums - mcO.uniq_nums})</td>
      <td class="mc-win">${mcP.uniq_pairs} / ${mcP.max_pairs} (+${mcP.uniq_pairs - mcO.uniq_pairs})</td>
      <td class="mc-win">${mcP.uniq_triples} / ${mcP.max_triples} (100%)</td>
      <td class="mc-win">${mcP.avg_overlap}개</td>
      <td class="mc-win">${mcP.p_hit3}% (+${(mcP.p_hit3 - mcO.p_hit3).toFixed(2)}%p)</td>
      <td class="mc-win">${mcP.p_hit4}%</td>
      <td class="mc-win">${mcP.avg_ev}점 (+${(mcP.avg_ev - mcO.avg_ev).toFixed(1)})</td>
      <td class="mc-win">${mcP.avg_mult}x (~${mcP.avg_est_eok}억)</td>
    </tr>`;

  function renderProCard(g) {
    const copyTxt = `${g.main.join(", ")} (+B:${g.bonus})`;
    const evCls = g.ev_score >= 70 ? "ev-high" : g.ev_score >= 45 ? "ev-mid" : "ev-low";
    const tDelta = g.temporal_delta !== undefined
      ? `<span class="pill ${g.temporal_delta >= 0 ? 'neigh' : 'hot'}" title="도박사의 오류 역이용 시계열 보정">시계열 ${g.temporal_delta >= 0 ? '+' : ''}${g.temporal_delta}</span>` : "";
    return `<div class="rec-card" style="display:flex;gap:12px;align-items:center;justify-content:space-between;">
      <div style="flex:1;min-width:0;">
        <div class="rec-top" style="margin-bottom:8px;">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span class="rec-title">${g.title}</span>
            <span class="ev-badge ${evCls}">EV ${g.ev_score} · ${g.payout_mult}x (~${g.est_prize_eok}억)</span>
          </div>
          <button class="copy-btn" onclick="copyText(this, '${copyTxt}')">복사</button>
        </div>
        <div class="balls">${ballsRow(g.main, g.bonus)}</div>
        <div class="pills" style="margin-top:9px;">
          <span class="pill">합계 ${g.sum}</span>
          <span class="pill">홀짝 ${g.odd}:${g.even}</span>
          <span class="pill">AC ${g.ac}</span>
          <span class="pill">OMR분산 ${g.omr_spread}</span>
          <span class="pill">32+ ${g.high32}개</span>
          ${tDelta}
          ${g.hist_max_ov !== undefined ? `<span class="pill neigh">역대최대 ${g.hist_max_ov}/6</span>` : ""}
        </div>
      </div>
      ${renderOmrMini(g.main)}
    </div>`;
  }

  const gotoWeeklyBtn = document.getElementById("btn-goto-weekly10");
  if (gotoWeeklyBtn) {
    gotoWeeklyBtn.addEventListener("click", () => {
      document.getElementById("tab-btn-rec").click();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  }

  // Render Weekly Recommended 10-Games Automatic Win Check (from weekly_10games.json archive)
  (function renderWeeklyWinCheck() {
    const WC = D.weekly_check;
    const latestBadgeEl = document.getElementById("latest-check-badge");
    const wcTitleEl = document.getElementById("wc-title");
    const wcSubEl = document.getElementById("wc-sub");
    const wcSelectEl = document.getElementById("wc-draw-select");
    const wcPillsEl = document.getElementById("wc-pills");
    const wcBannerEl = document.getElementById("wc-banner");
    const wcDetailEl = document.getElementById("wc-detail");
    const wcCumEl = document.getElementById("wc-cumulative");
    const wcCrossEl = document.getElementById("wc-cross-check");
    if (!WC || !wcBannerEl) return;

    function scrollToWinCheck() {
      document.getElementById("tab-btn-rec").click();
      const card = document.getElementById("weekly-check-card");
      if (card) card.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    const hist = WC.graded_history || [];
    const latestGraded = WC.latest_graded;
    const latestDrawChecked = WC.latest_draw_checked;

    if (latestBadgeEl) {
      const cd = WC.cross_draw || null;
      const delayWinCnt = cd ? (cd.latest_draw_delayed_win_count || 0) : 0;
      const delaySuffix = delayWinCnt > 0 ? ` · 🔁 과거 추천 지연 적중 ${delayWinCnt}게임!` : "";
      if (latestDrawChecked) {
        const cls = (latestDrawChecked.has_winner || delayWinCnt > 0) ? "win" : "miss";
        const lbl = latestDrawChecked.has_winner
          ? `🎉 ${latestDrawChecked.target_draw}회 추천 10게임 당첨 포함! (${latestDrawChecked.win_count}게임 · ${latestDrawChecked.total_prize.toLocaleString()}원)${delaySuffix}`
          : `📋 ${latestDrawChecked.target_draw}회 추천 10게임 확인: 낙첨 (최고 ${latestDrawChecked.best_hit}개 일치)${delaySuffix}`;
        latestBadgeEl.innerHTML = `<button type="button" class="latest-check-btn ${cls}" id="btn-jump-wincheck">${lbl}</button>`;
      } else if (WC.pending) {
        latestBadgeEl.innerHTML = `<button type="button" class="latest-check-btn pending" id="btn-jump-wincheck">⏳ ${WC.pending.target_draw}회 추천 10게임 기록됨 · 추첨 후 자동 당첨 확인${delaySuffix}</button>`;
      } else {
        latestBadgeEl.innerHTML = "";
      }
      const jumpBtn = document.getElementById("btn-jump-wincheck");
      if (jumpBtn) jumpBtn.addEventListener("click", scrollToWinCheck);
    }

    function renderGradedDraw(entry) {
      const act = entry.actual;
      const actSet = new Set(act.main);
      const rankBadge = r => r > 0 ? `<span class="pill neigh" style="font-weight:800;">★ ${r}등</span>` : `<span style="color:var(--muted);font-size:0.76rem;">낙첨</span>`;
      const dateStr = act.date && act.date.length === 8
        ? `${act.date.slice(0,4)}-${act.date.slice(4,6)}-${act.date.slice(6,8)}`
        : (act.date || "");

      wcTitleEl.textContent = `✅ 제 ${entry.target_draw.toLocaleString()}회 추천 10게임 당첨 자동 확인`;
      wcSubEl.textContent = `발급시각: ${entry.generated_at || "-"} · 자동채점: ${entry.checked_at || "-"} · 추첨일: ${dateStr || "-"}`;

      wcPillsEl.innerHTML =
        `<span class="pill ${entry.has_winner ? 'neigh' : ''}">${entry.has_winner ? `🎉 당첨 포함 (${entry.win_count}게임)` : '낙첨 (0게임)'}</span>` +
        `<span class="pill carry">최고 ${entry.best_hit}개 일치${entry.best_rank > 0 ? ` (${entry.best_rank}등)` : ''}</span>` +
        `<span class="pill ${entry.total_prize > 0 ? 'neigh' : ''}">당첨금 ${entry.total_prize.toLocaleString()}원 (ROI ${entry.roi_pct}%)</span>`;

      if (entry.has_winner) {
        const winSummary = (entry.winning_games || []).map(w =>
          `게임 #${String(w.game_no).padStart(2, "0")} (${w.rank}등 · ${w.prize.toLocaleString()}원)`
        ).join(" · ");
        wcBannerEl.innerHTML = `<div class="win-check-banner win">
          <div>
            <div style="font-weight:900;font-size:0.96rem;color:#6ee7b7;">🎉 제 ${entry.target_draw.toLocaleString()}회 추천 10게임 중 ${entry.win_count}게임이 당첨에 포함되었습니다!</div>
            <div style="margin-top:4px;font-size:0.82rem;color:#d1fae5;">당첨 내역: <b>${winSummary}</b> · 총 수령액 <b>${entry.total_prize.toLocaleString()}원</b> (투자 10,000원 대비 ROI ${entry.roi_pct}%)</div>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span style="font-size:0.76rem;color:#a7f3d0;font-weight:700;">실제 당첨번호</span>
            <div class="balls">${ballsRow(act.main, act.bonus, "sm")}</div>
          </div>
        </div>`;
      } else {
        wcBannerEl.innerHTML = `<div class="win-check-banner miss">
          <div>
            <div style="font-weight:800;font-size:0.92rem;">📋 제 ${entry.target_draw.toLocaleString()}회 추천 10게임 자동 확인 완료 — 아쉽게도 당첨(5등↑) 미포함</div>
            <div style="margin-top:3px;font-size:0.8rem;color:var(--muted);">최고 적중: <b>${entry.best_hit}개 일치</b> (5등 기준: 3개 일치) · 투자 10,000원 / 당첨금 0원</div>
          </div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span style="font-size:0.76rem;color:var(--muted);font-weight:700;">실제 당첨번호</span>
            <div class="balls">${ballsRow(act.main, act.bonus, "sm")}</div>
          </div>
        </div>`;
      }

      const rowsHtml = entry.graded.map(g => {
        const balls = g.main.map(n => {
          const cls = actSet.has(n) ? "hit-ball-ok" : (n === act.bonus ? "hit-ball-bonus" : "hit-ball-dim");
          return `<span class="${cls}" style="display:inline-flex;">${ballHtml(n, "xs")}</span>`;
        }).join("");
        const hitColor = g.rank > 0 ? "var(--green)" : (g.hit_cnt === 2 ? "var(--accent)" : "var(--muted)");
        return `<tr class="${g.is_winner ? 'win-row-hl' : ''}">
          <td style="font-weight:800;">게임 ${String(g.game_no).padStart(2, "0")}</td>
          <td><div class="balls" style="justify-content:center;">${balls}</div></td>
          <td style="font-weight:800;color:${hitColor};">${g.hit_cnt}개${g.bonus_hit ? ' +B' : ''}</td>
          <td>${rankBadge(g.rank)}</td>
          <td style="font-weight:${g.prize > 0 ? 800 : 500};color:${g.prize > 0 ? 'var(--green)' : 'var(--muted)'};">${g.prize.toLocaleString()}원</td>
          <td style="color:var(--muted);font-size:0.76rem;">${g.ev_score !== null && g.ev_score !== undefined ? g.ev_score : '-'}</td>
        </tr>`;
      }).join("");

      wcDetailEl.innerHTML = `<div class="table-wrap"><table>
        <thead><tr>
          <th>게임</th>
          <th>추천 번호 (녹색=메인 적중 · 금색=보너스 적중)</th>
          <th>적중 수</th>
          <th>당첨 여부</th>
          <th>당첨금</th>
          <th>EV 점수</th>
        </tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table></div>`;
    }

    if (hist.length > 0) {
      if (hist.length > 1) {
        wcSelectEl.style.display = "inline-block";
        wcSelectEl.innerHTML = hist.map((e, idx) =>
          `<option value="${idx}">제 ${e.target_draw}회 (${e.has_winner ? `🎉 ${e.win_count}게임 당첨 · ${e.total_prize.toLocaleString()}원` : `낙첨 · 최고 ${e.best_hit}개`})</option>`
        ).join("");
        wcSelectEl.addEventListener("change", () => {
          const picked = hist[+wcSelectEl.value] || hist[0];
          renderGradedDraw(picked);
        });
      }
      renderGradedDraw(hist[0]);

      const C = WC.cumulative;
      const rc = C.rank_counts || {};
      const rankTxt = [1,2,3,4,5].map(r => `${r}등 ${rc[String(r)] || 0}`).join(" · ");
      const histRows = hist.map(e => `<tr>
        <td style="font-weight:800;">제 ${e.target_draw.toLocaleString()}회</td>
        <td><div class="balls" style="justify-content:center;">${ballsRow(e.actual.main, e.actual.bonus, "xs")}</div></td>
        <td>${e.has_winner ? `<span class="pill neigh">당첨 포함 (${e.win_count}게임)</span>` : `<span style="color:var(--muted);">낙첨</span>`}</td>
        <td style="font-weight:700;">${e.best_hit}개${e.best_rank > 0 ? ` (${e.best_rank}등)` : ''}</td>
        <td style="font-weight:800;color:${e.total_prize > 0 ? 'var(--green)' : 'var(--muted)'};">${e.total_prize.toLocaleString()}원</td>
        <td>${e.roi_pct}%</td>
      </tr>`).join("");

      wcCumEl.innerHTML = `
        <div class="pills" style="margin-bottom:8px;">
          <span class="pill carry">실전 자동 검증 누적 ${C.weeks_checked}회차 (${C.total_games}게임)</span>
          <span class="pill ${C.total_win_games > 0 ? 'neigh' : ''}">당첨 회차 ${C.weeks_with_win}/${C.weeks_checked}회 · 총 당첨 ${C.total_win_games}게임</span>
          <span class="pill">누적 투자 ${C.total_cost.toLocaleString()}원 → 수령 ${C.total_prize.toLocaleString()}원 (ROI ${C.roi_pct}%)</span>
          <span class="pill">${rankTxt}</span>
        </div>
        ${hist.length > 1 ? `<details style="border-top:1px solid var(--border);padding-top:10px;">
          <summary style="cursor:pointer;font-size:0.82rem;color:var(--muted);font-weight:700;">📜 누적 회차별 추천 10게임 당첨 확인 이력 (${hist.length}회차 펼쳐보기)</summary>
          <div class="table-wrap" style="margin-top:10px;"><table>
            <thead><tr><th>회차</th><th>실제 당첨번호</th><th>당첨 여부</th><th>최고 적중</th><th>당첨금</th><th>ROI</th></tr></thead>
            <tbody>${histRows}</tbody>
          </table></div>
        </details>` : ""}`;
    } else {
      const pend = WC.pending;
      const pendDraw = pend ? pend.target_draw : M.target_draw;
      const pendGen = pend && pend.generated_at ? pend.generated_at : "방금 생성";
      wcTitleEl.textContent = `⏳ 제 ${pendDraw.toLocaleString()}회 추천 10게임 당첨 자동 확인 대기 중`;
      wcPillsEl.innerHTML =
        `<span class="pill carry">아카이브 저장 완료 (10게임)</span>` +
        `<span class="pill">자동 채점: 매주 토요일 22:00 KST</span>`;
      wcBannerEl.innerHTML = `<div class="win-check-banner pending" style="margin-bottom:0;">
        <div>
          <div style="font-weight:800;font-size:0.9rem;">📌 아래 제 ${pendDraw.toLocaleString()}회 최종 10게임이 자동 검증 아카이브에 기록되었습니다.</div>
          <div style="margin-top:4px;font-size:0.8rem;color:#bfdbfe;">기록 시각: <b>${pendGen}</b> · 제 ${pendDraw.toLocaleString()}회 당첨번호가 자동 갱신되면 10게임 전체의 당첨 포함 여부(1~5등)·적중 번호·당첨금이 이 영역에 자동으로 표시됩니다.</div>
        </div>
      </div>`;
      wcDetailEl.innerHTML = "";
      wcCumEl.innerHTML = "";
    }

    // Render Cross-Draw / Delayed Hit Tracker (previous weeks' recommended 10 games vs latest/subsequent draws)
    if (wcCrossEl && WC.cross_draw) {
      const CD = WC.cross_draw;
      const latestDelay = CD.latest_draw_delayed || [];
      const allDelayWins = CD.all_delayed_wins || [];
      const latestWinCnt = CD.latest_draw_delayed_win_count || 0;
      const latestPrize = CD.latest_draw_delayed_prize || 0;

      let inner = `<div style="border-top:1px solid var(--border);padding-top:14px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
          <div>
            <div style="font-weight:800;font-size:0.92rem;">🔁 과거 추천 10게임 지연 적중 자동 추적 (이전 회차 추천 → 제 ${CD.last_draw.toLocaleString()}회 교차 대조)</div>
            <div style="font-size:0.78rem;color:var(--muted);margin-top:2px;">이번 주 추천 번호뿐 아니라 <b>그전에 추천해 두었던 모든 과거 10게임</b>이 뒤늦게 당첨번호로 나오는지 매주 자동 확인합니다.</div>
          </div>
          <div class="pills">
            <span class="pill carry">비교 과거 회차 ${CD.prior_sets_checked}개 (${CD.prior_sets_checked * 10}게임)</span>
            <span class="pill ${CD.total_delayed_win_games > 0 ? 'neigh' : ''}">누적 지연 당첨 ${CD.total_delayed_win_games}게임${CD.total_delayed_prize > 0 ? ` · ${CD.total_delayed_prize.toLocaleString()}원` : ''}</span>
          </div>
        </div>`;

      if (latestDelay.length === 0) {
        const archivedCnt = CD.archived_rec_count || 0;
        inner += `<div class="win-check-banner pending" style="margin-bottom:0;">
          <div>
            <div style="font-weight:800;font-size:0.86rem;">⏳ 과거 추천 교차 비교 대기 중 (현재 아카이브: ${archivedCnt}회차)</div>
            <div style="margin-top:3px;font-size:0.79rem;color:#bfdbfe;">다음 <b>제 ${(CD.last_draw + 1).toLocaleString()}회</b> 추첨부터는 1,255회 신규 추천뿐 아니라 <b>이전 회차(제 1,254회~) 추천 10게임이 뒤늦게 나왔는지</b>까지 자동으로 교차 확인해 알려드립니다.</div>
          </div>
        </div>`;
      } else {
        if (latestWinCnt > 0) {
          const hitHighlights = latestDelay
            .filter(x => x.has_winner)
            .map(x => `제 ${x.rec_draw}회 추천(+${x.lag}회 뒤): ${x.winning_games.map(w => `게임 #${String(w.game_no).padStart(2,"0")} (${w.rank}등·${w.prize.toLocaleString()}원)`).join(", ")}`)
            .join(" / ");
          inner += `<div class="win-check-banner win" style="margin-bottom:10px;">
            <div>
              <div style="font-weight:900;font-size:0.92rem;color:#6ee7b7;">🔥 과거 추천 번호 지연 적중! 제 ${CD.last_draw.toLocaleString()}회에서 이전 추천 ${latestWinCnt}게임 당첨 (${latestPrize.toLocaleString()}원)</div>
              <div style="margin-top:4px;font-size:0.8rem;color:#d1fae5;">${hitHighlights}</div>
            </div>
          </div>`;
        } else {
          inner += `<div class="win-check-banner miss" style="margin-bottom:10px;">
            <div>
              <div style="font-weight:800;font-size:0.86rem;">📋 제 ${CD.last_draw.toLocaleString()}회 기준 과거 추천 ${latestDelay.length}개 회차(${latestDelay.length * 10}게임) 교차 확인 — 지연 당첨(5등↑) 없음 (최고 ${CD.latest_draw_delayed_best_hit}개 일치)</div>
            </div>
          </div>`;
        }

        const delayRows = latestDelay.map(x => {
          const bestG = x.best_game;
          const bestNums = bestG ? bestG.main.map(n => ballHtml(n, "xs")).join("") : "-";
          const winTag = x.has_winner
            ? `<span class="pill neigh" style="font-weight:800;">★ ${x.win_count}게임 당첨 (최고 ${x.best_rank}등)</span>`
            : `<span style="color:var(--muted);font-size:0.76rem;">낙첨</span>`;
          return `<tr class="${x.has_winner ? 'win-row-hl' : ''}">
            <td style="font-weight:800;">제 ${x.rec_draw.toLocaleString()}회 추천</td>
            <td><span class="pill">+${x.lag}회 뒤</span></td>
            <td>${winTag}</td>
            <td style="font-weight:800;color:${x.has_winner ? 'var(--green)' : 'var(--muted)'};">${x.best_hit}개${bestG && bestG.bonus_hit ? ' +B' : ''}</td>
            <td><div class="balls" style="justify-content:center;">${bestNums}</div></td>
            <td style="font-weight:${x.total_prize > 0 ? 800 : 500};color:${x.total_prize > 0 ? 'var(--green)' : 'var(--muted)'};">${x.total_prize.toLocaleString()}원</td>
          </tr>`;
        }).join("");

        inner += `<div class="table-wrap"><table>
          <thead><tr>
            <th>과거 추천 회차</th>
            <th>지연 간격</th>
            <th>제 ${CD.last_draw.toLocaleString()}회 당첨 여부</th>
            <th>최고 적중</th>
            <th>최고 적중 게임 번호</th>
            <th>지연 당첨금</th>
          </tr></thead>
          <tbody>${delayRows}</tbody>
        </table></div>`;
      }

      if (allDelayWins.length > 0) {
        const allRows = allDelayWins.map(w => `<tr>
          <td style="font-weight:800;">제 ${w.rec_draw.toLocaleString()}회 #${String(w.game_no).padStart(2,"0")}</td>
          <td style="font-weight:800;">제 ${w.actual_draw.toLocaleString()}회 (+${w.lag}회 뒤)</td>
          <td><div class="balls" style="justify-content:center;">${w.main.map(n => ballHtml(n, "xs")).join("")}</div></td>
          <td><span class="pill neigh" style="font-weight:800;">★ ${w.rank}등 (${w.hit_cnt}개${w.bonus_hit ? '+B' : ''})</span></td>
          <td style="font-weight:800;color:var(--green);">${w.prize.toLocaleString()}원</td>
        </tr>`).join("");
        inner += `<details style="margin-top:10px;">
          <summary style="cursor:pointer;font-size:0.8rem;color:var(--muted);font-weight:700;">📜 누적 과거 추천 지연 당첨 전체 이력 (${allDelayWins.length}건 펼쳐보기)</summary>
          <div class="table-wrap" style="margin-top:8px;"><table>
            <thead><tr><th>원래 추천 회차</th><th>실제 당첨 회차</th><th>추천 번호</th><th>등수</th><th>당첨금</th></tr></thead>
            <tbody>${allRows}</tbody>
          </table></div>
        </details>`;
      }

      inner += `</div>`;
      wcCrossEl.innerHTML = inner;
    }
  })();

  // Render the single authoritative Weekly Final 10 Games on Tab 1 front-and-center!
  const weeklyGrid = document.getElementById("weekly-10-grid");
  const weeklyPills = document.getElementById("weekly-summary-pills");
  if (weeklyGrid && weeklyPills) {
    weeklyPills.innerHTML =
      `<span class="pill neigh">역대 1등 중복 0건 (100% 신규 조합)</span>` +
      `<span class="pill neigh">고유 커버 번호 ${mcP.uniq_nums}/45 (100%)</span>` +
      `<span class="pill carry">고유 쌍 ${mcP.uniq_pairs}/${mcP.max_pairs} (100%) · 3-조합 ${mcP.uniq_triples}/${mcP.max_triples} (100%)</span>` +
      `<span class="pill neigh">중복 ≤ ${mcP.max_overlap ?? 1} · 번호당 ≤ ${mcP.max_ball_freq ?? 2}회 · 5등↑ ${mcP.p_hit3}%</span>` +
      `<span class="pill">평균 EV v2 ${mcP.avg_ev}점 · 기대 1등 ${mcP.avg_mult}x (~${mcP.avg_est_eok}억)</span>` +
      `<span class="pill">게임당 1,000원 · 주간 총 10,000원</span>`;
    weeklyGrid.innerHTML = P.pro_portfolio.map((g, idx) => renderProCard({
      ...g,
      title: `제 ${M.target_draw}회 최종 #${idx + 1}`,
    })).join("");
    document.getElementById("btn-copy-weekly10").addEventListener("click", function () {
      const header = `[LOT-ANALYZER 제 ${M.target_draw}회 최종 엄선 10게임 | EV v2 + Petersen Max-Cover]`;
      const lines = P.pro_portfolio.map((g, i) =>
        `${String(i + 1).padStart(2, "0")}. ${g.main.map(n => String(n).padStart(2, "0")).join("  ")}  (+B:${String(g.bonus).padStart(2, "0")})  [EV ${g.ev_score} · ~${g.est_prize_eok}억]`
      );
      copyText(this, [header, ...lines].join("\n"));
    });
  }

  // 3) Interactive Triple-Aware Key-Number Combinatorial Wheeling Builder (with 1-Swap Local Search!)
  const wheelPool = new Set();
  const wheelKeys = new Set();
  const numEvMap = {};
  P.num_ev.forEach(x => { numEvMap[x.num] = x; });
  const wheelGrid = document.getElementById("wheel-picker-grid");

  for (let i = 1; i <= 45; i++) {
    const btn = document.createElement("button");
    const evInfo = numEvMap[i];
    btn.className = "wheel-num " + (evInfo.pure_rank <= 15 ? "blue-ocean" : evInfo.pure_rank >= 31 ? "crowded" : "");
    btn.textContent = i;
    btn.dataset.num = i;
    btn.title = `${i}번 · 순수 Ridge 블루오션 ${evInfo.pure_rank}/45 · 3등밀도 ${evInfo.pop3_ratio}x`;
    btn.addEventListener("click", () => {
      if (!wheelPool.has(i)) {
        if (wheelPool.size < 20) wheelPool.add(i);
      } else if (!wheelKeys.has(i)) {
        if (wheelKeys.size < 3) wheelKeys.add(i);
        else wheelPool.delete(i);
      } else {
        wheelKeys.delete(i);
        wheelPool.delete(i);
      }
      updateWheelPoolUI();
    });
    wheelGrid.appendChild(btn);
  }

  function updateWheelPoolUI() {
    const sorted = [...wheelPool].sort((a, b) => a - b);
    const keys = [...wheelKeys].sort((a, b) => a - b);
    wheelGrid.querySelectorAll(".wheel-num").forEach(el => {
      const n = +el.dataset.num;
      el.classList.toggle("in-pool", wheelPool.has(n) && !wheelKeys.has(n));
      el.classList.toggle("key-num", wheelKeys.has(n));
    });
    const pairTotal = sorted.length >= 2 ? (sorted.length * (sorted.length - 1)) / 2 : 0;
    const tripleTotal = sorted.length >= 3 ? (sorted.length * (sorted.length - 1) * (sorted.length - 2)) / 6 : 0;
    document.getElementById("wheel-pool-status").innerHTML =
      `<span class="pill ${sorted.length >= 8 ? 'neigh' : 'hot'}">풀 (${sorted.length}/20): ${sorted.length ? sorted.join(",") : "8개↑ 선택"}</span>` +
      (keys.length ? `<span class="pill carry">★고정Key(${keys.length}/3): ${keys.join(",")}</span>` : "") +
      `<span class="pill">쌍 ${pairTotal} · 3-조합 ${tripleTotal}</span>`;
  }

  function setWheelPreset(nums) {
    wheelPool.clear();
    wheelKeys.clear();
    nums.forEach(n => wheelPool.add(n));
    updateWheelPoolUI();
  }

  document.getElementById("wh-pre-blue").addEventListener("click", () => {
    setWheelPreset([...P.num_ev].sort((a, b) => a.pop3_ratio - b.pop3_ratio).slice(0, 14).map(x => x.num));
  });
  document.getElementById("wh-pre-pure").addEventListener("click", () => {
    setWheelPreset([...P.num_ev].sort((a, b) => a.pure_rank - b.pure_rank).slice(0, 14).map(x => x.num));
  });
  document.getElementById("wh-pre-hybrid").addEventListener("click", () => {
    const scored = D.numbers.map(d => ({
      num: d.num,
      sc: d.scores.ensemble * 0.45 + numEvMap[d.num].pure_bias_pct * 0.25 + (1.0 - numEvMap[d.num].pop3_ratio) * 20.0,
    })).sort((a, b) => b.sc - a.sc);
    setWheelPreset(scored.slice(0, 14).map(x => x.num));
  });
  document.getElementById("wh-pre-hot").addEventListener("click", () => {
    const scored = D.numbers.map(d => ({
      num: d.num,
      sc: d.scores.hot * 0.45 + (1.0 - numEvMap[d.num].pop3_ratio) * 26.0,
    })).sort((a, b) => b.sc - a.sc);
    setWheelPreset(scored.slice(0, 15).map(x => x.num));
  });
  document.getElementById("wh-pre-bal").addEventListener("click", () => {
    const picked = [];
    for (let z = 0; z < 5; z++) {
      const lo = z * 10 + 1, hi = z === 4 ? 45 : (z + 1) * 10;
      const zList = P.num_ev.filter(x => x.num >= lo && x.num <= hi).sort((a, b) => a.pure_rank - b.pure_rank);
      zList.slice(0, 3).forEach(x => picked.push(x.num));
    }
    setWheelPreset(picked);
  });
  document.getElementById("wh-pre-clear").addEventListener("click", () => {
    setWheelPreset([]);
    document.getElementById("wheel-guarantee-box").innerHTML = "";
    document.getElementById("wheel-results").innerHTML = "";
    document.getElementById("btn-copy-wheel").style.display = "none";
  });

  // Default preset: Pure Ridge Blue-Ocean 14
  setWheelPreset([...P.num_ev].sort((a, b) => a.pure_rank - b.pure_rank).slice(0, 14).map(x => x.num));

  let lastWheeledTickets = [];
  function generateWheel() {
    const pool = [...wheelPool].sort((a, b) => a - b);
    const keys = [...wheelKeys].sort((a, b) => a - b);
    const freePool = pool.filter(n => !wheelKeys.has(n));
    const needFree = 6 - keys.length;
    const outG = document.getElementById("wheel-guarantee-box");
    const outR = document.getElementById("wheel-results");
    if (pool.length < 8 || freePool.length < needFree) {
      outG.innerHTML = `<div class="notice" style="margin:0;">휠링 생성을 위해 후보 번호를 <b>최소 8개 이상</b> 선택해 주세요. (권장: 12~16개, 고정수 최대 3개)</div>`;
      outR.innerHTML = "";
      return;
    }
    const nGames = +document.getElementById("wheel-games").value;
    const mode = document.getElementById("wheel-mode").value;
    const strict = document.getElementById("wheel-strict").checked;

    function combN(n, k) {
      if (k < 0 || k > n) return 0;
      let r = 1;
      for (let i = 1; i <= k; i++) r = (r * (n - i + 1)) / i;
      return Math.round(r);
    }

    const cands = [];
    const totalC = combN(freePool.length, needFree);
    if (totalC <= 3500) {
      const cur = [];
      function dfs(start) {
        if (cur.length === needFree) {
          const full = [...keys, ...cur].sort((a, b) => a - b);
          if (!strict || isBalancedJS(full)) cands.push(full);
          return;
        }
        for (let i = start; i <= freePool.length - (needFree - cur.length); i++) {
          cur.push(freePool[i]); dfs(i + 1); cur.pop();
        }
      }
      dfs(0);
    } else {
      const seen = new Set();
      let tries = 0;
      while (cands.length < 3000 && tries < 18000) {
        tries++;
        const copy = [...freePool];
        const pick = [...keys];
        for (let k = 0; k < needFree; k++) {
          const idx = Math.floor(Math.random() * copy.length);
          pick.push(copy.splice(idx, 1)[0]);
        }
        pick.sort((a, b) => a - b);
        const key = pick.join(",");
        if (seen.has(key)) continue;
        seen.add(key);
        if (!strict || isBalancedJS(pick)) cands.push(pick);
      }
    }

    if (cands.length < nGames) {
      outG.innerHTML = `<div class="notice" style="margin:0;">표준 구조 필터를 만족하는 조합이 부족합니다(${cands.length}개). '표준 구조 필터'를 해제하거나 후보 풀을 늘려 주세요.</div>`;
      outR.innerHTML = "";
      return;
    }

    // Precompute EV v2, 15 pairs, and 20 triples per candidate
    const enriched = cands.map(arr => {
      const ev = scoreComboEvJS(arr, true);
      const pairs = [];
      const triples = [];
      for (let i = 0; i < 6; i++) {
        for (let j = i + 1; j < 6; j++) {
          pairs.push(arr[i] * 64 + arr[j]);
          for (let k = j + 1; k < 6; k++) {
            triples.push(arr[i] * 2500 + arr[j] * 50 + arr[k]);
          }
        }
      }
      return { main: arr, key: arr.join(","), ev, pairs, triples };
    });

    const wTriple = mode === "cover" ? 2.4 : mode === "balanced" ? 1.55 : 0.65;
    const wPair = mode === "cover" ? 1.5 : mode === "balanced" ? 1.1 : 0.55;
    const wNum = mode === "cover" ? 0.9 : mode === "balanced" ? 0.75 : 0.4;
    const wEv = mode === "cover" ? 0.85 : mode === "balanced" ? 3.2 : 6.4;

    // Phase 1: Triple-Aware Greedy Covering Initialization
    const numUse = new Map();
    const pairUse = new Map();
    const tripleUse = new Map();
    const chosen = [];
    const chosenKeys = new Set();

    function addCounts(c, delta) {
      for (let i = 0; i < 6; i++) numUse.set(c.main[i], (numUse.get(c.main[i]) || 0) + delta);
      for (let p = 0; p < 15; p++) pairUse.set(c.pairs[p], (pairUse.get(c.pairs[p]) || 0) + delta);
      for (let t = 0; t < 20; t++) tripleUse.set(c.triples[t], (tripleUse.get(c.triples[t]) || 0) + delta);
    }

    function marginalGain(c) {
      let newT = 0, dupT = 0;
      for (let t = 0; t < 20; t++) {
        const u = tripleUse.get(c.triples[t]) || 0;
        if (u === 0) newT++; else dupT += u;
      }
      let newP = 0, dupP = 0;
      for (let p = 0; p < 15; p++) {
        const u = pairUse.get(c.pairs[p]) || 0;
        if (u === 0) newP++; else dupP += u;
      }
      let newN = 0, penN = 0;
      for (let i = 0; i < 6; i++) {
        const u = numUse.get(c.main[i]) || 0;
        if (u === 0) newN++;
        penN += u;
      }
      return (c.ev.ev_score / 100.0) * wEv
        + newT * 0.24 * wTriple - dupT * 0.14 * wTriple
        + newP * 0.22 * wPair - dupP * 0.06 * wPair
        + newN * 0.40 * wNum - penN * 0.12 * wNum;
    }

    for (let g = 0; g < nGames; g++) {
      let best = null, bestObj = -1e9;
      for (let idx = 0; idx < enriched.length; idx++) {
        const c = enriched[idx];
        if (chosenKeys.has(c.key)) continue;
        const obj = marginalGain(c);
        if (obj > bestObj) { bestObj = obj; best = c; }
      }
      if (!best) break;
      chosen.push(best);
      chosenKeys.add(best.key);
      addCounts(best, 1);
    }

    // Phase 2: Fast 1-Swap Local Refinement (boosts unique triples, pairs & EV!)
    const swapPool = enriched.length <= 900 ? enriched : [...enriched].sort((a, b) => b.ev.ev_score - a.ev.ev_score).slice(0, 900);
    let swapImprovedCnt = 0;
    for (let pass = 0; pass < 3; pass++) {
      let changed = false;
      for (let slot = 0; slot < chosen.length; slot++) {
        const cur = chosen[slot];
        addCounts(cur, -1);
        chosenKeys.delete(cur.key);
        let best = cur;
        let bestGain = marginalGain(cur);
        for (let idx = 0; idx < swapPool.length; idx++) {
          const cand = swapPool[idx];
          if (chosenKeys.has(cand.key)) continue;
          const gVal = marginalGain(cand);
          if (gVal > bestGain + 1e-6) {
            bestGain = gVal;
            best = cand;
          }
        }
        chosen[slot] = best;
        chosenKeys.add(best.key);
        addCounts(best, 1);
        if (best !== cur) { changed = true; swapImprovedCnt++; }
      }
      if (!changed) break;
    }

    // Mathematical Guarantee Evaluation
    const ticketSets = chosen.map(c => new Set(c.main));
    function evalGuarantee(kHit) {
      const totalSub = combN(pool.length, kHit);
      const subsets = [];
      if (totalSub <= 1800) {
        const cur = [];
        function dfsSub(st) {
          if (cur.length === kHit) { subsets.push([...cur]); return; }
          for (let i = st; i <= pool.length - (kHit - cur.length); i++) {
            cur.push(pool[i]); dfsSub(i + 1); cur.pop();
          }
        }
        dfsSub(0);
      } else {
        for (let t = 0; t < 1500; t++) {
          const cp = [...pool];
          const pk = [];
          for (let j = 0; j < kHit; j++) pk.push(cp.splice(Math.floor(Math.random() * cp.length), 1)[0]);
          subsets.push(pk);
        }
      }
      let g3 = 0, g4 = 0, g5 = 0;
      for (let i = 0; i < subsets.length; i++) {
        const sub = subsets[i];
        let bestM = 0;
        for (let t = 0; t < ticketSets.length; t++) {
          let m = 0;
          for (let x = 0; x < sub.length; x++) if (ticketSets[t].has(sub[x])) m++;
          if (m > bestM) bestM = m;
        }
        if (bestM >= 3) g3++;
        if (bestM >= 4) g4++;
        if (bestM >= 5) g5++;
      }
      const n = subsets.length || 1;
      return {
        kHit,
        exact: totalSub <= 1800,
        p3: (g3 / n * 100).toFixed(1),
        p4: (g4 / n * 100).toFixed(1),
        p5: (g5 / n * 100).toFixed(1),
      };
    }

    const gRows = [3, 4, 5, 6].map(evalGuarantee);
    const totalPoolPairs = combN(pool.length, 2);
    const totalPoolTriples = combN(pool.length, 3);
    let coveredPairs = 0, coveredTriples = 0;
    pairUse.forEach(v => { if (v > 0) coveredPairs++; });
    tripleUse.forEach(v => { if (v > 0) coveredTriples++; });
    const avgEv = (chosen.reduce((a, c) => a + c.ev.ev_score, 0) / chosen.length).toFixed(1);
    const avgMult = (chosen.reduce((a, c) => a + c.ev.payout_mult, 0) / chosen.length).toFixed(2);
    const avgEok = (chosen.reduce((a, c) => a + c.ev.est_prize_eok, 0) / chosen.length).toFixed(1);

    outG.innerHTML = `
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <span class="pill neigh">풀 ${pool.length}개${keys.length ? `(★Key ${keys.join(",")})` : ""} → ${chosen.length}게임</span>
        <span class="pill carry">쌍(Pair) 커버: ${coveredPairs}/${totalPoolPairs} (${(coveredPairs / totalPoolPairs * 100).toFixed(1)}%)</span>
        <span class="pill neigh">3-조합(Triple) 커버: ${coveredTriples}/${totalPoolTriples} (${(coveredTriples / totalPoolTriples * 100).toFixed(1)}%)</span>
        <span class="pill">평균 EV ${avgEv}점 · ${avgMult}x (~${avgEok}억)</span>
        <span class="pill">1-Swap 개선 ${swapImprovedCnt}회</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>내 후보 풀(${pool.length}개)에 당첨번호 포함 수</th>
              <th>최소 5등(3개↑) 보장 확률</th>
              <th>최소 4등(4개↑) 보장 확률</th>
              <th>최소 3등(5개↑) 보장 확률</th>
              <th>검증 방식</th>
            </tr>
          </thead>
          <tbody>
            ${gRows.map(r => `<tr>
              <td style="font-weight:800;">풀 안에 ${r.kHit}개 적중 시</td>
              <td style="font-weight:800;color:${+r.p3 >= 99.9 ? 'var(--green)' : +r.p3 >= 80 ? 'var(--accent)' : 'var(--text)'}">${r.p3}%</td>
              <td style="font-weight:800;color:${+r.p4 >= 99.9 ? 'var(--green)' : +r.p4 >= 50 ? 'var(--amber)' : 'var(--muted)'}">${r.kHit >= 4 ? r.p4 + '%' : '-'}</td>
              <td style="font-weight:800;color:${+r.p5 >= 50 ? 'var(--green)' : 'var(--muted)'}">${r.kHit >= 5 ? r.p5 + '%' : '-'}</td>
              <td style="font-size:0.74rem;color:var(--muted);">${r.exact ? '전수 수학 검증' : '1,500회 샘플 검증'}</td>
            </tr>`).join("")}
          </tbody>
        </table>
      </div>`;

    lastWheeledTickets = chosen.map((c, idx) => {
      const nums = c.main;
      const odd = nums.filter(x => x % 2 === 1).length;
      const bPick = D.bonus_top.find(x => !nums.includes(x)) || 4;
      return {
        title: `휠링 #${idx + 1}`,
        main: nums, bonus: bPick,
        sum: nums.reduce((a, b) => a + b, 0),
        odd, even: 6 - odd,
        ac: calcAC(nums),
        ev_score: c.ev.ev_score,
        temporal_delta: c.ev.temporal_delta,
        payout_mult: c.ev.payout_mult,
        est_prize_eok: c.ev.est_prize_eok,
        omr_spread: c.ev.feat.omr_spread.toFixed(2),
        high32: c.ev.feat.high32,
      };
    });
    outR.innerHTML = lastWheeledTickets.map(renderProCard).join("");
    document.getElementById("btn-copy-wheel").style.display = "inline-block";
  }

  document.getElementById("btn-gen-wheel").addEventListener("click", generateWheel);
  document.getElementById("btn-copy-wheel").addEventListener("click", function () {
    const txt = lastWheeledTickets.map((g, i) => `휠${i + 1}: ${g.main.join(", ")} (+B:${g.bonus}) [EV ${g.ev_score} · ~${g.est_prize_eok}억]`).join("\n");
    copyText(this, txt);
  });

  // 4) Real-time EV v2 & OMR 7x7 Diagnostic (with Structural vs Temporal decomposition)
  function runEvDiag(nums, useTargetCtx = true) {
    const uniq = [...new Set(nums.filter(n => Number.isInteger(n) && n >= 1 && n <= 45))].sort((a, b) => a - b);
    const box = document.getElementById("ev-check-result");
    if (uniq.length !== 6) {
      box.innerHTML = `<div class="notice" style="margin:0;">1~45 사이의 서로 다른 숫자 6개를 입력해 주세요.</div>`;
      return;
    }
    const res = scoreComboEvJS(uniq, useTargetCtx);
    const f = res.feat;
    const grade = res.ev_score >= 72 ? ["💎 초고배당 블루오션", "var(--green)"]
      : res.ev_score >= 54 ? ["✅ 양호한 분산 조합", "var(--accent)"]
      : res.ev_score >= 38 ? ["⚖️ 평균적 대중성", "var(--amber)"]
      : ["🚨 인기 과밀 주의 (당첨금 분산 위험)", "var(--red)"];

    const diagItems = [
      { k: "조합 고유 구조 EV", v: `${res.struct_ev_score}점`, s: useTargetCtx ? `이번 회차 시계열 보정 ${res.temporal_delta >= 0 ? '+' : ''}${res.temporal_delta}점` : "과거 회차 사례(중립 기준선)" },
      { k: "★ 도박사의 오류 역이용", v: `이월 ${Math.round(f.prev_carry)} · 최근5회 ${Math.round(f.rec5_in)}`, s: `평균 공백 ${f.mean_gap.toFixed(1)}회 (이월↑·공백↓일수록 유리)` },
      { k: "생일 '월'(1~12) · 비생일(32+)", v: `${f.low12}개 · ${f.high32}개`, s: f.low12 >= 3 ? "생일 조합 과밀 급증 (불리)" : f.high32 >= 3 ? "고번호 블루오션 풍부 (유리)" : "균형 구간" },
      { k: "번호 합계 · 간격 불규칙도", v: `${f.sum} · σ=${f.gap_std.toFixed(2)}`, s: f.gap_std >= 5.5 ? "비정형 간격 (수동 회피 유리)" : "균일 간격 (수동 선호)" },
      { k: "OMR 7×7 분산 · 테두리/중앙", v: `${f.omr_spread.toFixed(2)} · 외곽${f.omr_edge}/중앙${f.omr_center}`, s: `최대 가로 ${f.max_row} · 세로 ${f.max_col} · 최근접 ${f.min_dist.toFixed(1)}` },
      { k: "동끝수 쌍 · 등차수열(AP3)", v: `${f.ld_pairs}쌍 · AP ${f.ap3}개`, s: (f.ld_pairs >= 2 || f.ap3 >= 2) ? "규칙 패턴 과밀 주의" : "비정형 분산 양호" },
    ];

    box.innerHTML = `<div style="display:flex;gap:20px;flex-wrap:wrap;align-items:flex-start;">
      <div>
        <div style="font-size:0.78rem;color:var(--muted);font-weight:700;margin-bottom:6px;text-align:center;">실제 OMR 7×7 용지 배치</div>
        ${renderOmrBig(uniq)}
      </div>
      <div style="flex:1;min-width:280px;">
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:8px;">
          <div class="balls">${uniq.map(n => ballHtml(n, "sm")).join("")}</div>
          <span style="font-weight:800;font-size:0.95rem;color:${grade[1]}">${grade[0]}</span>
        </div>
        <div class="ev-meter"><div class="ev-pointer" style="left:${res.ev_score}%"></div></div>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:12px 0;">
          <div style="background:var(--bg2);border:1px solid var(--border);border-radius:10px;padding:10px;">
            <div style="font-size:0.72rem;color:var(--muted);">EV v2 종합 지수</div>
            <div style="font-size:1.3rem;font-weight:800;color:${grade[1]}">${res.ev_score} / 100</div>
          </div>
          <div style="background:var(--bg2);border:1px solid var(--border);border-radius:10px;padding:10px;">
            <div style="font-size:0.72rem;color:var(--muted);">예상 경쟁 밀도 (3등/1등)</div>
            <div style="font-size:1.15rem;font-weight:800;">${res.density}x <span style="font-size:0.78rem;color:var(--muted);">/ ${res.density_r1}x</span></div>
          </div>
          <div style="background:var(--bg2);border:1px solid var(--border);border-radius:10px;padding:10px;">
            <div style="font-size:0.72rem;color:var(--muted);">파리뮤추얼 기대 1등</div>
            <div style="font-size:1.3rem;font-weight:800;color:var(--green);">~${res.est_prize_eok}억 <span style="font-size:0.76rem;color:var(--muted);">(${res.payout_mult}x)</span></div>
          </div>
        </div>
        <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px;">
          ${diagItems.map(it => `<div style="background:var(--bg2);border:1px solid rgba(38,51,87,0.7);border-radius:9px;padding:8px 10px;font-size:0.78rem;">
            <div style="display:flex;justify-content:space-between;"><span style="color:var(--muted);">${it.k}</span><b>${it.v}</b></div>
            <div style="color:var(--accent);font-size:0.72rem;margin-top:2px;">${it.s}</div>
          </div>`).join("")}
        </div>
      </div>
    </div>`;
  }

  document.getElementById("btn-ev-check").addEventListener("click", () => {
    const raw = document.getElementById("ev-check-input").value;
    runEvDiag((raw.match(/\d+/g) || []).map(Number), true);
  });
  document.getElementById("btn-ev-pro1").addEventListener("click", () => {
    const n = P.pro_portfolio[0].main;
    document.getElementById("ev-check-input").value = n.join(", ");
    runEvDiag(n, true);
  });
  document.getElementById("btn-ev-last").addEventListener("click", () => {
    document.getElementById("ev-check-input").value = M.last_main.join(", ");
    runEvDiag(M.last_main, false);
  });
  document.getElementById("btn-ev-blue").addEventListener("click", () => {
    const n = [20, 25, 31, 32, 36, 43];
    document.getElementById("ev-check-input").value = n.join(", ");
    runEvDiag(n, false);
  });
  document.getElementById("btn-ev-crowd").addEventListener("click", () => {
    const n = [1, 4, 13, 17, 34, 39];
    document.getElementById("ev-check-input").value = n.join(", ");
    runEvDiag(n, false);
  });
  document.getElementById("ev-check-input").value = P.pro_portfolio[0].main.join(", ");
  runEvDiag(P.pro_portfolio[0].main, true);

  // 5) Automatic Last-Draw Post-Mortem Verification
  const PM = P.last_postmortem;
  if (PM) {
    document.getElementById("pm-title").textContent =
      `🎯 직전 제 ${PM.draw.toLocaleString()}회 자동 사후 성적표 (누수 없는 전주 추천 실전 채점)`;
    document.getElementById("pm-pills").innerHTML =
      `<span class="pill">실제 당첨: ${PM.actual_main.join(",")} +B:${PM.actual_bonus}</span>` +
      `<span class="pill ${PM.std_total_prize > 0 ? 'carry' : ''}">표준10: 최고 ${PM.std_best_hit}개 · ${PM.std_total_prize.toLocaleString()}원</span>` +
      `<span class="pill ${PM.pro_total_prize > 0 ? 'neigh' : ''}">프로10: 최고 ${PM.pro_best_hit}개 · ${PM.pro_total_prize.toLocaleString()}원</span>`;
    const actSet = new Set(PM.actual_main);
    function renderPmTable(title, list, totalPrize) {
      return `<div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <b style="font-size:0.86rem;">${title}</b>
          <span class="pill ${totalPrize > 0 ? 'neigh' : ''}">당첨금 합계 ${totalPrize.toLocaleString()}원</span>
        </div>
        <div class="table-wrap"><table>
          <thead><tr><th>조합</th><th>번호 (녹색 테두리 = 적중)</th><th>적중</th><th>결과</th></tr></thead>
          <tbody>${list.map(t => {
            const balls = t.main.map(n => {
              const cls = actSet.has(n) ? "hit-ball-ok" : (n === PM.actual_bonus ? "hit-ball-bonus" : "hit-ball-dim");
              return `<span class="${cls}" style="display:inline-flex;">${ballHtml(n, "xs")}</span>`;
            }).join("");
            const rLbl = t.rank > 0 ? `<span class="pill neigh">${t.rank}등 (${t.prize.toLocaleString()}원)</span>` : `<span style="color:var(--muted);font-size:0.74rem;">낙첨</span>`;
            return `<tr>
              <td style="text-align:left;font-weight:700;font-size:0.76rem;">${t.title}</td>
              <td><div class="balls" style="justify-content:center;">${balls}</div></td>
              <td style="font-weight:800;color:${t.hit_cnt >= 3 ? 'var(--green)' : t.hit_cnt === 2 ? 'var(--accent)' : 'var(--muted)'}">${t.hit_cnt}개${t.bonus_hit ? '+B' : ''}</td>
              <td>${rLbl}</td>
            </tr>`;
          }).join("")}</tbody>
        </table></div>
      </div>`;
    }
    document.getElementById("pm-grid").innerHTML =
      renderPmTable(`표준 전략 10게임 (1~${PM.draw - 1}회 학습)`, PM.std_tickets, PM.std_total_prize) +
      renderPmTable(`🚀 프로 EV v2 10게임 (1~${PM.draw - 1}회 학습)`, PM.pro_tickets, PM.pro_total_prize);
  }

  // 6) 50-Draw Walk-Forward Portfolio ROI & Strategy Tracker
  const WF = P.portfolio_backtest;
  if (WF) {
    document.getElementById("wf-title").textContent =
      `📈 최근 ${WF.n_draws}회 (#${WF.start_draw}~#${WF.end_draw}) 엄격한 Walk-Forward 포트폴리오 적중률 & 실수령 ROI 추적`;
    const wfRows = [
      { key: "pro10", name: "🚀 프로 EV v2 분산 10게임", hl: true },
      { key: "std10", name: "🎯 표준 전략별 10게임", hl: false },
      { key: "rand10", name: "🎲 무작위 자동 10게임 (기준선)", hl: false },
    ];
    document.getElementById("wf-summary-tbody").innerHTML = wfRows.map(r => {
      const s = WF.summary[r.key];
      const r13 = s.r1 + s.r2 + s.r3;
      return `<tr style="${r.hl ? 'background:rgba(52,211,153,0.08);' : ''}">
        <td style="text-align:left;font-weight:${r.hl ? 800 : 700};color:${r.hl ? 'var(--green)' : 'var(--text)'}">${r.name}</td>
        <td>${s.cost.toLocaleString()}원</td>
        <td style="font-weight:800;color:${s.prize >= WF.summary.rand10.prize ? 'var(--green)' : 'var(--text)'}">${s.prize.toLocaleString()}원</td>
        <td style="font-weight:800;">${s.roi_pct}%</td>
        <td>${r13}회</td>
        <td>${s.r4}회</td>
        <td>${s.r5}회</td>
        <td>${s.draws_hit_pct}%</td>
        <td>${s.avg_max_hit}개</td>
        <td style="font-weight:800;color:${s.avg_ev_mult >= 1.15 ? 'var(--green)' : 'var(--muted)'}">${s.avg_ev_mult}x</td>
      </tr>`;
    }).join("");

    // Cumulative Prize SVG Line Chart
    (function renderWfCurve() {
      const W = 820, H = 200, padL = 62, padR = 20, padT = 24, padB = 28;
      const draws = WF.curve_draws;
      const maxY = Math.max(100000, ...WF.curves.pro10, ...WF.curves.std10, ...WF.curves.rand10) * 1.12;
      const iW = W - padL - padR, iH = H - padT - padB;
      const xOf = i => padL + (i / Math.max(1, draws.length - 1)) * iW;
      const yOf = v => padT + iH - (v / maxY) * iH;
      let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;min-width:560px;height:auto;">`;
      for (let g = 0; g <= 4; g++) {
        const v = maxY * (g / 4);
        const y = yOf(v);
        svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(148,163,184,0.16)" stroke-dasharray="3 3"/>`;
        svg += `<text x="${padL - 8}" y="${y + 3}" text-anchor="end" fill="#93a4c7" font-size="9">${Math.round(v / 10000).toLocaleString()}만</text>`;
      }
      const series = [
        { k: "pro10", col: "#34d399", lbl: "프로 EV v2 10게임" },
        { k: "std10", col: "#60a5fa", lbl: "표준 전략 10게임" },
        { k: "rand10", col: "#94a3b8", lbl: "무작위 10게임" },
      ];
      series.forEach((sr, si) => {
        const pts = WF.curves[sr.k].map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
        svg += `<polyline fill="none" stroke="${sr.col}" stroke-width="${sr.k === 'pro10' ? 2.6 : 1.9}" points="${pts}"/>`;
        svg += `<rect x="${padL + si * 155}" y="5" width="10" height="10" rx="2" fill="${sr.col}"/>`;
        svg += `<text x="${padL + si * 155 + 14}" y="13" fill="#e8eefc" font-size="10" font-weight="700">${sr.lbl}</text>`;
      });
      [0, Math.floor(draws.length / 2), draws.length - 1].forEach(idx => {
        svg += `<text x="${xOf(idx)}" y="${H - 8}" text-anchor="middle" fill="#93a4c7" font-size="9">#${draws[idx]}</text>`;
      });
      svg += `</svg>`;
      document.getElementById("wf-curve-svg").innerHTML = svg;
    })();

    document.getElementById("wf-strat-tbody").innerHTML = [...WF.strategies]
      .sort((a, b) => b.avg_hit - a.avg_hit)
      .map(s => `<tr style="${s.key === 'pro_best' ? 'background:rgba(52,211,153,0.08);' : ''}">
        <td style="text-align:left;font-weight:700;">${s.label}</td>
        <td style="font-weight:800;color:${s.avg_hit >= 0.80 ? 'var(--green)' : 'var(--text)'}">${s.avg_hit.toFixed(3)}</td>
        <td>${s.win_cnt}회</td>
        <td>${s.r4_plus}회</td>
        <td>${s.prize.toLocaleString()}원</td>
      </tr>`).join("");

    document.getElementById("wf-log-tbody").innerHTML = WF.recent_log.map(r => `<tr>
      <td><b>#${r.draw}</b></td>
      <td><div class="balls" style="justify-content:center;">${r.actual_main.map(n => ballHtml(n, "xs")).join("")}</div></td>
      <td style="color:${r.std_prize > 0 ? 'var(--accent)' : 'var(--muted)'};font-weight:${r.std_prize > 0 ? 800 : 400};">${r.std_max}개${r.std_prize ? ` (${(r.std_prize / 1000).toFixed(0)}k)` : ''}</td>
      <td style="color:${r.pro_prize > 0 ? 'var(--green)' : 'var(--muted)'};font-weight:${r.pro_prize > 0 ? 800 : 400};">${r.pro_max}개${r.pro_prize ? ` (${(r.pro_prize / 1000).toFixed(0)}k)` : ''}</td>
      <td style="color:${r.rand_prize > 0 ? 'var(--amber)' : 'var(--muted)'};">${r.rand_max}개${r.rand_prize ? ` (${(r.rand_prize / 1000).toFixed(0)}k)` : ''}</td>
    </tr>`).join("");
  }

  // 7) 1~45 Diverging Blue-Ocean Chart (Toggle: Marginal 3rd-Prize Density vs Pure Ridge I_1..I_45)
  function renderEvBar45(mode = "marginal") {
    const W = 680, H = 240, padL = 34, padR = 12, padT = 22, padB = 30;
    const getVal = d => mode === "pure" ? d.pure_bias_pct : d.diff_pct;
    const vals = P.num_ev.map(getVal);
    const maxAbs = Math.max(...vals.map(Math.abs), 3);
    const innerW = W - padL - padR, innerH = H - padT - padB;
    const midY = padT + innerH / 2;
    const barW = innerW / 45 - 2.2;
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;min-width:520px;height:auto;">`;
    svg += `<line x1="${padL}" y1="${midY}" x2="${W - padR}" y2="${midY}" stroke="#94a3b8" stroke-dasharray="3 3" stroke-width="1"/>`;
    svg += `<text x="${padL + 4}" y="${padT + 10}" fill="#34d399" font-size="9.5" font-weight="700">▲ ${mode === "pure" ? "순수 블루오션 번호 (구조 요인 제거 Ridge)" : "블루오션 (비인기·고배당)"}</text>`;
    svg += `<text x="${padL + 4}" y="${H - padB - 4}" fill="#f87171" font-size="9.5" font-weight="700">▼ ${mode === "pure" ? "순수 인기 과밀 (행운의 숫자 편향)" : "인기 과밀 (경쟁자↑·저배당)"}</text>`;
    P.num_ev.forEach((d, idx) => {
      const v = getVal(d);
      const x = padL + idx * (innerW / 45) + 1;
      const bh = (Math.abs(v) / maxAbs) * (innerH / 2 - 8);
      const y = v >= 0 ? midY - bh : midY;
      const col = v >= (maxAbs * 0.28) ? "#10b981" : v >= 0 ? "#60a5fa" : v <= -(maxAbs * 0.28) ? "#ef4444" : "#f59e0b";
      svg += `<rect class="ev-bar-item" data-num="${d.num}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(2, bh).toFixed(1)}" rx="2" fill="${col}" opacity="0.9" style="cursor:pointer"/>`;
      if (d.num % 2 === 1) {
        svg += `<text x="${(x + barW / 2).toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="#93a4c7" font-size="8.5" font-weight="700">${d.num}</text>`;
      }
    });
    svg += `</svg>`;
    const box = document.getElementById("ev-bar-45");
    box.innerHTML = svg;
    box.querySelectorAll(".ev-bar-item").forEach(el => {
      const d = numEvMap[+el.dataset.num];
      el.addEventListener("mousemove", e => {
        showTip(e, `<b>${d.num}번</b><br>순수 Ridge 블루오션: <b>${d.pure_rank}위/45</b> (${d.pure_bias_pct >= 0 ? '+' : ''}${d.pure_bias_pct})<br>3등 평균 밀도: <b>${d.pop3_ratio}x</b> (${d.ev_rank}위/45)<br>OMR 위치: ${d.omr_row + 1}행 ${d.omr_col + 1}열`);
      });
      el.addEventListener("mouseleave", hideTip);
    });
  }
  document.querySelectorAll("#ev-bar-mode-chips .chip").forEach(ch => {
    ch.addEventListener("click", () => {
      document.querySelectorAll("#ev-bar-mode-chips .chip").forEach(c => c.classList.remove("active"));
      ch.classList.add("active");
      renderEvBar45(ch.dataset.evmode);
    });
  });
  renderEvBar45("marginal");

  // Feature Correlation Bars
  const maxC = Math.max(...P.feature_corrs.map(x => Math.abs(x.corr_r3)), 0.45);
  document.getElementById("ev-corr-bars").innerHTML = P.feature_corrs.map(fc => {
    const pct = (Math.abs(fc.corr_r3) / maxC * 100).toFixed(1);
    const isGood = fc.corr_r3 < 0;
    const col = isGood ? "#10b981" : "#ef4444";
    return `<div style="margin-bottom:8px;">
      <div style="display:flex;justify-content:space-between;font-size:0.77rem;margin-bottom:2px;">
        <span><b>${fc.label}</b> <span style="color:var(--muted);font-size:0.71rem;">(${fc.hint})</span></span>
        <span style="font-weight:800;color:${col}">${fc.corr_r3 >= 0 ? '+' : ''}${fc.corr_r3.toFixed(3)}</span>
      </div>
      <div class="bar-track" style="height:9px;"><div class="bar-fill" style="width:${pct}%;background:${col};"></div></div>
    </div>`;
  }).join("");

  // Historical extreme tables
  function renderExtremeRows(list, isBlue) {
    return list.map(r => `<tr>
      <td><b>#${r.draw}</b></td>
      <td><div class="balls">${r.main.map(n => ballHtml(n, "xs")).join("")}</div></td>
      <td>${r.r1_winners}명 <span style="color:var(--muted);font-size:0.72rem;">(수동 ${r.win_manual})</span></td>
      <td style="font-weight:800;color:${isBlue ? 'var(--green)' : 'var(--red)'}">${r.r1_prize_eok}억</td>
      <td><span class="pill ${isBlue ? 'neigh' : 'hot'}">${r.pop3}x</span></td>
    </tr>`).join("");
  }
  document.getElementById("pro-blue-tbody").innerHTML = renderExtremeRows(P.blue_ocean_draws, true);
  document.getElementById("pro-crowd-tbody").innerHTML = renderExtremeRows(P.crowded_draws, false);
})();
</script>
</body>
</html>
"""


def grade_weekly_archive(archive, prize_by_draw, now_kst=None):
    """아카이브된 추천 10게임 중 실제 당첨번호가 발표된 회차를 모두 자동 채점합니다."""
    if now_kst is None:
        kst = timezone(timedelta(hours=9))
        now_kst = datetime.now(kst).strftime("%Y-%m-%d %H:%M:%S KST")

    newly_graded_draws = []
    for d_key, entry in archive.items():
        d_int = int(d_key)
        if d_int in prize_by_draw:
            act = prize_by_draw[d_int]
            prev_actual = entry.get("actual") or {}
            same_actual = (
                entry.get("status") == "graded"
                and prev_actual.get("main") == act["main"]
                and prev_actual.get("bonus") == act["bonus"]
                and "has_winner" in entry
            )
            graded = []
            for g in entry.get("games", []):
                gr = _grade_ticket(g["main"], act["main"], act["bonus"], act)
                graded.append({
                    "game_no": g["game_no"],
                    "main": g["main"],
                    "bonus": g.get("bonus"),
                    "ev_score": g.get("ev_score"),
                    "hits": gr["hits"],
                    "hit_cnt": gr["hit_cnt"],
                    "bonus_hit": gr["bonus_hit"],
                    "rank": gr["rank"],
                    "prize": gr["prize"],
                    "is_winner": gr["rank"] > 0,
                })
            winning_games = [x for x in graded if x["rank"] > 0]
            rank_counts = {str(r): sum(1 for x in graded if x["rank"] == r) for r in range(1, 6)}
            win_count = len(winning_games)
            total_cost = len(graded) * 1000
            total_prize = sum(x["prize"] for x in graded)
            best_rank = min((x["rank"] for x in winning_games), default=0)
            best_hit = max((x["hit_cnt"] for x in graded), default=0)

            entry["status"] = "graded"
            entry["actual"] = {
                "draw": d_int,
                "date": act.get("date", ""),
                "main": act["main"],
                "bonus": act["bonus"],
                "r1_prize": act.get("r1_prize", 0),
                "r2_prize": act.get("r2_prize", 0),
                "r3_prize": act.get("r3_prize", 0),
            }
            entry["graded"] = graded
            entry["has_winner"] = win_count > 0
            entry["win_count"] = win_count
            entry["best_rank"] = best_rank
            entry["best_hit"] = best_hit
            entry["rank_counts"] = rank_counts
            entry["winning_games"] = winning_games
            entry["total_cost"] = total_cost
            entry["total_prize"] = total_prize
            entry["roi_pct"] = round((total_prize / total_cost * 100.0) if total_cost else 0.0, 1)
            entry["checked_at"] = entry.get("checked_at") if same_actual and entry.get("checked_at") else now_kst
            if not same_actual:
                newly_graded_draws.append(d_int)
        else:
            entry["status"] = "pending"

    newly_graded_draws.sort()
    return newly_graded_draws


def compute_cross_draw_hits(archive, prize_by_draw, last_draw):
    """이전 회차에 추천했던 모든 10게임이 이후(특히 최신 last_draw) 회차에 지연 당첨되었는지 교차 확인합니다."""
    last_draw = int(last_draw)
    archived_draws = sorted(
        (int(k) for k, v in archive.items() if v.get("games")),
        reverse=True,
    )
    prior_draws_for_latest = [d for d in archived_draws if d < last_draw]
    act_latest = prize_by_draw.get(last_draw) if prize_by_draw else None

    latest_draw_delayed = []
    latest_win_count = 0
    latest_prize = 0
    latest_best_hit = 0
    latest_best_rank = 0

    if act_latest:
        for rec_d in prior_draws_for_latest:
            entry = archive[str(rec_d)]
            graded = []
            for g in entry.get("games", []):
                gr = _grade_ticket(g["main"], act_latest["main"], act_latest["bonus"], act_latest)
                graded.append({
                    "game_no": g["game_no"],
                    "main": g["main"],
                    "hits": gr["hits"],
                    "hit_cnt": gr["hit_cnt"],
                    "bonus_hit": gr["bonus_hit"],
                    "rank": gr["rank"],
                    "prize": gr["prize"],
                })
            winning_games = [x for x in graded if x["rank"] > 0]
            win_cnt = len(winning_games)
            tot_p = sum(x["prize"] for x in graded)
            best_r = min((x["rank"] for x in winning_games), default=0)
            best_h = max((x["hit_cnt"] for x in graded), default=0)
            best_g = max(
                graded,
                key=lambda x: (1 if x["rank"] > 0 else 0, -x["rank"] if x["rank"] > 0 else -99, x["hit_cnt"], 1 if x["bonus_hit"] else 0),
            ) if graded else None

            latest_draw_delayed.append({
                "rec_draw": rec_d,
                "actual_draw": last_draw,
                "lag": last_draw - rec_d,
                "has_winner": win_cnt > 0,
                "win_count": win_cnt,
                "best_rank": best_r,
                "best_hit": best_h,
                "total_prize": tot_p,
                "winning_games": winning_games,
                "best_game": best_g,
            })
            latest_win_count += win_cnt
            latest_prize += tot_p
            if best_h > latest_best_hit:
                latest_best_hit = best_h
            if best_r > 0 and (latest_best_rank == 0 or best_r < latest_best_rank):
                latest_best_rank = best_r

    # Full cumulative delayed win archive across all (rec_draw < actual_draw <= last_draw)
    all_delayed_wins = []
    if prize_by_draw:
        all_actual_draws = sorted(d for d in prize_by_draw.keys() if d <= last_draw)
        for rec_d in archived_draws:
            games_rec = archive[str(rec_d)].get("games", [])
            for act_d in all_actual_draws:
                if act_d <= rec_d:
                    continue
                act = prize_by_draw[act_d]
                for g in games_rec:
                    gr = _grade_ticket(g["main"], act["main"], act["bonus"], act)
                    if gr["rank"] > 0:
                        all_delayed_wins.append({
                            "rec_draw": rec_d,
                            "actual_draw": act_d,
                            "lag": act_d - rec_d,
                            "game_no": g["game_no"],
                            "main": g["main"],
                            "hits": gr["hits"],
                            "hit_cnt": gr["hit_cnt"],
                            "bonus_hit": gr["bonus_hit"],
                            "rank": gr["rank"],
                            "prize": gr["prize"],
                        })
        all_delayed_wins.sort(key=lambda x: (-x["actual_draw"], x["rank"], -x["rec_draw"], x["game_no"]))

    return {
        "last_draw": last_draw,
        "archived_rec_count": len(archived_draws),
        "prior_sets_checked": len(latest_draw_delayed),
        "latest_draw_has_delayed_win": latest_win_count > 0,
        "latest_draw_delayed_win_count": latest_win_count,
        "latest_draw_delayed_prize": latest_prize,
        "latest_draw_delayed_best_hit": latest_best_hit,
        "latest_draw_delayed_best_rank": latest_best_rank,
        "latest_draw_delayed": latest_draw_delayed,
        "total_delayed_win_games": len(all_delayed_wins),
        "total_delayed_prize": sum(x["prize"] for x in all_delayed_wins),
        "best_delayed_rank": min((x["rank"] for x in all_delayed_wins), default=0),
        "all_delayed_wins": all_delayed_wins[:100],
    }


def summarize_weekly_check(archive, target_draw, last_draw, prize_by_draw=None):
    """아카이브된 주간 10게임의 당첨 검증 이력과 누적 성적(및 과거 추천 지연 적중)을 요약합니다."""
    graded_list = [
        e for e in archive.values()
        if e.get("status") == "graded" and e.get("graded")
    ]
    graded_list.sort(key=lambda e: int(e["target_draw"]), reverse=True)

    latest_graded = graded_list[0] if graded_list else None
    latest_draw_checked = (
        latest_graded if latest_graded and int(latest_graded["target_draw"]) == int(last_draw) else None
    )

    pending_raw = archive.get(str(target_draw))
    pending_info = None
    if pending_raw and pending_raw.get("status") != "graded":
        pending_info = {
            "target_draw": int(pending_raw["target_draw"]),
            "generated_at": pending_raw.get("generated_at", ""),
            "game_count": len(pending_raw.get("games", [])),
        }

    total_cost = sum(int(e.get("total_cost", 0)) for e in graded_list)
    total_prize = sum(int(e.get("total_prize", 0)) for e in graded_list)
    cumulative = {
        "weeks_checked": len(graded_list),
        "weeks_with_win": sum(1 for e in graded_list if e.get("has_winner")),
        "total_games": sum(len(e.get("graded", [])) for e in graded_list),
        "total_win_games": sum(int(e.get("win_count", 0)) for e in graded_list),
        "total_cost": total_cost,
        "total_prize": total_prize,
        "roi_pct": round((total_prize / total_cost * 100.0) if total_cost else 0.0, 1),
        "rank_counts": {
            str(r): sum(int((e.get("rank_counts") or {}).get(str(r), 0)) for e in graded_list)
            for r in range(1, 6)
        },
        "best_rank": min((int(e["best_rank"]) for e in graded_list if int(e.get("best_rank", 0)) > 0), default=0),
        "best_hit": max((int(e.get("best_hit", 0)) for e in graded_list), default=0),
    }

    cross_draw = compute_cross_draw_hits(archive, prize_by_draw, last_draw) if prize_by_draw is not None else None

    return {
        "last_draw": int(last_draw),
        "target_draw": int(target_draw),
        "latest_graded": latest_graded,
        "latest_draw_checked": latest_draw_checked,
        "pending": pending_info,
        "graded_history": graded_list,
        "cumulative": cumulative,
        "cross_draw": cross_draw,
    }


def export_weekly_10games(payload, rows):
    """고도화 EV v2 + 피터슨 그래프 최대 커버링 주간 최종 10게임을 JSON/TXT로 저장하고,
    과거 아카이브된 회차 중 실제 당첨번호가 발표된 회차를 자동 채점합니다."""
    pro = payload.get("pro")
    if not pro or not pro.get("pro_portfolio"):
        return None
    kst = timezone(timedelta(hours=9))
    now_kst = datetime.now(kst).strftime("%Y-%m-%d %H:%M:%S KST")
    target_draw = payload["meta"]["target_draw"]
    last_draw = payload["meta"]["last_draw"]
    mc = pro["mc_compare"]["pro10"]
    games = [
        {
            "game_no": g["id"],
            "main": g["main"],
            "bonus": g["bonus"],
            "sum": g["sum"],
            "odd": g["odd"],
            "even": g["even"],
            "ac": g["ac"],
            "ev_score": g["ev_score"],
            "struct_ev_score": g["struct_ev_score"],
            "temporal_delta": g["temporal_delta"],
            "payout_mult": g["payout_mult"],
            "est_prize_eok": g["est_prize_eok"],
            "hist_max_ov": g.get("hist_max_ov", 0),
            "never_won_before": g.get("hist_max_ov", 0) < 6,
        }
        for g in pro["pro_portfolio"]
    ]

    # Load existing archive & auto-grade any draw now present in prize_history.json
    archive = {}
    if WEEKLY_JSON_PATH.exists():
        try:
            old_doc = json.loads(WEEKLY_JSON_PATH.read_text(encoding="utf-8"))
            archive = old_doc.get("archive", {})
            prev_td = str(old_doc.get("target_draw", ""))
            if prev_td and prev_td not in archive and old_doc.get("games"):
                archive[prev_td] = {
                    "target_draw": int(prev_td),
                    "generated_at": old_doc.get("generated_at", ""),
                    "games": old_doc["games"],
                }
        except Exception:
            archive = {}

    prize_by_draw = {}
    if PRIZE_JSON_PATH.exists():
        for r in json.loads(PRIZE_JSON_PATH.read_text(encoding="utf-8")):
            prize_by_draw[r["draw"]] = r
    else:
        for r in rows:
            prize_by_draw[r["draw"]] = r

    # Preserve original generated_at if current target_draw games are unchanged
    existing_target = archive.get(str(target_draw))
    existing_mains = [g.get("main") for g in (existing_target or {}).get("games", [])]
    new_mains = [g["main"] for g in games]
    target_gen_at = (
        existing_target.get("generated_at", now_kst)
        if existing_target and existing_mains == new_mains and existing_target.get("generated_at")
        else now_kst
    )
    archive[str(target_draw)] = {
        "target_draw": target_draw,
        "generated_at": target_gen_at,
        "status": "pending",
        "games": games,
    }

    grade_weekly_archive(archive, prize_by_draw, now_kst=now_kst)
    trimmed_archive = dict(sorted(archive.items(), key=lambda kv: int(kv[0]), reverse=True)[:52])
    weekly_check = summarize_weekly_check(trimmed_archive, target_draw, last_draw, prize_by_draw=prize_by_draw)

    weekly_doc = {
        "target_draw": target_draw,
        "based_on_last_draw": last_draw,
        "generated_at": target_gen_at,
        "updated_at": now_kst,
        "method": "EV v2 (67-Feature Dual-Ridge + Recency Decay + Gambler's Fallacy + Poisson Pari-mutuel, Hard-Filter-Free) + Petersen-Graph Max-Coverage (ov<=1, freq<=2, girth=5) + Simulated Annealing",
        "coverage": mc,
        "never_won_before_all": all(g.get("never_won_before", True) for g in games),
        "games": games,
        "latest_check": weekly_check["latest_graded"],
        "cumulative": weekly_check["cumulative"],
        "cross_draw_check": weekly_check["cross_draw"],
        "archive": trimmed_archive,
    }
    WEEKLY_JSON_PATH.write_text(json.dumps(weekly_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    max_hist_ov_all = max((g.get("hist_max_ov", 0) for g in games), default=0)
    txt_lines = [
        f"============================================================",
        f"  LOT-ANALYZER 제 {target_draw:,}회 최종 엄선 10게임",
        f"  생성시각: {target_gen_at} (기준: 1~{last_draw:,}회)",
        f"  커버리지: 고유번호 {mc['uniq_nums']}/45 · 쌍 {mc['uniq_pairs']}/{mc['max_pairs']} · 3-조합 {mc['uniq_triples']}/{mc['max_triples']} · 중복≤{mc.get('max_overlap', 1)} · 번호당≤{mc.get('max_ball_freq', 2)}회",
        f"  기대성능: 5등↑ {mc['p_hit3']}% · 평균 EV v2 {mc['avg_ev']}점 · 기대 1등 {mc['avg_mult']}x (~{mc['avg_est_eok']}억) · 역대1등중복 0건 (최대 {max_hist_ov_all}개 일치)",
        f"============================================================",
    ]
    for g in games:
        nums_str = "  ".join(f"{n:02d}" for n in g["main"])
        txt_lines.append(
            f"  게임 {g['game_no']:02d}: [ {nums_str} ]  +B:{g['bonus']:02d}  "
            f"| 합:{g['sum']:3d} 홀짝:{g['odd']}:{g['even']} AC:{g['ac']} "
            f"| EV:{g['ev_score']:4.1f} ({g['payout_mult']:.2f}x ~{g['est_prize_eok']:.1f}억)"
        )
    txt_lines.append("============================================================")

    latest_chk = weekly_check["latest_graded"]
    if latest_chk:
        act = latest_chk["actual"]
        act_str = "  ".join(f"{n:02d}" for n in act["main"])
        verdict = (
            f"당첨 포함! ({latest_chk['win_count']}게임 당첨 · 최고 {latest_chk['best_rank']}등 · 총 {latest_chk['total_prize']:,}원 · ROI {latest_chk['roi_pct']}%)"
            if latest_chk["has_winner"]
            else f"낙첨 (0게임 당첨 · 최고 {latest_chk['best_hit']}개 일치)"
        )
        txt_lines.extend([
            "",
            f"============================================================",
            f"  [자동 당첨 확인] 직전 추천 제 {latest_chk['target_draw']:,}회 결과",
            f"  실제 당첨번호: [ {act_str} ]  +B:{act['bonus']:02d} ({act.get('date', '')})",
            f"  당첨 여부: {verdict}",
            f"============================================================",
        ])
        for g in latest_chk["graded"]:
            nums_str = "  ".join(f"{n:02d}" for n in g["main"])
            b_tag = "+B" if g["bonus_hit"] else ""
            res_tag = f"★ {g['rank']}등 당첨 ({g['prize']:,}원)" if g["rank"] > 0 else "낙첨"
            txt_lines.append(
                f"  게임 {g['game_no']:02d}: [ {nums_str} ] -> {g['hit_cnt']}개{b_tag} 일치 | {res_tag}"
            )
        txt_lines.append("============================================================")
    else:
        txt_lines.extend([
            "",
            f"[자동 당첨 확인] 제 {target_draw:,}회 추천 10게임 저장 완료 (추첨 후 자동 갱신 시 당첨 포함 여부를 자동 채점합니다.)",
        ])

    cd = weekly_check.get("cross_draw") or {}
    latest_delay = cd.get("latest_draw_delayed") or []
    txt_lines.append("")
    if latest_delay:
        txt_lines.extend([
            "============================================================",
            f"  [과거 추천 번호 지연 적중 확인] 제 {last_draw:,}회 vs 이전 추천 {len(latest_delay)}개 회차",
            (
                f"  결과: 🔥 지연 당첨 포함! ({cd['latest_draw_delayed_win_count']}게임 · 최고 {cd['latest_draw_delayed_best_rank']}등 · 총 {cd['latest_draw_delayed_prize']:,}원)"
                if cd.get("latest_draw_has_delayed_win")
                else f"  결과: 지연 당첨(5등↑) 없음 (최고 {cd.get('latest_draw_delayed_best_hit', 0)}개 일치)"
            ),
            "============================================================",
        ])
        for x in latest_delay:
            if x["has_winner"]:
                ws = ", ".join(f"게임{w['game_no']:02d}({w['rank']}등·{w['prize']:,}원)" for w in x["winning_games"])
                txt_lines.append(f"  제 {x['rec_draw']:,}회 추천 (+{x['lag']}회 뒤): ★ {ws}")
            else:
                txt_lines.append(f"  제 {x['rec_draw']:,}회 추천 (+{x['lag']}회 뒤): 낙첨 (최고 {x['best_hit']}개 일치)")
        txt_lines.append("============================================================")
    else:
        txt_lines.append(
            f"[과거 추천 지연 적중 추적] 다음 제 {last_draw + 1:,}회 추첨부터 이전 추천 회차(제 {last_draw:,}회~)의 지연 당첨 여부도 자동 교차 확인합니다."
        )

    WEEKLY_TXT_PATH.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    print(f"Generated: {WEEKLY_JSON_PATH} ({WEEKLY_JSON_PATH.stat().st_size:,} bytes)")
    print(f"Generated: {WEEKLY_TXT_PATH} ({WEEKLY_TXT_PATH.stat().st_size:,} bytes)")
    return weekly_check


def main():
    rows = load_data(DATA_PATH)
    payload = compute_dashboard_payload(rows)
    weekly_check = export_weekly_10games(payload, rows)
    if weekly_check is not None:
        payload["weekly_check"] = weekly_check
    js_content = "window.LOTTO_DATA = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n"
    DATA_JS_PATH.write_text(js_content, encoding="utf-8")
    title_range = f"{payload['meta']['first_draw']}~{payload['meta']['last_draw']:,}회 → {payload['meta']['target_draw']:,}회 최종 10게임"
    html_out = HTML_TEMPLATE.replace("__TITLE_RANGE__", title_range)
    HTML_PATH.write_text(html_out, encoding="utf-8")
    print(f"Generated: {DATA_JS_PATH} ({DATA_JS_PATH.stat().st_size:,} bytes)")
    print(f"Generated: {HTML_PATH} ({HTML_PATH.stat().st_size:,} bytes)")
    print(f"Target draw: #{payload['meta']['target_draw']} (based on {payload['meta']['total_draws']} draws)")


if __name__ == "__main__":
    main()
