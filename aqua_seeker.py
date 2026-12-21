"""AQUA-SEEKER: active groundwater exploration on a synthetic 8x8 grid (CS3081).

Demo:         python aqua_seeker.py --demo
Hard demo:    python aqua_seeker.py --demo --mismatch 0.20
Experiments:  python aqua_seeker.py            (writes results.json)
Standard library only. All data are synthetic.
"""
import argparse
import heapq
import json
import math
import random
import time
from dataclasses import dataclass

GRID = 8
N_HYPOTHESES = 20
SURVEY_COST, BOREHOLE_COST = 2.0, 8.0
BUDGET = 45.0
STOP_THRESHOLD = 0.002          # minimum information per unit cost
NOISE_LEVELS = (0.05, 0.15, 0.30)
MISMATCH_LEVELS = (0.0, 0.05, 0.10, 0.20)
METHODS = ("aqua", "eig_only", "random", "fixed_grid", "no_test")
CELLS = [(r, c) for r in range(GRID) for c in range(GRID)]
START = (0, 0)


@dataclass
class Scenario:
    terrain: list      # cost of entering each cell
    blocked: set
    hypotheses: list   # candidate water layouts (sets of wet cells)
    prior: list
    truth: set         # hidden real layout
    true_index: int


def normalize(values):
    total = sum(values)
    return [v / total for v in values]


def entropy(belief):
    return -sum(p * math.log(p) for p in belief if p > 0)


def make_scenario(seed, mismatch=0.0):
    """mismatch = chance that each cell of the real layout differs from the
    hypothesis it came from (the 'wrong information' difficult case)."""
    rng = random.Random(seed)
    terrain = [[rng.uniform(1.0, 4.0) for _ in range(GRID)] for _ in range(GRID)]
    blocked = {x for x in CELLS if x != START and rng.random() < 0.07}
    hypotheses = [{x for x in CELLS if rng.random() < 0.22}
                  for _ in range(N_HYPOTHESES)]
    # Synthetic prior: favours layouts with water under cheap terrain.
    prior = normalize([math.exp(0.04 * sum(1 / terrain[r][c] for r, c in h))
                       for h in hypotheses])
    true_index = rng.choices(range(N_HYPOTHESES), weights=prior)[0]
    truth = set(hypotheses[true_index])
    flip_rng = random.Random(f"flip-{seed}")
    truth ^= {x for x in CELLS if flip_rng.random() < mismatch}
    return Scenario(terrain, blocked, hypotheses, prior, truth, true_index)


def astar(start, goal, terrain, blocked, min_step):
    """Cheapest 4-direction path cost. Manhattan * cheapest cell is admissible."""
    def h(x):
        return (abs(x[0] - goal[0]) + abs(x[1] - goal[1])) * min_step

    frontier = [(h(start), 0.0, start)]
    best = {start: 0.0}
    while frontier:
        _, g, cur = heapq.heappop(frontier)
        if cur == goal:
            return g
        if g > best[cur]:
            continue  # outdated queue entry
        r, c = cur
        for nxt in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            nr, nc = nxt
            if not (0 <= nr < GRID and 0 <= nc < GRID) or nxt in blocked:
                continue
            new_g = g + terrain[nr][nc]
            if new_g < best.get(nxt, math.inf):
                best[nxt] = new_g
                heapq.heappush(frontier, (new_g + h(nxt), new_g, nxt))
    return math.inf


def error_rate(kind, noise):
    return noise + 0.10 if kind == "survey" else noise * 0.35


def p_wet_given(h, cell, err):
    return 1 - err if cell in h else err


def bayes_update(belief, hypotheses, cell, err, wet):
    return normalize([
        p * (p_wet_given(h, cell, err) if wet else 1 - p_wet_given(h, cell, err))
        for p, h in zip(belief, hypotheses)])


def information_gain(belief, hypotheses, cell, err):
    """Current entropy minus expected entropy after a wet/dry reading."""
    pw = sum(p * p_wet_given(h, cell, err) for p, h in zip(belief, hypotheses))
    expected = (pw * entropy(bayes_update(belief, hypotheses, cell, err, True))
                + (1 - pw) * entropy(bayes_update(belief, hypotheses, cell, err, False)))
    return max(0.0, entropy(belief) - expected)


def recommend(belief, hypotheses, candidates):
    """Most probably wet cell among the cells a drill rig can reach."""
    def marginal(x):
        return sum(p for p, h in zip(belief, hypotheses) if x in h)
    return max(candidates, key=marginal)


def run(sc, method, noise, seed, budget=BUDGET, log=None):
    min_step = min(map(min, sc.terrain))
    reachable = [x for x in CELLS if x not in sc.blocked
                 and astar(START, x, sc.terrain, sc.blocked, min_step) < math.inf]
    options = [(x, k, c) for k, c in (("survey", SURVEY_COST),
               ("borehole", BOREHOLE_COST)) for x in reachable]
    grid_plan = [(x, "survey", SURVEY_COST) for x in reachable if sum(x) % 2 == 0]
    chooser = random.Random(f"choice-{seed}")
    belief, here, spent, tests, slowest = sc.prior[:], START, 0.0, 0, 0.0
    done = set()

    while method != "no_test":
        t0 = time.perf_counter()
        travel, affordable = {}, []
        for x, kind, cost in (grid_plan if method == "fixed_grid" else options):
            if (x, kind) in done:
                continue
            if x not in travel:  # one A* call per cell per decision
                travel[x] = astar(here, x, sc.terrain, sc.blocked, min_step)
            total = cost + travel[x]
            if total <= budget - spent:
                affordable.append((x, kind, total))
        if not affordable:
            break

        if method == "fixed_grid":
            pick = affordable[0]
        elif method == "random":
            pick = chooser.choice(affordable)
        else:
            def score(o):
                ig = information_gain(belief, sc.hypotheses, o[0],
                                      error_rate(o[1], noise))
                return ig / o[2] if method == "aqua" else ig
            pick = max(affordable, key=score)
            limit = STOP_THRESHOLD if method == "aqua" else 1e-9
            if score(pick) < limit:
                break
        slowest = max(slowest, time.perf_counter() - t0)

        cell, kind, total = pick
        err = error_rate(kind, noise)
        # Same cell + test gives the same reading for every method (fair test).
        noisy = random.Random(f"obs-{seed}-{cell}-{kind}").random() < err
        wet = (cell in sc.truth) != noisy
        belief = bayes_update(belief, sc.hypotheses, cell, err, wet)
        done.add((cell, kind))
        here, spent, tests = cell, spent + total, tests + 1
        if log is not None:
            log.append(f"{tests}. {kind:8} at {cell}: {'wet' if wet else 'dry'} "
                       f"(cost {total:.1f}, spent {spent:.1f})")

    best = recommend(belief, sc.hypotheses, reachable)
    return {"success": best in sc.truth, "cost": spent, "tests": tests,
            "top1": belief.index(max(belief)) == sc.true_index,
            "slowest": slowest, "cell": best}


def mcnemar_p(a, b):
    """Exact two-sided paired test on success/failure."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def evaluate(n, noise, mismatch=0.0, methods=METHODS):
    raw = {m: [run(make_scenario(5000 + i, mismatch), m, noise, 9000 + i)
               for i in range(n)] for m in methods}
    out = {}
    for m, res in raw.items():
        out[m] = {k: sum(r[k] for r in res) / n
                  for k in ("success", "cost", "tests", "top1")}
        out[m]["slowest"] = max(r["slowest"] for r in res)
    if "eig_only" in raw:
        out["p_value"] = mcnemar_p([r["success"] for r in raw["aqua"]],
                                   [r["success"] for r in raw["eig_only"]])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="show one exploration run")
    ap.add_argument("--mismatch", type=float, default=0.0,
                    help="demo only: chance each cell of the real layout is flipped")
    ap.add_argument("--scenarios", type=int, default=500)
    args = ap.parse_args()

    if args.demo:
        sc, log = make_scenario(42, args.mismatch), []
        res = run(sc, "aqua", 0.15, 123, log=log)
        print(*log, sep="\n")
        print(f"Recommended drill cell {res['cell']}: "
              f"{'WATER' if res['success'] else 'DRY'}")
        return

    results = {"n": args.scenarios, "noise": {}, "mismatch": {}}
    for noise in NOISE_LEVELS:
        results["noise"][str(noise)] = evaluate(args.scenarios, noise)
    for mm in MISMATCH_LEVELS:
        results["mismatch"][str(mm)] = evaluate(
            args.scenarios, 0.15, mm, ("aqua", "eig_only", "no_test"))
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
