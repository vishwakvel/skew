"""Formula market makers and the search that tunes them.

Each formula takes settings and returns a function from `View` to `Quote`. Settings are one
vector, or one row per game, so that many candidates can be tried side by side.
"""

import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
from torch import Tensor

from skew.data import CONFIGS
from skew.views import ALWAYS, Quote, View

Maker = Callable[[View], Quote]
MOVE_TO_SIGMA = math.sqrt(math.pi / 2)  # average size of a normal move, turned into its sigma


def _columns(p: Tensor, v: View) -> list[Tensor]:
    """Settings one by one, shaped to combine with the view of one dealer or of several."""
    return [x[:, None] if x.ndim and v.inv.ndim == 2 else x for x in p.unbind(-1)]


def _hedge_past(limit: Tensor, v: View) -> Tensor:
    return 10 * (v.inv.abs() - limit)


def _off_past(cutoff: Tensor, ask: Tensor, bid: Tensor, hedge: Tensor) -> Quote:
    """Stop quoting a side once its distance passes the cutoff."""
    return Quote(ask, bid, hedge, 20 * (ask - cutoff), 20 * (bid - cutoff))


def fixed(p: Tensor) -> Maker:
    """The same distance on both sides."""

    def quote(v: View) -> Quote:
        distance, limit, cutoff = _columns(p.exp(), v)
        width = distance * torch.ones_like(v.inv)
        return _off_past(cutoff, width, width, _hedge_past(limit, v))

    return quote


def avellaneda_stoikov(p: Tensor) -> Maker:
    """Avellaneda & Stoikov (2008), with a fixed horizon, plus hedging and a cutoff. Settings are logs, so always positive."""

    def quote(v: View) -> Quote:
        gamma, kappa, horizon, limit, cutoff = _columns(p.exp(), v)
        risk = gamma * (v.move * MOVE_TO_SIGMA) ** 2 * horizon
        half = risk / 2 + torch.log1p(gamma / kappa) / gamma
        return _off_past(cutoff, half - v.inv * risk, half + v.inv * risk, _hedge_past(limit, v))

    return quote


def glft(p: Tensor) -> Maker:
    """Gueant, Lehalle & Fernandez-Tapia (2013), long-horizon approximation, plus hedging and a cutoff."""

    def quote(v: View) -> Quote:
        gamma, kappa, arrive, limit, cutoff = _columns(p.exp(), v)
        sigma = v.move * MOVE_TO_SIGMA
        c1 = torch.log1p(gamma / kappa) / gamma
        growth = (1 + kappa / gamma) * torch.log1p(gamma / kappa)
        c2 = sigma * torch.sqrt(gamma / (2 * kappa * arrive) * torch.exp(growth))
        ask, bid = c1 - (2 * v.inv - 1) / 2 * c2, c1 + (2 * v.inv + 1) / 2 * c2
        return _off_past(cutoff, ask, bid, _hedge_past(limit, v))

    return quote


def tuned_rule(p: Tensor) -> Maker:
    """Follow the best rival, lean against inventory and with the flow, widen in danger, hedge
    past a limit, and stop quoting a side once it would be too far out."""

    def quote(v: View) -> Quote:
        c = _columns(p, v)
        follow = c[0] + (c[1] * v.best.movedim(-1, 0) + c[2] * v.best_slow.movedim(-1, 0))
        width = torch.maximum(follow, c[3] * torch.ones_like(v.inv)) + c[7] * v.impact + c[10] * v.jump_size
        lean = c[4] * v.inv - c[5] * v.flow_slow - c[6] * v.ret_slow
        ask, bid = width[0] - lean, width[1] + lean
        return _off_past(c[11], ask, bid, c[9] * (v.inv.abs() - c[8]))

    return quote


def gated_rule(p: Tensor) -> Maker:
    """The tuned rule, which also stops quoting a side that trails the best rival by too much.
    The patience shrinks when jumps, impact or moves are large, and on the side that adds inventory."""
    base = tuned_rule(p[..., :12])

    def quote(v: View) -> Quote:
        c, q = _columns(p[..., 12:], v), base(v)
        patience = c[0] - c[1] * v.jump_size - c[2] * v.impact - c[3] * (v.move - 1.5)
        trail = lambda ours, side, lean: 20 * (ours - v.best[..., side] - patience - lean * v.inv)
        ask_off = torch.maximum(q.ask_off, trail(q.ask, 0, c[4]))
        return replace(q, ask_off=ask_off, bid_off=torch.maximum(q.bid_off, trail(q.bid, 1, -c[4])))

    return quote


def back_off() -> Maker:
    """Quote nothing and hedge whatever is held."""

    def quote(v: View) -> Quote:
        wide, always = torch.full_like(v.inv, 4.0), torch.full_like(v.inv, ALWAYS)
        return Quote(wide, wide, always, always, always)

    return quote


@dataclass(frozen=True)
class Spec:
    build: Callable[[Tensor], Maker]
    start: Tensor
    width: Tensor  # how far the search looks at first


def _logs(*x: float) -> Tensor:
    return torch.tensor(x).log()


SPECS = {
    "fixed": Spec(fixed, _logs(0.8, 4.0, 2.0), torch.tensor([0.4, 0.4, 0.5])),
    "as": Spec(avellaneda_stoikov, _logs(0.1, 1.5, 0.5, 4.0, 2.0), torch.tensor([1.0, 0.6, 1.0, 0.4, 0.5])),
    "glft": Spec(glft, _logs(0.1, 1.5, 1.0, 4.0, 2.0), torch.tensor([1.0, 0.6, 1.0, 0.4, 0.5])),
    "rule": Spec(
        tuned_rule,
        torch.tensor([0.1, 0.7, 0.1, 0.4, 0.12, 0.3, 0.05, 0.3, 4.0, 2.0, 0.3, 2.5]),
        torch.tensor([0.2, 0.2, 0.2, 0.2, 0.08, 0.5, 0.1, 0.3, 1.2, 1.2, 0.3, 0.8]),
    ),
}
_RULE = SPECS["rule"]
SPECS["gated"] = Spec(
    gated_rule,
    torch.cat([_RULE.start, torch.tensor([0.7, 0.3, 0.0, 0.0, 0.1])]),
    torch.cat([_RULE.width, torch.tensor([0.4, 0.4, 0.3, 0.15, 0.1])]),
)


# --- tuning ---


@dataclass(frozen=True)
class Tuned:
    settings: Tensor
    score: float
    error: float  # one standard error, zero when the scorer gives none
    rounds: int
    levelled_off: bool


def tune(
    start: Tensor,
    width: Tensor,
    score: Callable[[Tensor, int], Tensor],
    seed: int,
    pop: int = 40,
    max_rounds: int = 12,
    updates: int = 10,
    stop_early: bool = True,
) -> Tuned:
    """Cross-entropy search from a random point near `start`.

    `score(settings, seed)` gives one number per row, or one row of games per row. After each round
    of updates the current centre is scored on games kept only for that. The search has levelled
    off once a full round improves that by under 1%. The final score uses fresh games again.
    """
    gen = torch.Generator().manual_seed(seed)
    centre = start + 0.5 * width * torch.randn(len(start), generator=gen)
    spread, seeds = width.clone(), iter(range(1_000_000 * (seed + 1), 1_000_000 * (seed + 2)))
    check, final = 1_000_000_000 + seed, 2_000_000_000 + seed
    best, best_centre, level = -math.inf, centre, False
    for done in range(1, max_rounds + 1):
        recent = []
        for _ in range(updates):
            tries = centre + spread * torch.randn(pop, len(start), generator=gen)
            result = score(tries, next(seeds))
            result = result.mean(-1) if result.ndim == 2 else result
            top = tries[result.topk(pop // 4).indices]
            centre = 0.6 * centre + 0.4 * top.mean(0)
            spread = (0.6 * spread + 0.4 * top.std(0)).clamp(min=0.02 * width)
            recent.append(centre)
        now_centre = torch.stack(recent[-5:]).mean(0)
        now = score(now_centre[None].expand(2, -1), check).mean().item()
        level = done > 1 and now - best < 0.01 * abs(best)
        if now > best:
            best, best_centre = now, now_centre
        if level and stop_early:
            break
    result = score(best_centre[None], final).double()
    error = result.std().item() / result.numel() ** 0.5 if result.numel() > 1 else 0.0
    return Tuned(best_centre, result.mean().item(), error, done, level)


GAMES_A_TRY, FINAL_GAMES, RESTARTS = 256, 40_000, 4


def _tune_one(job: tuple[str, int, list[float], list[float] | None]) -> dict:
    """One search for one formula against the training rivals: from scratch, or from known settings."""
    from skew.sim import play
    from skew.train import HARD, POOL

    torch.set_num_threads(2)
    name, seed, rival_rule, known = job
    spec, rival_rule = SPECS[name], torch.tensor(rival_rule)

    def score(settings: Tensor, seed: int) -> Tensor:
        n = len(settings)
        games = GAMES_A_TRY if n > 2 else FINAL_GAMES // n
        maker = spec.build(settings.repeat_interleave(games, 0))
        return play(maker, n * games, POOL, seed, rival_rule=rival_rule, copies=n, hard=HARD).view(n, games)

    began = time.monotonic()
    if known is None:
        t = tune(spec.start, spec.width, score, seed)
    else:
        t = tune(torch.tensor(known), spec.width / 2, score, seed)
    out = asdict(t) | {"settings": [round(x, 5) for x in t.settings.tolist()], "restart": seed}
    out |= {"minutes": round((time.monotonic() - began) / 60, 1)}
    print(name, json.dumps(out), flush=True)
    return out


def main() -> None:
    """Tune the rule first, since it is also a rival, then every formula against that rival."""
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(5) as pool:
        first = list(
            pool.map(_tune_one, [("rule", 10 + k, SPECS["rule"].start.tolist(), None) for k in range(2)])
        )
        rival = max(first, key=lambda t: t["score"])["settings"]
        jobs = [(name, k, rival, None) for name in SPECS for k in range(RESTARTS)]
        done = list(pool.map(_tune_one, jobs))
        found = {name: [t for job, t in zip(jobs, done) if job[0] == name] for name in SPECS}
        _search_again(pool, rival, found)


def retune() -> None:
    """Tune every formula again on the agent's own training games. The rival rule stays as it is.

    Starts from each formula's four best earlier settings, then twice more from the winner."""
    from concurrent.futures import ProcessPoolExecutor

    path = CONFIGS / "rules.json"
    rules = json.loads(path.read_text())
    best_first = lambda tries: sorted(tries, key=lambda t: -t["score"])
    job = lambda name, k, settings: (name, k, rules["rival_rule"], settings)
    with ProcessPoolExecutor(5) as pool:
        first = [job(n, k, rules[n][k]["settings"]) for n in SPECS for k in range(RESTARTS)]
        done = list(pool.map(_tune_one, first))
        found = {n: best_first(t for j, t in zip(first, done) if j[0] == n) for n in SPECS}
        again = [job(n, RESTARTS + k, found[n][0]["settings"]) for n in SPECS for k in range(2)]
        for j, t in zip(again, pool.map(_tune_one, again)):
            found[j[0]].append(t)
    rules |= {n: best_first(t) for n, t in found.items()}
    path.write_text(json.dumps(rules, indent=1) + "\n")


def _search_again(pool, rival: list[float], found: dict[str, list[dict]]) -> None:
    """Twice more from the best so far, in case the first searches narrowed too soon. Then save."""
    best_first = lambda tries: sorted(tries, key=lambda t: -t["score"])
    for k in range(RESTARTS, RESTARTS + 2):
        jobs = [(name, k, rival, best_first(found[name])[0]["settings"]) for name in SPECS]
        for name, t in zip(SPECS, pool.map(_tune_one, jobs)):
            found[name].append(t)
    result = {"rival_rule": rival} | {name: best_first(tries) for name, tries in found.items()}
    (CONFIGS / "rules.json").write_text(json.dumps(result, indent=1) + "\n")


def best_makers() -> dict[str, Maker]:
    """The best of each formula's restarts, plus quoting nothing."""
    rules = json.loads((CONFIGS / "rules.json").read_text())
    return {n: SPECS[n].build(torch.tensor(rules[n][0]["settings"])) for n in SPECS} | {
        "back_off": back_off()
    }


def _stress_one(job: tuple[str, str, float | None]) -> dict:
    from skew.rivals import DEVELOPMENT, TRAINING
    from skew.sim import play

    torch.set_num_threads(2)
    name, rivals, skill = job
    rule = torch.tensor(json.loads((CONFIGS / "rules.json").read_text())["rival_rule"])
    kinds = {"training": TRAINING, "development": DEVELOPMENT}[rivals]
    # the same unseen games for every maker
    x = play(best_makers()[name], 20_000, kinds, 3_000_000_000, skill=skill, rival_rule=rule).double()
    out = {"maker": name, "rivals": rivals, "pickoff_share": skill}
    out |= {"score": round(x.mean().item(), 2), "error": round(x.std().item() / len(x) ** 0.5, 2)}
    print(json.dumps(out), flush=True)
    return out


def stress() -> None:
    """Score every formula as pick-offs get worse, and against rivals it was not tuned on."""
    from concurrent.futures import ProcessPoolExecutor

    cases = [
        ("training", None),
        ("training", 0.0),
        ("training", 0.25),
        ("training", 1.0),
        ("development", None),
    ]
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(_stress_one, [(n, r, s) for r, s in cases for n in [*SPECS, "back_off"]]))


if __name__ == "__main__":
    commands = {"tune": main, "retune": retune, "stress": stress}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("usage: python -m skew.baselines tune|retune|stress")
    commands[sys.argv[1]]()
