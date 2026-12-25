// Steps through every inventory a maker could hold, one window at a time. See replay.py for the
// meaning of the arrays; REAL is float or double. An inventory state is
// (what we know we hold, a sale we have not heard of, a purchase we have not heard of).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CAP 6
#define LEVELS (2 * CAP + 1)
#define STATES (4 * LEVELS)

typedef struct {
    int cut;                 // one unit sold (+1) or bought back (-1) by a hedge
    int hold, can_sell, can_buy;
} Case;

// Returns 0 if this state cannot happen, or if hedging would change nothing.
static int look(int s, int hedged, Case *c) {
    int known = s / 4 - CAP, sale = s >> 1 & 1, bought = s & 1, truth = known - sale + bought;
    if (truth < -CAP || truth > CAP) return 0;
    c->cut = hedged && truth * known > 0 ? (known > 0) - (known < 0) : 0;
    if (hedged && !c->cut) return 0;
    int k = known - c->cut;
    c->hold = truth - c->cut;
    c->can_sell = !sale && k > -CAP;
    c->can_buy = !bought && k < CAP;
    return 1;
}

// 0: no fill, 1: a fill heard of by the next decision, 2: one heard of later
static inline int next(int hold, int ask, int bid) {
    return (hold - (ask == 1) + (bid == 1) + CAP) * 4 + (ask == 2) * 2 + (bid == 2);
}

// `slopes`, `totals` and `start` may be null: then only values are worked out.
// Returns 1 if memory ran out.
int sweep(int64_t windows, int64_t seconds, const REAL *ask, const REAL *bid, const REAL *sold,
          const REAL *bought, const REAL *hedge, const REAL *move, const REAL *sell, const REAL *buy,
          const REAL *funding, const REAL *spread, const REAL *bonus, double risk, const double *start,
          double *values, REAL **slopes, double *totals) {
    double *worth = malloc((seconds + 1) * STATES * sizeof(double));
    if (!worth) return 1;
    for (int64_t w = 0; w < windows; w++) {
        memset(worth + seconds * STATES, 0, STATES * sizeof(double));
        double here[STATES] = {0}, there[STATES];
        for (int back = 1; back >= 0; back--) {  // first backwards for values, then forwards for chances
            if (!back && !start) break;
            if (!back) for (int k = 0; k < LEVELS; k++) here[4 * k] = start[k];
            for (int64_t n = 0; n < seconds; n++) {
                int64_t t = back ? seconds - 1 - n : n, i = w * seconds + t;
                const double *later = worth + (t + 1) * STATES;
                double *now = worth + t * STATES;
                memset(there, 0, sizeof there);
                for (int s = 0; s < STATES; s++) {
                    now[s] = back ? 0 : now[s];
                    if (!back && here[s] == 0) continue;
                    int64_t r = i * LEVELS + s / 4;
                    const REAL *a = ask + 3 * r, *b = bid + 3 * r;
                    double score[2] = {0, 0};
                    Case c;
                    int can_hedge = look(s, 1, &c);
                    for (int h = 0; h < 2; h++) {
                        if (!look(s, h, &c)) continue;
                        double money = (move[i] - funding[i]) * c.hold;
                        double charge = risk * spread[w] * c.hold * c.hold;
                        if (c.can_sell) money += sold[r];
                        if (c.can_buy) money += bought[r];
                        if (c.cut > 0) money -= sell[i];
                        if (c.cut < 0) money -= buy[i];
                        int asks = c.can_sell ? 3 : 1, bids = c.can_buy ? 3 : 1;
                        double p = can_hedge ? (h ? hedge[r] : 1 - hedge[r]) : 1;
                        double mass = here[s] * p, total = 0, fills = 0;
                        for (int x = 0; x < asks; x++) for (int y = 0; y < bids; y++) {
                            double pa = c.can_sell ? a[x] : 1, pb = c.can_buy ? b[y] : 1;
                            int to = next(c.hold, x, y), filled = (x > 0) + (y > 0);
                            double then = later[to] + bonus[w] * filled;
                            total += pa * pb * then;
                            if (back) continue;
                            fills += pa * pb * filled;
                            there[to] += mass * pa * pb;
                            if (slopes && c.can_sell) slopes[0][3 * r + x] += mass * pb * then;
                            if (slopes && c.can_buy) slopes[1][3 * r + y] += mass * pa * then;
                        }
                        score[h] = total + money - charge;
                        if (back) {
                            now[s] += p * score[h];
                            continue;
                        }
                        if (slopes && c.can_sell) slopes[2][r] += mass;
                        if (slopes && c.can_buy) slopes[3][r] += mass;
                        if (totals) {
                            double *o = totals + 4 * w;
                            o[0] += mass * fills;
                            o[1] += h * mass;
                            o[2] += mass * money;
                            o[3] += mass * abs(c.hold) / seconds;
                        }
                    }
                    if (!back && slopes && can_hedge) slopes[4][r] += here[s] * (score[1] - score[0]);
                }
                if (!back) memcpy(here, there, sizeof here);
            }
        }
        for (int k = 0; k < LEVELS; k++) values[w * LEVELS + k] = worth[4 * k];
    }
    free(worth);
    return 0;
}
