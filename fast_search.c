/* The search of htn_hierarchical.HTNSolver over the drone's task tree, in C: depth-first branch and bound with the same
   order of alternatives, cost and dominance rules, so it returns the same plan. Stops after `limit` nodes with the best
   plan so far, so its result does not depend on how busy the machine is. Compiled on first use by htn_hierarchical.py. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define N 32
typedef struct { double c, t, e; int next; } Ent;
static int n, air, nent, cap_ent, *slot, cur[2 * N + 4], best[2 * N + 4], nbest;
static double D[N + 2][N + 2], bound[N], svc[N], dl[N], hor, full, rr, now_, w, best_cost;
static Ent *ent;
static unsigned long long *key;
static size_t cap, used;
static long nodes, lim;
static int oom;

static size_t find(unsigned long long k) {
    size_t h = (k * 0x9E3779B97F4A7C15ULL) >> 20 & (cap - 1);
    while (slot[h] != -2 && key[h] != k) h = (h + 1) & (cap - 1);
    return h;
}
static void grow(void) {
    size_t oc = cap; int *os = slot; unsigned long long *ok = key;
    cap *= 2; slot = malloc(cap * sizeof *slot); key = malloc(cap * sizeof *key);
    for (size_t i = 0; i < cap; i++) slot[i] = -2;
    for (size_t i = 0; i < oc; i++) if (os[i] != -2) { size_t h = find(ok[i]); slot[h] = os[i]; key[h] = ok[i]; }
    free(os); free(ok);
}
/* places: 0..n-1 targets, n = here, n+1 = base */
static void go(int p, unsigned rem, double h, double c, double t, double e, int depth) {
    if (++nodes > lim) return;
    if (!rem) {
        double d = D[p][n + 1];
        if (t + d > hor || e < d) return;
        if (c + d < best_cost) { best_cost = c + d; nbest = depth; memcpy(best, cur, depth * sizeof *cur); }
        return;
    }
    if (c + h - 1e-9 >= best_cost) return;
    unsigned long long k = ((unsigned long long)p << 32) | rem;
    size_t s = find(k);
    if (slot[s] == -2) { key[s] = k; slot[s] = -1; if (++used * 2 > cap) { grow(); s = find(k); } }
    for (int i = slot[s]; i >= 0; i = ent[i].next) if (ent[i].c <= c && ent[i].t <= t && ent[i].e >= e) return;
    int *q = &slot[s];
    while (*q >= 0) { Ent *x = &ent[*q]; if (c <= x->c && t <= x->t && e >= x->e) *q = x->next; else q = &x->next; }
    if (nent == cap_ent) {                      /* new entries go to the front, so no pointer into ent is kept */
        Ent *m = realloc(ent, 2L * cap_ent * sizeof *ent);
        if (!m) { oom = 1; nodes = lim; return; }
        ent = m; cap_ent *= 2;
    }
    ent[nent].c = c; ent[nent].t = t; ent[nent].e = e; ent[nent].next = slot[s]; slot[s] = nent++;
    int ord[N], m = 0;
    for (int i = 0; i < n; i++) if (rem >> i & 1) {
        int j = m++;
        while (j && D[p][ord[j - 1]] > D[p][i]) { ord[j] = ord[j - 1]; j--; }
        ord[j] = i;
    }
    for (int a = 0; a < m; a++) {
        int i = ord[a];
        double t2 = t + D[p][i], e2 = e - D[p][i], home = D[i][n + 1];
        if (t2 + home > hor || e2 < home) continue;
        t2 += svc[i]; if (air) e2 -= svc[i];
        if (e2 < home) continue;
        double late = now_ + t2 - dl[i]; if (late < 0) late = 0;
        cur[depth] = i;
        go(i, rem & ~(1u << i), h - bound[i], c + D[p][i] + svc[i] + w * late, t2, e2, depth + 1);
    }
    if (p != n + 1 && e < full) {
        int need = 0;
        for (int a = 0; a < m; a++) if (e - D[p][ord[a]] < D[ord[a]][n + 1]) need = 1;
        double d = D[p][n + 1], left = e - d;
        if (need && left >= 0) {
            double ch = rr * (full - left) / full;
            if (t + d + ch <= hor) { cur[depth] = -1; go(n + 1, rem, h, c + d + ch, t + d + ch, full, depth + 1); }
        }
    }
}
/* Writes the order of targets (-1 = recharge) to out and returns its length; -1 = no plan exists, -2 = none found in limit */
int solve(int n_, const double *dist, const double *svc_, const double *dl_, const double *bound_, double horizon, double energy,
          double full_, double recharge, double round_, double weight, int airtime, long limit, int *out, long *expanded) {
    n = n_; air = airtime; hor = horizon; full = full_; rr = recharge; now_ = round_; w = weight; lim = limit;
    double h = 0;
    for (int i = 0; i < n + 2; i++) for (int j = 0; j < n + 2; j++) D[i][j] = dist[i * (n + 2) + j];
    for (int i = 0; i < n; i++) { svc[i] = svc_[i]; dl[i] = dl_[i]; bound[i] = bound_[i]; h += bound[i]; }
    cap = 1 << 12; used = 0; nent = 0; cap_ent = 1 << 12; nodes = 0; nbest = 0; best_cost = INFINITY; oom = 0;
    slot = malloc(cap * sizeof *slot); key = malloc(cap * sizeof *key); ent = malloc(cap_ent * sizeof *ent);
    for (size_t i = 0; i < cap; i++) slot[i] = -2;
    go(n, n == 32 ? ~0u : (1u << n) - 1, h, 0, 0, energy, 0);
    free(slot); free(key); free(ent);
    *expanded = nodes;
    if (best_cost == INFINITY) return nodes > lim || oom ? -2 : -1;
    memcpy(out, best, nbest * sizeof *out);
    return nbest;
}
