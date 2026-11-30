/*
 * Burnside process for uniform unlabelled free trees, O(n) per step.
 *
 *   burnside chain n steps seed path|star none|stats|edges
 *   burnside aut k seed      (tree on stdin: n, then n-1 edges)
 *   burnside fix k seed      (permutation on stdin: n, then n ints)
 *
 * chain prints one line per step (stats: leaves maxdeg diameter;
 * edges: the edge list) and the time per step on stderr.  aut and
 * fix print k uniform automorphisms or k uniform trees fixed by the
 * permutation, one per line.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------- random */
static uint64_t rs[4];

static uint64_t rotl(uint64_t x, int k)
{
    return (x << k) | (x >> (64 - k));
}

static uint64_t next64(void)
{
    uint64_t r = rotl(rs[1] * 5, 7) * 9, t = rs[1] << 17;
    rs[2] ^= rs[0];
    rs[3] ^= rs[1];
    rs[1] ^= rs[2];
    rs[0] ^= rs[3];
    rs[2] ^= t;
    rs[3] = rotl(rs[3], 45);
    return r;
}

static void seed_rng(uint64_t s)
{
    for (int i = 0; i < 4; i++) {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        rs[i] = z ^ (z >> 31);
    }
}

/* uniform in [0, b), Lemire's method */
static uint32_t below(uint32_t b)
{
    uint64_t m = (uint64_t)(uint32_t)next64() * b;
    uint32_t l = (uint32_t)m;
    if (l < b) {
        uint32_t t = -b % b;
        while (l < t) {
            m = (uint64_t)(uint32_t)next64() * b;
            l = (uint32_t)m;
        }
    }
    return m >> 32;
}

static double unif(void)
{
    return (next64() >> 11) * 0x1.0p-53;
}

/* ---------------------------------------------------- workspace */
typedef struct {
    int n;
    int *eu, *ev;            /* edges */
    int *off, *nbr, *deg;    /* CSR adjacency */
    int *par, *ord, *lev;    /* BFS parent, order, level starts */
    int *label, *koff, *kid, *fill;
    int *a, *b, *seg, *seg2, *cnt, *touch;
    int *pi, *stk, *tmp;
    int *cv, *cs, *cl, *lstart, *lcnt; /* cycles */
} W;

static void *xmalloc(size_t k)
{
    void *p = malloc(k ? k : 1);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return p;
}

static W *w_new(int n)
{
    W *w = xmalloc(sizeof *w);
    int **f[] = {&w->eu, &w->ev, &w->nbr, &w->deg, &w->par, &w->ord,
                 &w->label, &w->kid, &w->fill, &w->a, &w->b,
                 &w->seg, &w->seg2, &w->cnt, &w->touch, &w->pi,
                 &w->stk, &w->tmp, &w->cv, &w->cs, &w->cl,
                 &w->lcnt};
    w->n = n;
    for (size_t i = 0; i < sizeof f / sizeof *f; i++)
        *f[i] = xmalloc(2 * (size_t)(n + 2) * sizeof(int));
    w->off = xmalloc((size_t)(n + 2) * sizeof(int));
    w->koff = xmalloc((size_t)(n + 2) * sizeof(int));
    w->lev = xmalloc((size_t)(n + 2) * sizeof(int));
    w->lstart = xmalloc((size_t)(n + 2) * sizeof(int));
    memset(w->cnt, 0, (size_t)(n + 2) * sizeof(int));
    return w;
}

static void build_csr(W *w)
{
    int n = w->n;
    memset(w->deg, 0, (size_t)n * sizeof(int));
    for (int i = 0; i < n - 1; i++) {
        w->deg[w->eu[i]]++;
        w->deg[w->ev[i]]++;
    }
    w->off[0] = 0;
    for (int v = 0; v < n; v++)
        w->off[v + 1] = w->off[v] + w->deg[v];
    for (int v = 0; v < n; v++)
        w->fill[v] = w->off[v];
    for (int i = 0; i < n - 1; i++) {
        w->nbr[w->fill[w->eu[i]]++] = w->ev[i];
        w->nbr[w->fill[w->ev[i]]++] = w->eu[i];
    }
}

/* ------------------------------------------------------- centre */
static int centre(W *w, int *c1)
{
    int n = w->n, *d = w->tmp, *q = w->stk, h = 0, t = 0;
    *c1 = -1;
    if (n == 1)
        return 0;
    for (int v = 0; v < n; v++) {
        d[v] = w->deg[v];
        if (d[v] == 1)
            q[t++] = v;
    }
    int left = n;
    while (left > 2) {
        int end = t;
        left -= end - h;
        for (; h < end; h++)
            for (int i = w->off[q[h]]; i < w->off[q[h] + 1]; i++)
                if (--d[w->nbr[i]] == 1)
                    q[t++] = w->nbr[i];
    }
    if (t - h == 2)
        *c1 = q[h + 1];
    return q[h];
}

/* ------------------------------------------------ AHU, linear */
static int bfs_levels(W *w, int r0, int r1)
{
    int t = 0, nl = 0;
    w->par[r0] = r1;
    w->ord[t++] = r0;
    if (r1 >= 0) {
        w->par[r1] = r0;
        w->ord[t++] = r1;
    }
    for (int h = 0; h < t;) {
        int end = t;
        w->lev[nl++] = h;
        for (; h < end; h++) {
            int v = w->ord[h];
            for (int i = w->off[v]; i < w->off[v + 1]; i++)
                if (w->nbr[i] != w->par[v]) {
                    w->par[w->nbr[i]] = v;
                    w->ord[t++] = w->nbr[i];
                }
        }
    }
    w->lev[nl] = t;
    return nl;
}

static int nkids(W *w, int v)
{
    return w->koff[v + 1] - w->koff[v];
}

/* children of level-i vertices, sorted by their labels (< m) */
static void sort_kids(W *w, int i, int m)
{
    int s = w->lev[i + 1], e = w->lev[i + 2], *c = w->tmp;
    memset(c, 0, (size_t)(m + 1) * sizeof(int));
    for (int h = s; h < e; h++)
        c[w->label[w->ord[h]] + 1]++;
    for (int l = 0; l < m; l++)
        c[l + 1] += c[l];
    for (int h = s; h < e; h++)
        w->a[c[w->label[w->ord[h]]]++] = w->ord[h];
    for (int h = 0; h < e - s; h++) {
        int x = w->a[h], p = w->par[x];
        w->kid[w->fill[p]++] = x;
    }
}

/* split one class a[s..e) by the j-th child label */
static void split(W *w, int s, int e, int j, int *count, int *out,
                  int *no, int *segs, int *ns)
{
    int nt = 0, done = 0;
    for (int h = s; h < e; h++) {
        int v = w->a[h];
        if (nkids(w, v) == j) {
            w->label[v] = *count;
            done = 1;
            continue;
        }
        int l = w->label[w->kid[w->koff[v] + j]];
        if (w->cnt[l]++ == 0)
            w->touch[nt++] = l;
    }
    *count += done;
    for (int k = 0; k < nt; k++) {
        int l = w->touch[k], c = w->cnt[l];
        w->cnt[l] = *no;
        segs[(*ns)++] = *no;
        *no += c;
    }
    for (int h = s; h < e; h++) {
        int v = w->a[h];
        if (nkids(w, v) > j)
            out[w->cnt[w->label[w->kid[w->koff[v] + j]]]++] = v;
    }
    for (int k = 0; k < nt; k++)
        w->cnt[w->touch[k]] = 0;
}

static int refine(W *w, int i)
{
    int s = w->lev[i], e = w->lev[i + 1], count = 0, ns = 1;
    memcpy(w->a, w->ord + s, (size_t)(e - s) * sizeof(int));
    w->seg[0] = 0;
    w->seg[1] = e - s;
    for (int j = 0; ns > 0; j++) {
        int no = 0, ns2 = 0, *out = w->b;
        for (int k = 0; k < ns; k++)
            split(w, w->seg[k], w->seg[k + 1], j, &count, out, &no,
                  w->seg2, &ns2);
        w->seg2[ns2] = no;
        memcpy(w->a, out, (size_t)no * sizeof(int));
        memcpy(w->seg, w->seg2, (size_t)(ns2 + 1) * sizeof(int));
        ns = ns2;
    }
    return count;
}

static void ahu(W *w, int r0, int r1)
{
    int nl = bfs_levels(w, r0, r1), m = 0;
    w->koff[0] = 0;
    for (int h = 0; h < w->n; h++) {
        int v = h;
        int k = w->deg[v] - (w->par[v] >= 0 ? 1 : 0);
        w->koff[v + 1] = w->koff[v] + k;
        w->fill[v] = w->koff[v];
    }
    for (int i = nl - 1; i >= 0; i--) {
        if (i + 1 < nl)
            sort_kids(w, i, m);
        m = refine(w, i);
    }
}

/* ------------------------------------------ uniform automorphism */
static void uniform_aut(W *w)
{
    int c1, c0 = centre(w, &c1), sp = 0;
    ahu(w, c0, c1);
    if (c1 < 0) {
        w->stk[sp++] = c0;
        w->stk[sp++] = c0;
    } else if (w->label[c0] == w->label[c1] && unif() < 0.5) {
        int p[] = {c0, c1, c1, c0};
        memcpy(w->stk, p, sizeof p);
        sp = 4;
    } else {
        int p[] = {c0, c0, c1, c1};
        memcpy(w->stk, p, sizeof p);
        sp = 4;
    }
    while (sp > 0) {
        int b = w->stk[--sp], a = w->stk[--sp];
        int *ka = w->kid + w->koff[a], *kb = w->kid + w->koff[b];
        int k = nkids(w, a);
        w->pi[a] = b;
        for (int i = 0; i < k;) {
            int j = i + 1;
            while (j < k && w->label[ka[j]] == w->label[ka[i]])
                j++;
            for (int h = i; h < j; h++)
                w->tmp[h - i] = kb[h];
            for (int h = j - i - 1; h > 0; h--) {
                int r = below(h + 1), x = w->tmp[h];
                w->tmp[h] = w->tmp[r];
                w->tmp[r] = x;
            }
            for (int h = i; h < j; h++) {
                w->stk[sp++] = ka[h];
                w->stk[sp++] = w->tmp[h - i];
            }
            i = j;
        }
    }
}

/* ------------------------------------- uniform invariant tree */
/* cycles counting-sorted by length: cycle c has vertices
 * cv[cs[c]..cs[c]+cl[c]); cycles of length m are lstart[m] ..
 * lstart[m]+lcnt[m]-1, so their vertices are contiguous */
static void cycles(W *w)
{
    int n = w->n, nc = 0, *seen = w->tmp, *vs = w->a;
    memset(seen, 0, (size_t)n * sizeof(int));
    memset(w->lcnt, 0, (size_t)(n + 1) * sizeof(int));
    int t = 0;
    for (int i = 0; i < n; i++) {
        if (seen[i])
            continue;
        int s = t;
        for (int j = i; !seen[j]; j = w->pi[j]) {
            seen[j] = 1;
            vs[t++] = j;
        }
        w->b[nc] = s;
        w->seg[nc++] = t - s;
        w->lcnt[t - s]++;
    }
    w->lstart[1] = 0;
    for (int m = 1; m < n; m++)
        w->lstart[m + 1] = w->lstart[m] + w->lcnt[m];
    memcpy(w->fill, w->lstart, (size_t)(n + 1) * sizeof(int));
    int *pos = w->seg2;
    for (int c = 0; c < nc; c++)
        pos[c] = w->fill[w->seg[c]]++;
    for (int c = 0; c < nc; c++) {
        w->cl[pos[c]] = w->seg[c];
        w->tmp[pos[c]] = w->b[c];
    }
    t = 0;
    for (int c = 0; c < nc; c++) {
        w->cs[c] = t;
        for (int h = 0; h < w->cl[c]; h++)
            w->cv[t++] = vs[w->tmp[c] + h];
    }
}

/* parent[0..k) in {0..k}, k = virtual root; weights x per root
 * edge and y per other edge; linear Prufer decoding */
static void forest(int k, double x, double y, int *code, int *deg,
                   int *parent)
{
    if (k == 1) {
        parent[0] = 1;
        return;
    }
    double p = x / (x + k * y);
    for (int i = 0; i <= k; i++)
        deg[i] = 1;
    for (int i = 0; i < k - 1; i++) {
        code[i] = unif() < p ? k : (int)below((uint32_t)k);
        deg[code[i]]++;
    }
    int ptr = 0;
    while (deg[ptr] != 1)
        ptr++;
    int leaf = ptr;
    for (int i = 0; i < k - 1; i++) {
        int s = code[i];
        parent[leaf] = s;
        if (--deg[s] == 1 && s < ptr) {
            leaf = s;
            continue;
        }
        do
            ptr++;
        while (deg[ptr] != 1);
        leaf = ptr;
    }
    parent[leaf] = k;
}

static int ne;

static void add_orbit(W *w, int x, int y, int m)
{
    for (int i = 0; i < m; i++) {
        w->eu[ne] = x;
        w->ev[ne++] = y;
        x = w->pi[x];
        y = w->pi[y];
    }
}

/* uniform vertex among the t vertices of cycles whose length is
 * one of the nd lengths in divs */
static int pool(W *w, int *divs, int nd, int t)
{
    int r = (int)below((uint32_t)t);
    for (int i = 0; i < nd; i++) {
        int d = divs[i], sz = d * w->lcnt[d];
        if (r < sz)
            return w->cv[w->cs[w->lstart[d]] + r];
        r -= sz;
    }
    return -1;
}

/* hang cycles c0..c0+k-1 of length m below a pool of t vertices */
static void hang(W *w, int c0, int k, int m, int t, int *divs,
                 int nd, int fixed)
{
    if (k == 0)
        return;
    int *par = w->par, *code = w->koff, *dg = w->label;
    forest(k, t, m, code, dg, par);
    for (int i = 0; i < k; i++) {
        int c = c0 + i, x = w->cv[w->cs[c]], y;
        if (par[i] == k)
            y = fixed >= 0 ? fixed : pool(w, divs, nd, t);
        else
            y = w->cv[w->cs[c0 + par[i]] + (int)below((uint32_t)m)];
        add_orbit(w, x, y, m);
    }
}

static int uniform_fixed(W *w)
{
    int n = w->n, *divs = w->stk, nd = 0;
    cycles(w);
    ne = 0;
    if (w->lcnt[1] > 0) {
        int r = w->cv[w->cs[w->lstart[1]]];
        hang(w, w->lstart[1] + 1, w->lcnt[1] - 1, 1, 1, 0, 0, r);
        divs[nd++] = 1;
    } else {
        for (int m = 1; m <= n; m += 2)
            if (w->lcnt[m])
                return 0;
        if (!w->lcnt[2])
            return 0;
        int c2 = w->lstart[2], k = w->lcnt[2];
        int pick = c2 + (int)below((uint32_t)k);
        int *x = w->cv + w->cs[pick], *f = w->cv + w->cs[c2];
        int u = x[0], v = x[1];
        w->eu[ne] = u;
        w->ev[ne++] = v;
        /* swap vertices so the chosen 2-cycle comes first and the
         * 2-cycle vertices stay contiguous */
        x[0] = f[0];
        x[1] = f[1];
        f[0] = u;
        f[1] = v;
        int pr[2] = {u, v};
        if (k > 1) {
            int *par = w->par, *code = w->koff, *dg = w->label;
            forest(k - 1, 2, 2, code, dg, par);
            for (int i = 0; i < k - 1; i++) {
                int c = c2 + 1 + i, x = w->cv[w->cs[c]], y;
                if (par[i] == k - 1)
                    y = pr[below(2)];
                else
                    y = w->cv[w->cs[c2 + 1 + par[i]] + (int)below(2)];
                add_orbit(w, x, y, 2);
            }
        }
        divs[nd++] = 2;
    }
    int first = divs[0];
    for (int m = first + 1; m <= n; m++) {
        if (!w->lcnt[m])
            continue;
        int t = 0, k = 0;
        for (int i = 0; i < nd; i++)
            if (m % divs[i] == 0) {
                w->tmp[n + k++] = divs[i];
                t += divs[i] * w->lcnt[divs[i]];
            }
        hang(w, w->lstart[m], w->lcnt[m], m, t, w->tmp + n, k, -1);
        divs[nd++] = m;
    }
    return ne == n - 1;
}

/* ------------------------------------------------------ driver */
static int bfs_far(W *w, int s, int *dist)
{
    int *q = w->stk, h = 0, t = 0, far = s;
    for (int v = 0; v < w->n; v++)
        dist[v] = -1;
    dist[s] = 0;
    q[t++] = s;
    while (h < t) {
        int v = q[h++];
        if (dist[v] > dist[far])
            far = v;
        for (int i = w->off[v]; i < w->off[v + 1]; i++)
            if (dist[w->nbr[i]] < 0) {
                dist[w->nbr[i]] = dist[v] + 1;
                q[t++] = w->nbr[i];
            }
    }
    return far;
}

static void print_stats(W *w)
{
    int leaves = 0, maxd = 0;
    for (int v = 0; v < w->n; v++) {
        leaves += w->deg[v] == 1;
        maxd = w->deg[v] > maxd ? w->deg[v] : maxd;
    }
    int a = bfs_far(w, 0, w->tmp), b = bfs_far(w, a, w->tmp);
    printf("%d %d %d\n", leaves, maxd, w->tmp[b]);
}

static void print_edges(W *w)
{
    for (int i = 0; i < w->n - 1; i++)
        printf("%d %d%c", w->eu[i], w->ev[i],
               i + 2 < w->n ? ' ' : '\n');
}

static int step(W *w)
{
    uniform_aut(w);
    if (!uniform_fixed(w))
        return 0;
    build_csr(w);
    return 1;
}

static int chain(int n, long steps, const char *start,
                 const char *out)
{
    W *w = w_new(n);
    for (int i = 0; i < n - 1; i++) {
        w->eu[i] = strcmp(start, "star") ? i : 0;
        w->ev[i] = i + 1;
    }
    build_csr(w);
    clock_t t = clock();
    for (long s = 0; s < steps; s++) {
        if (n > 1 && !step(w)) {
            fprintf(stderr, "invalid step\n");
            return 1;
        }
        if (!strcmp(out, "stats"))
            print_stats(w);
        else if (!strcmp(out, "edges"))
            print_edges(w);
    }
    double sec = (double)(clock() - t) / CLOCKS_PER_SEC;
    fprintf(stderr, "n %d steps %ld seconds %.6f per_step %.9f\n", n,
            steps, sec, sec / (steps ? steps : 1));
    return 0;
}

static int read_n(void)
{
    int n;
    if (scanf("%d", &n) != 1 || n < 1)
        exit(2);
    return n;
}

static int sample_aut(long k)
{
    int n = read_n();
    W *w = w_new(n);
    for (int i = 0; i < n - 1; i++)
        if (scanf("%d %d", &w->eu[i], &w->ev[i]) != 2)
            return 2;
    build_csr(w);
    for (long s = 0; s < k; s++) {
        if (n == 1)
            w->pi[0] = 0;
        else
            uniform_aut(w);
        for (int v = 0; v < n; v++)
            printf("%d%c", w->pi[v], v + 1 < n ? ' ' : '\n');
    }
    return 0;
}

static int sample_fix(long k)
{
    int n = read_n();
    W *w = w_new(n);
    int *p = xmalloc((size_t)n * sizeof(int));
    for (int v = 0; v < n; v++)
        if (scanf("%d", &p[v]) != 1)
            return 2;
    for (long s = 0; s < k; s++) {
        memcpy(w->pi, p, (size_t)n * sizeof(int));
        if (!uniform_fixed(w)) {
            printf("none\n");
            continue;
        }
        print_edges(w);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 7 && !strcmp(argv[1], "chain")) {
        seed_rng(strtoull(argv[4], 0, 10));
        return chain(atoi(argv[2]), atol(argv[3]), argv[5], argv[6]);
    }
    if (argc >= 4 && !strcmp(argv[1], "aut")) {
        seed_rng(strtoull(argv[3], 0, 10));
        return sample_aut(atol(argv[2]));
    }
    if (argc >= 4 && !strcmp(argv[1], "fix")) {
        seed_rng(strtoull(argv[3], 0, 10));
        return sample_fix(atol(argv[2]));
    }
    fprintf(stderr, "usage: see the comment at the top of %s\n",
            __FILE__);
    return 2;
}
