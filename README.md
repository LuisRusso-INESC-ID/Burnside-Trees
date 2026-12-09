# Burnside-Trees

Burnside-process sampling (Jerrum 1993) of unlabelled free trees and
degree-bounded trees (e.g. alkane skeletons, Δ = 4). Companion code
for an article in preparation for MDPI *Mathematics*. The manuscript
itself lives in a separate Overleaf project.

## Layout

| Path | Contents |
|---|---|
| `code/` | Python prototypes, tests and experiments |
| `c/` | C implementation of the free-tree chain |
| `README.md` | Results, research notes and open tasks |
| `requirements.txt` | Python dependencies |

Files in `code/`:

| File | What it does |
|---|---|
| `fixcount.py` | Closed formula F(σ); Burnside sum |
| `bp_free.py` | Burnside process for free trees |
| `bp_degree.py` | DP count and sampler, max degree ≤ Δ |
| `mixing_exact.py` | Exact lumped transition matrix |
| `mix2.py` | Spectral gap and t_mix tables |
| `brute.py` | Brute-force check of F(σ) |
| `test_free.py` | Statistical checks, free trees |
| `test_degree.py` | Statistical checks, bounded degree |
| `exact_degree.py` | Exact recursive sampler, max degree ≤ Δ |
| `test_c.py` | Statistical checks of the C code |
| `vs_wilf.py` | Comparison with Wilf's sampler |
| `deg_vs_wilf.py` | Comparison with rejection sampler |
| `timing.py` | Running times of all samplers |
| `stats_tests.py` | Tests on independent samples; τ with errors |
| `deg_cost.py` | Cost of the degree recurrence vs cycle type |

Each step of the free-tree chain takes O(n) time, in Python and in
C: linear AHU labels (bucket sort and splitting by successive child
labels), linear Prüfer decoding, and pool draws that scan at most
τ(k) ≤ k divisor lengths. `c/burnside.c` has three modes: `chain`
(runs the chain), `aut` and `fix` (sample automorphisms or
invariant trees for the tests); see the comment at its top.

## How to run

Python 3 with `numpy`, `scipy` and `networkx` (the last only for
tests and the Wilf baseline):

```sh
pip install -r requirements.txt
cd code
python3 fixcount.py        # Burnside sums
python3 brute.py 8         # brute-force check, about 20 s
python3 test_free.py       # about 1 min
python3 test_degree.py     # about 18 min
python3 test_c.py          # builds ../c/burnside, then tests it
python3 mix2.py 6-14       # exact mixing, free trees
python3 mix2.py 6-16 4     # exact mixing, Δ = 4
python3 vs_wilf.py
python3 deg_vs_wilf.py
python3 timing.py          # about 1 h, capped per measurement
python3 timing.py 1        # repetition with seed 1, skips caps
python3 timing.py summary log1 log2 ...   # mean +- sd
python3 stats_tests.py uniform   # also: exact, exact4, tau, tau4
python3 deg_cost.py 4 40   # Delta, steps per size
```

The C code needs a C11 compiler: `make -C c`.

## 1. Fixed-point count for free trees

Let σ ∈ S_n have c_m cycles of length m. Put
s_m = Σ_{d|m} d·c_d (vertices in cycles whose length divides m) and
t_m = s_m − m·c_m (only proper divisors).

**Proposition.** The number of labelled trees on [n] having σ as an
automorphism is

- if c_1 ≥ 1:
  F(σ) = c_1^{c_1−2} · Π_{m≥2, c_m>0} t_m · s_m^{c_m−1}
- if c_1 = 0: F(σ) = 0 unless all cycles are even and c_2 ≥ 1;
  in that case
  F(σ) = (2c_2)^{c_2−1} · Π_{m≥4, c_m>0} t_m · s_m^{c_m−1}

**Proof sketch.**

- *If σ has a fixed point r:* root the tree at r. The parent map p
  commutes with σ. So p sends each k-cycle C onto a single m-cycle P
  with m | k, and p is determined by where one representative of C
  goes, which gives m choices.
- *Acyclicity:* p is acyclic exactly when the induced parent
  relation on cycles is an arborescence rooted at {r}.
- *Counting level by level:* group the cycles of length k into one
  level. They form a rooted forest. A root of that forest attaches
  to a cycle of a lower level (one of t_k vertices); a non-root
  cycle attaches to another k-cycle (k choices). Weighted Prüfer
  codes count such forests as
  t_k (t_k + k c_k)^{c_k−1} = t_k s_k^{c_k−1}.
  Level 1 gives c_1^{c_1−2}.
- *If σ has no fixed point:* every automorphism preserves the centre
  of the tree. So the centre is an edge {u,v} that σ flips, (u v) is
  a 2-cycle of σ, and odd cycles cannot attach to anything. Rooting
  at that edge, there are c_2 choices for it, times
  2(2c_2)^{c_2−2} for the other 2-cycles, which gives
  (2c_2)^{c_2−1}.

The rooted case is equivalent to Bartholdi–Diaconis, Theorem 3.3.
The flipped-edge case is what free trees add.

**Checks.**

- Equals brute force for every cycle type, n ≤ 8.
- Σ_λ F(λ)/z_λ gives 1, 1, 1, 2, 3, 6, 11, 23, 47, 106, 235, 551,
  1301, 3159, 7741, 19320, 48629, 123867, 317955, 823065
  (n = 1..20), which is OEIS A000055.

**Prior art (checked).** The formula is classical. It is
equation (2.16) of Bergeron, Labelle and Leroux, *Discrete Appl.
Math.* 34 (1991) 49–66, built on Labelle's closed form for rooted
trees (LNM 1234, 1986); a direct combinatorial proof is due to
Constantineau and Labelle, *Stud. Appl. Math.* 84 (1991) 105–118.
Their flipped-edge case, 2^{c_2+c_4+…−1}·a_τ with τ of type
(c_2, c_4, …), agrees with the product above for all 1596 cycle
types with n ≤ 18. The paper credits them and claims only the
bijective form used by the sampler.

## 2. Burnside process for free trees (`bp_free.py`)

- **Uniform automorphism.** Find the centre and compute AHU
  canonical labels of the rooted subtrees. Then map the centre to
  itself, or swap the two centre vertices with probability 1/2 when
  the two halves are isomorphic. Recursively, match the children of
  a and b inside each isomorphism class by a uniform random
  bijection. This gives a uniform element of the coset of
  isomorphisms a→b, so the result is uniform in Aut(T). Runs in
  O(n log n).
- **Uniform σ-invariant tree.** Process the levels of the proof in
  increasing cycle length. For each level, draw a weighted Prüfer
  code (entry "external" with probability x/(x+ky), otherwise a
  uniform node) and decode it into the forest. Attach each forest
  root to a uniform vertex among the cycles below; attach each
  internal node to a uniform vertex of its parent cycle. Finally,
  propagate the edges along σ. Runs in O(n log n).
- **Validation.**
  - The automorphism sampler and the fixed-tree sampler pass χ²
    uniformity tests against brute force (n = 7, every cycle type).
  - The chain is uniform over unlabelled trees for n = 8 (23 trees,
    thinned, 3 seeds, p = 0.98, 0.77, 0.39) and n = 10.
- **Against Wilf's exact sampler (NetworkX), n = 300, 2000 samples
  each:**

| | Wilf mean | Burnside mean | KS p |
|---|---|---|---|
| leaves | 132.17 | 132.21 | 0.94 |
| max degree | 7.41 | 7.40 | 1.00 |
| diameter | 47.30 | 47.64 | 0.69 |

- **Speed (Python):** 3 ms/step at n = 10³, 34 ms at 10⁴, 0.57 s at
  10⁵.

## 3. Bounded degree (`bp_degree.py`)

Example: alkane skeletons with Δ = 4. The set of labelled trees with
maximum degree ≤ Δ is S_n-invariant, so the Burnside process on it
targets the uniform distribution on unlabelled trees with maximum
degree ≤ Δ. Step 1 (uniform automorphism) is unchanged. Step 2 needs
a count of σ-invariant trees with the degree bound.

**Degree bookkeeping.** A child k-cycle attached to a parent m-cycle
gives each parent vertex k/m children; call this its *load*. A
non-root vertex therefore needs total load ≤ Δ − 1.

**Recurrence.** Let H(m, c, s) be the number of ways to hang the
cycles with count vector c below an m-cycle with total load ≤ s. Fix
the first cycle z of the smallest length d* present. The subtree
containing z must be rooted at a d*-cycle. Summing over its content
a gives

    H(m,c,s) = Σ_a [binomials choosing a] · a_{d*} · m
               · H(d*, a − e_{d*}, Δ−1)
               · H(m, c − a, s − d*/m)

The same terms drive an exact recursive sampler.

**Checks.**

- With Δ = ∞ the DP reproduces the closed formula for all cycle
  types, n ≤ 14.
- Equals brute force for Δ = 2, 3, 4, n ≤ 7.
- Burnside sums equal direct enumeration of unlabelled trees,
  n ≤ 16:
  - Δ = 4: 1, 1, 1, 2, 3, 5, 9, 18, 35, 75, 159, 355, 802, 1858,
    4347, 10359, 24894, 60523, 148284, 366319
  - Δ = 3: 1, 1, 1, 2, 2, 4, 6, 11, 18, 37, 66, 135, 265, 552,
    1132, 2410, 5098, 11020, 23846, 52233
- The chain is uniform for n = 10, Δ = 4 (75 trees) and n = 11,
  Δ = 3 (66 trees).
- At n = 40, Δ = 4 it matches an exact rejection sampler (Wilf trees
  with max degree ≤ 4, acceptance 0.18): KS p = 1.00, 1.00, 0.48 for
  leaves, max degree, diameter.

**Bottleneck.** The DP costs about 3 ms/step at n = 20, 21 ms at 40,
0.11 s at 60 and 0.32 s at 80, roughly n⁴. It needs a C port and a
smarter DP: fixed points form a subtree at the top and could be
handled by a generating function.

## 4. Exact mixing (lumped chain, from cycle indices)

Free trees:

| n | trees | λ₂ | t_mix(1/4) |
|---|---|---|---|
| 8 | 23 | 0.653 | 4 |
| 10 | 106 | 0.634 | 5 |
| 12 | 551 | 0.630 | 6 |
| 14 | 3159 | 0.622 | 6 |

Trees with Δ ≤ 4:

| n | trees | λ₂ | t_mix(1/4) |
|---|---|---|---|
| 8 | 18 | 0.517 | 3 |
| 10 | 75 | 0.525 | 3 |
| 12 | 355 | 0.497 | 3 |
| 14 | 1858 | 0.498 | 4 |
| 16 | 10359 | 0.499 | 4 |

- The lumped kernel is symmetric and positive semidefinite
  (smallest eigenvalue 0).
- λ₂ stays bounded away from 1 (about 0.62–0.65 for free trees,
  about 0.5 for Δ = 4), while the worst-case t_mix grows slowly.
- For free trees the worst start is always the star:
  Aut = S_{n−1} produces highly symmetric σ.
- This is the pattern of a bounded relaxation time with logarithmic
  mixing, the same as Feng–Paguyo prove for parking functions.

**Conjecture to target:** for free trees, the relaxation time is
O(1) and t_mix = Θ(log n).

## 5. Handoff: context, status, next steps

**Goal.** An article for MDPI *Mathematics* on an algorithmic
application of Burnside's lemma. The chosen direction is
Burnside-process sampling (Jerrum 1993) of unlabelled **free** trees
and **degree-bounded** trees, e.g. alkane skeletons with Δ = 4. An
earlier idea of using unlabelled DAGs was set aside as higher risk.

**Related work to cite and position against.**

- L. Bartholdi, P. Diaconis, *An algorithm for uniform generation
  of unlabeled trees (Pólya trees), with an extension of Cayley's
  formula*, arXiv:2411.17613. It covers **rooted** trees only, with
  no mixing proof and roughly 20 steps observed empirically. Their
  stated open problems are a mixing-time analysis and other tree
  classes (e.g. phylogenetic trees).
- Exact samplers to compare against:
  - Nijenhuis–Wilf `ranrut` for rooted trees;
  - H. Wilf, *The uniform selection of free trees*, J. Algorithms 2
    (1981) 204–207 (used by `networkx.random_unlabeled_tree` and
    LAL);
  - Flajolet–Fusy–Pivoteau Boltzmann samplers for unlabelled
    structures;
  - a recent O(n) exact-size Pólya-tree sampler mentioned in
    arXiv:2605.06471 (leap generators).
- Burnside-process mixing results:
  - Goldberg–Jerrum, "The Burnside process converges slowly"
    (RANDOM'98);
  - Paguyo, set partitions, arXiv:2207.14269;
  - Diaconis–Zhong, importance sampling plus approximate orbit
    counting, arXiv:2501.11731;
  - Howes, Sylow double cosets, arXiv:2511.01058;
  - Diaconis–Lin–Ram, hypercube, arXiv:2511.01245;
  - Feng–Paguyo, Catalan structures and parking functions,
    arXiv:2605.16244 (bounded relaxation time with Θ(log n) mixing,
    the same pattern seen here).
- Prior art for the formula in §1: Bergeron–Labelle–Leroux (1991),
  Labelle (1986), Constantineau–Labelle (1991); see §1. Related:
  Liou–Mendes, J. Integer Seq. 26 (2023), on the character of S_n
  acting on labelled trees, and Stufler, DMTCS (2025), on the
  flipped central edge.

**Open tasks, in suggested order.**

1. Done: literature check for the formula in §1 (it is known).
2. Port both samplers to C, compare speed with Wilf / `ranrut` /
   Boltzmann, and run experiments at n = 10⁵–10⁶.
3. Speed up the degree DP (currently about n⁴). Fixed points form a
   subtree at the top, so they could be handled by a generating
   function or a DP in the number of fixed points instead of the
   full vector.
4. Mixing:
   - push the exact λ₂ computation further, using sparse or
     iterative eigensolvers for n ≥ 15;
   - empirical TV estimates from the star start for large n;
   - attempt a proof of O(1) relaxation time and Θ(log n) mixing,
     at least for a lumped statistic.
5. Possible further classes: Δ = 3 trees, trees with prescribed
   degree sequence, phylogenetic or binary trees (suggested by
   Bartholdi–Diaconis).
6. Write the paper (Overleaf project). The FCT acknowledgement is
   already in `main.tex` and must stay verbatim.
