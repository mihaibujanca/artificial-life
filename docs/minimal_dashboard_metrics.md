# Minimal dashboard metrics for fixed-length program worlds

## Scope

This note assumes a very specific setup:

- fixed population size `N`
- one program per site
- every program is exactly 64 bytes
- all sites are always occupied
- programs are executed under a fixed interpreter with a fixed max step budget

So this is **not** a general-purpose metrics catalog. It is the minimal dashboard for this specific regime.

---

## Why this dashboard

The point is to track a small number of quantities that are:

- unambiguous
- cheap to compute
- directly informative about regime changes

The goal is not yet to detect mesoscopic phenomena like repair, affinity, catalysis, or molecule-like composites. This is just the instrument panel for the base system.

---

## Identity levels

There are already at least two different notions of identity in this world.

### 1. Raw sequence identity
Two programs are identical iff all 64 bytes match exactly.

This is crude but still useful as a bookkeeping notion.

### 2. Execution identity
Two programs may be different byte strings but behave similarly under execution.

This matters because exact-string diversity is not the same as semantic or behavioral diversity.

So metrics based on exact 64-byte equality should be interpreted as **raw sequence metrics**, not as the final notion of meaningful diversity.

---

## Minimal dashboard

## 1. Valid fraction

The fraction of current programs that satisfy the chosen validity criterion.

\[
f_{\mathrm{valid}}(t)=\frac{\#\mathrm{valid}(t)}{N}
\]

This is the first sanity metric.

It tells you whether the population is mostly executable structure or mostly junk under the interpreter.

---

## 2. Replicator fraction

The fraction of current programs that satisfy the chosen replicator criterion.

\[
f_{\mathrm{rep}}(t)=\frac{\#\mathrm{rep}(t)}{N}
\]

This is one of the main phase indicators.

It requires a strict operational definition of “replicator,” but the metric itself is basic.

---

## 3. Time to first valid program

The first time at which at least one valid program appears.

\[
\tau_{\mathrm{valid}}=\min\{t : \#\mathrm{valid}(t) > 0\}
\]

Only useful if the initial condition does not already make validity common.

---

## 4. Time to first replicator

The first time at which at least one replicator appears.

\[
\tau_{\mathrm{rep}}=\min\{t : \#\mathrm{rep}(t) > 0\}
\]

This is one of the most important onset metrics.

---

## 5. Runtime distribution

For each executed program or interaction event, record the number of execution steps before one of the following happens:

- halt
- crash / invalid termination
- timeout at the max step budget

At minimum track:

- mean runtime
- median runtime
- runtime histogram
- percentile summary

This belongs on the dashboard because runtime is part of the substrate semantics.

It captures effects of:

- no-op density
- spacing of active operations
- looping behavior
- dependence on the max step cutoff

A world full of short halting programs is not the same as a world full of programs that constantly run into the step budget.

---

## 6. Timeout fraction

The fraction of executed programs that hit the max step budget rather than halting or crashing earlier.

\[
f_{\mathrm{timeout}}(t)=\frac{\#\mathrm{timeout\,events}(t)}{\#\mathrm{executions}(t)}
\]

This is important enough to track separately from the full runtime distribution.

It tells you whether the step budget is acting as a major semantic boundary.

---

## 7. Replication events per step

The number of replication events observed at time `t` or in a fixed time window.

\[
R(t)=\#\mathrm{replication\ events\ at\ }t
\]

This distinguishes:

- one replicator merely existing
n- an actively replicative regime

---

## 8. Parent-offspring similarity

For every identified parent-offspring event, measure normalized sequence similarity.

\[
S_{\mathrm{po}} = 1 - \frac{1}{64}\operatorname{Ham}(x_{\mathrm{parent}},x_{\mathrm{offspring}})
\]

where `Ham` is Hamming distance on the 64-byte sequence.

At minimum track:

- mean parent-offspring similarity
- median similarity
- full distribution if feasible

This is not yet a full heredity metric, but it is the simplest direct measure of sequence-level inheritance quality.

---

## 9. Raw sequence diversity

Track diversity over exact 64-byte strings.

Two useful versions:

### 9a. Number of distinct raw sequences

\[
G_{\mathrm{raw}}(t)=\left|\{x_i(t)\}_{i=1}^N\right|
\]

where `x_i(t)` is the exact 64-byte sequence at site `i`.

### 9b. Raw sequence entropy

Let `p_g(t)` be the population frequency of exact sequence `g`.

\[
H_{\mathrm{raw}}(t)=-\sum_g p_g(t)\log p_g(t)
\]

These are useful, but should be interpreted cautiously.

They are bookkeeping metrics over exact strings, not final measures of semantic diversity.

---

## 10. Novel raw sequence count

The number of exact 64-byte strings appearing for the first time at time `t` or within a time window.

\[
\nu_{\mathrm{raw}}(t)=\#\{\text{exact sequences first appearing at }t\}
\]

This gives a basic exploration / novelty metric.

Again, this is novelty in **raw sequence space**, not necessarily novelty in semantic space.

---

## 11. Coarse execution-class diversity

This is the first step beyond raw strings.

Define a small set of coarse execution classes, for example:

- invalid / crash
- halts quickly
- halts late
- timeout
- causes self-copy
- modifies only partner
- inert / negligible effect

Then track the population distribution over these classes.

Possible summary metrics:

- number of occupied execution classes
- entropy over execution classes

This is more interpretable than exact-string diversity because it begins to separate raw syntactic variation from behavioral variation.

---

## Recommended minimal dashboard summary

If forced to keep only the most useful initial metrics, use:

1. valid fraction
2. replicator fraction
3. time to first replicator
4. runtime distribution
5. timeout fraction
6. replication events per step
7. parent-offspring similarity
8. raw sequence diversity
9. novel raw sequence count
10. coarse execution-class diversity

---

## Things deliberately excluded for now

These may become useful later, but do **not** belong in the minimal first dashboard for this specific setup:

- birth / death counts
- occupancy fraction
- length distribution
- cluster metrics
- repair metrics
- affinity metrics
- catalysis metrics
- mesoscopic object detectors
- compressibility / complexity scores
- ecological labels beyond strict replication

The reason is simple: either they are ill-defined in the current fixed-length always-occupied setup, or they belong to later validation and phenomenon detection rather than to the base dashboard.

---

## Final note

The most important distinction in interpreting this dashboard is:

- **raw sequence metrics** track exact 64-byte identity
- **execution metrics** track what the programs actually do

Raw sequence diversity is cheap and useful, but it should never be mistaken for semantic diversity.

Runtime and timeout behavior are already much closer to the real semantics of the substrate.