# Notes on computational substrates, hidden priors, and emergent higher-order structure

## 1. The core problem

When exploring systems like interacting programs, tapes, artificial chemistries, or other computational substrates, the difficulty is not only that the rule space is large. The deeper difficulty is that seemingly innocent implementation choices already define a strong prior over what kinds of dynamics are easy, possible, or even meaningful.

Examples:
- Uniform sampling over byte values is not uniform in semantic space.
- Tape length is not just capacity; it changes execution geometry and mutational neighborhoods.
- A Turing-machine-like language is not a neutral substrate; it already imposes sequencing, addressing, and a semantic geometry on program space.
- Concatenation-based interaction may allow replication, but may not allow stable higher-order entities analogous to molecules.

The central question is therefore not merely: "What rules can I try?"

It is:

**What aspects of the substrate are doing real conceptual work, what is merely tunable, and what mesoscopic properties are genuinely emergent rather than built in?**

---

## 2. Three levels: microscopic specification, effective mechanism, phenomenological regime

The most useful distinction is not simply "structural prior" versus "parameter." That distinction is useful, but unstable. A better three-level split is:

### A. Microscopic specification
The exact formal choices that define the world.

Examples:
- 1D tape vs 2D lattice
- fixed length vs variable length
- synchronous vs asynchronous updates
- byte alphabet size
- neighborhood radius
- concatenation vs local read/write

### B. Effective mechanism
What those choices imply functionally.

Examples:
- locality of interaction
- bounded bandwidth of interaction
- maximum causal speed
- copy fidelity
- semantic sparsity
- mutational smoothness or brittleness
- conservation or cost structure

### C. Phenomenological regime
The actual class of behaviors generated.

Examples:
- well-mixed vs patchy ecological dynamics
- presence or absence of persistent heredity
- existence of stable mesoscopic objects
- error-threshold transitions
- replicator-dominated vs inert vs parasitic regimes

This matters because:
- something that looks "structural" at the microscopic level may be irrelevant if it leaves the effective mechanism unchanged;
- something that looks like a simple parameter may become effectively structural if changing it causes a phase transition in the phenomenology.

---

## 3. Structural constraints vs parameters vs regime variables

A practical working distinction:

### Structural constraints
These usually change the ontology of the world, or at least the family of possible mechanisms.

Typical examples:
- representation type: fixed tape, variable tape, graph, spatial field, stack machine
- execution scheme: sequential interpreter, local parallel updates, asynchronous scheduler
- interaction arity: unary, binary, k-ary, field-mediated
- interaction operator: concatenation, local rewrite, read/write, overlay, catalysis
- projection/heredity rule: split output, overwrite, neighbor-write, dynamic allocation
- topology family: well-mixed, lattice-local, graph-local, diffusion-mediated
- whether resource/cost/conservation exists at all

### Parameters
These tune a chosen ontology without obviously changing it.

Typical examples:
- tape length once fixed-length representation is chosen
- neighborhood radius once a locality-based topology is chosen
- diffusion coefficient
- mutation rate
- instruction budget
- population size
- alphabet size
- active-op density

### Regime variables
These may look like parameters syntactically, but if they cross a threshold they induce a different effective world.

Examples:
- mutation rate below vs above an error threshold
- neighborhood radius that makes the world effectively local vs effectively well-mixed
- resource abundance that turns competition on or off
- instruction density low enough for sparse modularity vs high enough for chaotic interference

So the clean rule is:

**Do not ask whether something is inherently structural or parametric. Ask whether changing it preserves the effective mechanism and phenomenological regime.**

---

## 4. What can be manipulated?

The full design space can be organized into a few major axes.

### 4.1 Representation
What counts as a state-bearing object?

- fixed-length tape
- variable-length tape
- multiple tapes
- graph-structured program
- spatially distributed local states
- field-like continuous substrate

Important consequences:
- what is a mutation?
- what counts as adjacency in state space?
- whether internal modularity is possible
- whether higher-order composite objects are even representable

### 4.2 Language / instruction semantics
What do symbols mean?

- opcode inventory
- no-op density
- branch density
- read/write instructions
- self-modification ability
- control flow
- typed vs untyped memory
- parsing structure

Important consequences:
- semantic sparsity
- neutrality under mutation
- brittleness vs smoothness
- density of loops, writes, crashes, inert behavior
- ease of representing reusable motifs

### 4.3 Execution semantics
How does time work?

- synchronous vs asynchronous
- deterministic vs stochastic execution
- instruction budget vs run-to-halt
- wraparound vs crash vs halt semantics
- scheduling of active entities

Important consequences:
- temporal sequencing
- resonance artifacts
- finite-time competition between lineages
- pressure toward concise vs sprawling programs

### 4.4 Interaction ontology
How do entities affect one another?

- unary self-update
- binary interaction
- fixed k-ary interaction
- field-mediated coupling
- local read/write
- concatenation
- interleaving
- catalytic transformation

Important consequences:
- what can serve as substrate
- whether heredity is direct or indirect
- whether there is room for mesoscopic composites
- whether interactions expose full internal state or only a narrow interface

### 4.5 Topology and encounter law
Who can meet whom, and how?

- well-mixed global sampling
- nearest-neighbor local interactions
- finite-radius interactions
- graph-based coupling
- diffusion-mediated coupling
- movement, advection, swapping, or static placement

Important consequences:
- ecological structure
- wavefronts vs mean-field behavior
- persistence of local lineages
- possibility of shielding or boundary effects

### 4.6 Resource / conservation model
What costs something, and what is conserved?

- no explicit cost
- execution cost
- copy cost
- memory allocation cost
- conserved or replenished substrate
- diffusing nutrients/signals/monomers

Important consequences:
- whether competition is real
- whether stable organizations can monopolize or channel resources
- whether complexity can inflate freely

### 4.7 Variation model
How do novel states appear?

- point mutation
- insertion/deletion
- duplication
- transposition
- recombination
- execution noise
- environmental noise

Important consequences:
- ruggedness
- neutrality networks
- accessibility of complex behaviors
- error thresholds

### 4.8 Birth, death, and individuality
What counts as an entity, and when does it begin or end?

- one tape = one individual
- one occupied site = one individual
- one spatial cluster = one individual
- lineage-based identity
- death by overwrite, energy depletion, age, inactivity, decay

Important consequences:
- what selection acts on
- whether mesoscopic closure is even definable
- whether hierarchy can emerge

---

## 5. Hidden priors: uniform syntax is not uniform semantics

A central source of confusion is treating syntactic uniformity as neutrality.

This is wrong.

### 5.1 Pushforward prior
If byte strings are sampled uniformly, the meaningful object is not the uniform distribution on bytes. The meaningful object is the induced distribution on behaviors after interpretation and execution.

Formally:

\[
X \xrightarrow{I} P \xrightarrow{E} D \xrightarrow{C} Y
\]

where:
- \(X\): raw syntax / byte strings
- \(I\): interpreter / parsing map
- \(P\): interpreted programs
- \(E\): execution dynamics
- \(D\): trajectories
- \(C\): coarse-graining to behaviors of interest
- \(Y\): behavioral classes

A uniform prior on \(X\) induces a typically very non-uniform prior on \(Y\).

### 5.2 Opcode sparsity
If there are 256 byte values and only \(N\) active opcodes, then uniform byte sampling mostly controls:
- active-op density
- no-op density
- semantic sparsity
- expected active instruction count
- mutational neutrality rate

This is already a strong prior.

### 5.3 Tape length is not neutral
Tape length changes:
- capacity
- execution geometry
- mutational locality
- density of meaningful operations
- discoverability of useful motifs

A long sparse tape is not merely "more of the same" as a short one.

### 5.4 Language defines a semantic geometry
The instruction encoding determines whether nearby programs in syntax are nearby in behavior.

This affects:
- neutrality
- brittleness
- modularity
- accessibility of self-replication or persistence

So the language is not just a notation. It defines a geometry on program space.

---

## 6. Couplings and epistasis between design choices

The effect of one design choice often depends strongly on others.

Examples:
- tape length matters differently under sequential scan than under random access
- locality matters differently under neighbor-write heredity than under split projection
- mutation rate matters differently in brittle vs redundant languages
- opcode sparsity matters differently depending on branch density and write semantics

This is why the rule space feels opaque.

A useful way to think about this is NK-style epistasis at the level of world design:
- each design axis is a coordinate
- the effect of one coordinate depends on the background setting of others
- the meta-landscape over world designs may be rugged, neutral, or modular

This does not mean the system literally is an NK model. It means NK gives useful language for:
- ruggedness
- interaction effects between design axes
- modular decomposition of the search space

---

## 7. Why concatenation may be too thin for hierarchy

A concatenation/execution/split world can allow replication and rich symbolic tricks, but it may still be limited in an important way.

The issue is that the primitive interaction acts directly on symbolic atoms under a fixed interpreter. This can support:
- self-replication
- parasitism
- modular subroutines inside strings

But it may not support genuine intermediate ontological levels analogous to molecules.

Why?

Because a long string containing subprograms is not yet a higher-order object. It is still just one syntactic object with internal structure honored by the interpreter.

For molecule-like higher-order entities, one wants emergent mesoscopic objects that:
- persist over time
- have some effective boundary or interface
- interact through reduced degrees of freedom
- can participate as units in larger organizations

A tape concatenation world may support compositional complexity inside one string, without supporting stable composites that behave as new objects.

---

## 8. What not to do: do not put mesoscopic rules into the substrate

This is the key discipline.

Illegitimate:
- "certain configurations repair each other"
- "bound structures are more stable"
- "clusters have interfaces"
- "molecules interact according to ..."

These are mesoscopic laws smuggled into the microphysics.

Legitimate:
- define only micro-laws
- then check whether mesoscopic properties are possible or emergent under those laws

This leads to the crucial distinction:

### Rules
The substrate dynamics themselves.

### Verification
A separate analysis procedure that checks whether mesoscopic properties are realizable.

This is the right separation.

---

## 9. Verification vs rule injection

One should not encode repair, binding, moleculehood, or interface behavior directly as laws for higher-order objects.

One can, however, verify whether such properties are implementable or emergent.

### 9.1 Existential verification
Can there exist a configuration with a given mesoscopic property?

Examples:
- self-repair
- persistence
- shielding
- reproduction
- catalysis
- compositional interaction

This can be approached by:
- constructive search
- optimization
- bounded search
- theorem proving
- adversarial search

The point is not that these structures arise spontaneously, only that the substrate can support them.

### 9.2 Generative verification
Do such structures arise from broad initial conditions under the native dynamics?

This is the actual "run the universe" question.

### 9.3 Robustness verification
Are such structures stable under perturbation?

This matters because one can construct pathological one-off tricks that are not genuine mesoscopic phenomena.

### 9.4 Closure verification
If mesoscopic objects exist, do their interactions admit an effective coarse-grained description?

This is the real test for molecule-like organization.

---

## 10. A rigorous definition strategy for mesoscopic properties

A mesoscopic property should be defined operationally over trajectories, not inserted into the rules.

Examples:

### Repair
A candidate structure repairs itself if, after a localized perturbation, the future trajectory returns to the same coarse-grained equivalence class within a bounded time.

### Persistence
A structure is persistent if it remains identifiable over long time windows under the native dynamics.

### Boundary / shielding
A structure has a boundary if external perturbations mostly affect a narrow interface rather than immediately randomizing the full internal state.

### Reproduction
A structure reproduces if it gives rise to another member of its coarse-grained equivalence class.

### Catalysis
A structure is catalytic if it systematically changes transformations of others while remaining approximately in its own class.

The important point is that these are **verification predicates**, not substrate rules.

---

## 11. A compact exploration strategy

### Step 1: define a baseline substrate family
Fix:
- representation type
- language family
- execution scheme
- interaction ontology
- topology family
- resource model

### Step 2: identify the manipulable axes
List what can vary inside that family.

### Step 3: classify each axis
For each axis ask:
- does changing it alter ontology or just tune it?
- does it preserve the effective mechanism?
- does it cross phase boundaries?

### Step 4: measure the induced semantic prior
Do not assume "uniform random initialization" is neutral.
Measure:
- inert fraction
- looping fraction
- self-modifying fraction
- copy-like fraction
- local semantic smoothness
- neutrality under mutation

### Step 5: verify existential mesoscopic capabilities
Before expecting spontaneous higher-order structure, check whether the substrate can support:
- persistence
- repair
- reproduction
- catalysis
- shielding
- compositional closure

### Step 6: only then study spontaneous emergence
Once existential support is established, investigate:
- typicality across random seeds
- robustness to perturbation
- hierarchy and composition
- ecological richness

---

## 12. Practical compact distinction to keep using

A concise distinction that seems to survive scrutiny:

### Microscopic specification
The exact formal implementation choices.

### Effective mechanism
The induced constraints on information flow, heredity, interaction bandwidth, resource use, and mutational geometry.

### Phenomenological regime
The observable class of behaviors and phase structure.

And then:

### Rules
What the substrate dynamics are.

### Verification
What higher-order properties are possible or realized under those dynamics.

This prevents two common mistakes:
1. mistaking syntax-level neutrality for semantic neutrality;
2. mistaking mesoscopic verification for mesoscopic lawmaking.

---

## 13. One-sentence summary

The real task is not to search an unconstrained universe of rules, but to characterize how low-level design choices induce semantic priors, effective mechanisms, and phase structure, while keeping mesoscopic properties like repair, persistence, and molecule-like interaction strictly on the verification side rather than smuggling them into the laws themselves.

