# TEMPO-BP: theory notes

TEMPO-BP (TEmpered Memory via Predictive Online control) is a single-trajectory belief-propagation decoder for quantum LDPC codes under circuit-level noise. It adds an online controller to memory min-sum BP: every $K$ iterations it computes the next iteration's check-to-variable messages in advance, which makes the next posterior of every variable an exact affine function of that variable's memory strength $\gamma_i$, and it retunes each $\gamma_i$ individually.

These notes describe exactly the algorithm used for the paper's experiments (the frozen core; see [reproduce/README.md](../reproduce/README.md)). Every equation corresponds to the implementation; implementation details that affect numerical results are stated separately.

---

## 1. Problem and notation

### 1.1 Decoding problem

After the circuit-level noise model is expanded into a detector error model (DEM), decoding is the following problem.

- Check matrix $H\in\mathbb F_2^{M\times N}$: rows are detectors ($M$), columns are independent error mechanisms ($N$).
- Observable matrix $O\in\mathbb F_2^{K_L\times N}$: each row is a logical observable.
- Priors $p_i\in(0,1)$: the probability of error mechanism $i$.
- A shot produces a syndrome $s\in\mathbb F_2^M$; the decoder returns an estimate $\hat e\in\mathbb F_2^N$.

Outcomes:

| Outcome | Definition |
|---|---|
| converged | $H\hat e=s$ |
| non-converged | $H\hat e\ne s$ |
| logical error | converged, but $O\hat e\ne Oe$ |
| logical failure | non-converged, or a logical error |

The logical error rate reported in the paper is the rate of logical failures, i.e. non-converged shots count as failures. Where convergence is discussed, failures are split into non-converged shots and logical errors after convergence.

### 1.2 Notation

| Symbol | Meaning |
|---|---|
| $\mathcal N(a)$ | variables adjacent to check $a$ |
| $\mathcal M(i)$ | checks adjacent to variable $i$; $d_i=\lvert\mathcal M(i)\rvert$ |
| $L_i=\ln\frac{1-p_i}{p_i}$ | prior log-likelihood ratio (LLR); positive means "no error is more likely" |
| $\mu_{i\to a}^{(t)}$ | variable-to-check message at iteration $t$ |
| $m_{a\to i}^{(t)}$ | check-to-variable message at iteration $t$ |
| $Q_i^{(t)}=\sum_{a\in\mathcal M(i)}m_{a\to i}^{(t)}$ | sum of incoming check-to-variable messages |
| $R_i^{(t)}$ | posterior LLR at iteration $t$ |
| $\gamma_i^{(t)}$ | memory strength used at iteration $t$ |
| $\Lambda_i^{(t)}$ | memory-weighted prior at iteration $t$ |
| $\hat e^{(t)}$ | hard decision at iteration $t$ |
| $r^{(t)}=s\oplus H\hat e^{(t)}$ | unsatisfied checks after iteration $t$ |
| $\rho_i^{(t)}$ | fraction of the checks adjacent to variable $i$ that are unsatisfied |
| $\alpha$ | min-sum normalization factor (1 in all experiments) |
| $T$ | maximum number of iterations |
| $P$ | optional memoryless BP warm start (0 for the single-trajectory configurations; 80 for one member of the BB72 ensemble) |
| $K$ | controller update interval |
| $\Gamma=[\gamma_{\min},\gamma_{\max}]$ | admissible range of memory strengths |
| $[\gamma_{\rm init}^-,\gamma_{\rm init}^+)$ | sampling interval of the initial memory strengths, contained in $\Gamma$ |
| $\kappa_0,\ T_{\rm conf},\ \beta,\ \zeta,\ T_{\rm tgt},\ \epsilon$ | controller parameters (§3) |

---

## 2. Memory min-sum BP

### 2.1 One iteration

TEMPO-BP and the memory-BP baselines share one iteration. Iteration $t=1,2,\dots$ consists of three steps.

**Check-node update** (normalized min-sum):

$$
m_{a\to i}^{(t)}=(-1)^{s_a}\,\alpha
\prod_{j\in\mathcal N(a)\setminus i}\operatorname{sgn}\mu_{j\to a}^{(t-1)}
\cdot\min_{j\in\mathcal N(a)\setminus i}\bigl\lvert\mu_{j\to a}^{(t-1)}\bigr\rvert .
$$

**Memory-weighted prior** (as in Mem-BP):

$$
\Lambda_i^{(t)}=(1-\gamma_i^{(t)})\,L_i+\gamma_i^{(t)}\,R_i^{(t-1)} .
$$

With $\gamma_i=0$ this is ordinary BP ($\Lambda_i=L_i$). With $\gamma_i>0$ the previous posterior is mixed into the prior with weight $\gamma_i$ (inertia); with $\gamma_i<0$ the prior is pushed away from the previous posterior.

**Variable-node update and hard decision**:

$$
R_i^{(t)}=\Lambda_i^{(t)}+Q_i^{(t)},\qquad
\mu_{i\to a}^{(t)}=R_i^{(t)}-m_{a\to i}^{(t)},\qquad
\hat e_i^{(t)}=\mathbb 1\bigl[R_i^{(t)}\le 0\bigr].
$$

If $H\hat e^{(t)}=s$, decoding stops and returns $\hat e^{(t)}$.

### 2.2 Initial state

Each shot starts from $m^{(0)}=0$, $\mu_{i\to a}^{(0)}=L_i$ and $R_i^{(0)}=L_i$. Without a warm start ($P=0$) the first memory-weighted prior is therefore $\Lambda_i^{(1)}=L_i$ regardless of $\gamma$ (up to rounding). With a warm start, $R^{(0)}$ of the main stage is the posterior at the end of the warm start (§3.3).

### 2.3 Special cases

The decoders differ only in how $\gamma$ is set:

| Decoder | $\gamma_i^{(t)}$ |
|---|---|
| BP (min-sum) | $0$ |
| Mem-BP | a constant $\gamma_0$, the same for all variables and iterations |
| DMem-BP | drawn once per shot and variable, $\gamma_i\sim\mathcal U[\gamma_{\rm init}^-,\gamma_{\rm init}^+)$, then fixed |
| TEMPO-BP | initialized as in DMem-BP, then updated online by the controller (§3) |

---

## 3. The TEMPO-BP controller

### 3.1 Intuition

DMem-BP uses a random, fixed memory field to break the symmetry that makes all variables of Mem-BP oscillate together. The field is blind, however: it does not know which variables are stuck or in which direction they should move.

The controller answers three questions, one per component.

1. **Where to act.** Near the unsatisfied checks. The larger the fraction $\rho_i$ of unsatisfied checks around variable $i$, the more likely it belongs to the local structure that traps BP.
2. **How to set $\gamma_i$.** The next check-to-variable messages $m^{(t+1)}$ depend only on the current variable-to-check messages and can be computed in advance. Once they are known, the next posterior is an affine function of $\gamma_i$ (Proposition 1), so the $\gamma_i$ that places the next posterior at a chosen target can be solved for in closed form.
3. **Which target, and how far to move.** The target posterior $U_i$ has the **opposite sign** of the current belief and a **small magnitude**: it moves the variable just across the decision boundary, which gives a trapped configuration a direction to escape. The step is damped by confidence: variables that are confident and adjacent to unsatisfied checks move most; ambiguous variables move little.

TEMPO-BP is thus a single trajectory: no restarts, no parallel search and no candidate selection. It only adjusts the memory of each variable along one BP trajectory, guided by the location of the unsatisfied checks and an exact one-step prediction.

### 3.2 Controller update

The update runs after iteration $t$ if all of the following hold:

- iteration $t$ did not converge;
- at least one more iteration is allowed;
- $t$ is a multiple of $K$ ($t$ counts main-stage iterations only; warm-start iterations are not counted).

**Step 1: one-step look-ahead.** From the current messages $\mu^{(t)}$, compute the next check-to-variable messages $m^{(t+1)}$ and keep them for iteration $t+1$, which then skips its own check-node update. This gives

$$
Q_i^{(t+1)}=\sum_{a\in\mathcal M(i)}m_{a\to i}^{(t+1)} .
$$

**Step 2: unsatisfied checks and step size.**

$$
\rho_i^{(t)}=\frac1{d_i}\sum_{a\in\mathcal M(i)}r_a^{(t)}\quad(\rho_i^{(t)}=0\text{ if }d_i=0),
$$

$$
c_i^{(t)}=\tanh\!\frac{\lvert R_i^{(t)}\rvert}{T_{\rm conf}},\qquad
g_i^{(t)}=(1-\beta)+\beta\,\rho_i^{(t)},\qquad
\kappa_i^{(t)}=\operatorname{clip}_{[0,1]}\!\bigl(\kappa_0\,c_i^{(t)}\,g_i^{(t)}\bigr).
$$

If $\kappa_i^{(t)}=0$, $\gamma_i$ is unchanged. With $\beta=1$, variables whose adjacent checks are all satisfied are never updated; with $\beta<1$ they are updated with the small step $\kappa_0c_i(1-\beta)$. Both configurations selected for the paper have $\beta<1$.

**Step 3: target posterior and closed-form memory strength.** With $D_i^{(t)}=R_i^{(t)}-L_i$, the target is

$$
U_i^{(t)}=-\zeta\,\tanh\!\frac{R_i^{(t)}}{T_{\rm tgt}} ,
$$

which has the opposite sign of $R_i^{(t)}$ ($U_i^{(t)}=0$ if $R_i^{(t)}=0$) and magnitude at most $\zeta$ (strictly less in exact arithmetic; in floating point $\tanh$ saturates for large $\lvert R_i\rvert/T_{\rm tgt}$). The unconstrained solution is

$$
\gamma_i^{\star}=
\begin{cases}
\gamma_i^{(t)}, & \lvert D_i^{(t)}\rvert<\epsilon,\\[4pt]
\dfrac{U_i^{(t)}-L_i-Q_i^{(t+1)}}{D_i^{(t)}}, & \text{otherwise}.
\end{cases}
$$

**Step 4: projection and damping**, in this order:

$$
\bar\gamma_i=\Pi_\Gamma(\gamma_i^\star),\qquad
\gamma_i^{(t+1)}=\Pi_\Gamma\!\Bigl((1-\kappa_i^{(t)})\,\gamma_i^{(t)}+\kappa_i^{(t)}\,\bar\gamma_i\Bigr),
$$

with $\Pi_\Gamma(x)=\min(\max(x,\gamma_{\min}),\gamma_{\max})$. All variables are updated independently from the state after iteration $t$.

In iterations where no update runs ($t$ not a multiple of $K$), $\gamma$ is unchanged and the next iteration computes its own check-node update.

### 3.3 Procedure for one shot

```text
Input: H, s, L; parameters θ = (T, P, K, α, Γ, initial interval, κ0, T_conf, β, ζ, T_tgt, ε); seed; global shot index j

1  derive the random stream of shot j (§4.3)
2  peel weight-one checks (§4.1): fixed variables and the reduced syndrome
3  initialize m ← 0, μ ← L, R ← L, γ ← 0
4  if P > 0 (optional warm start):
       run at most P iterations of BP with γ ≡ 0; return as soon as one converges
       otherwise keep the final posterior R and reset m ← 0, μ ← L
5  draw γ_i ~ U[γ_init⁻, γ_init⁺) for i = 0, …, N−1, in variable order
   if P = 0, also set R ← L
6  for t = 1, …, T − P:
       use the stored check-to-variable messages if present, otherwise compute m from μ
       compute Λ, R, μ, ê and the unsatisfied checks r
       if r = 0: return ê (converged)
       if t < T − P and t mod K = 0:
           look-ahead: compute and store m^(t+1); form Q^(t+1)
           apply steps 2–4 of §3.2 to every free variable
7  return the last ê (non-converged)
```

The reported number of iterations is the number of warm-start iterations plus main-stage iterations actually executed.

---

## 4. Implementation details that affect numerical results

These details do not change the mathematics of the algorithm but determine whether outputs can be reproduced bit for bit; they belong in the methods section of the paper.

### 4.1 Peeling of weight-one checks

A check adjacent to a single free variable determines that variable. These checks are resolved by peeling: the elimination order depends only on the topology of $H$ and is fixed at construction; for each shot the fixed values and the reduced syndrome are computed from $s$.

- Messages are passed only on the free variables and their edges; the factor $(-1)^{s_a}$ in the check-node update uses the reduced syndrome.
- Fixed variables are not updated by the controller; their $\gamma$ keeps its initial value.
- In the output, fixed variables take their determined values and their reported posterior is $\pm\infty$ (an output marker only; it never enters the arithmetic).
- Convergence $H\hat e=s$ and the solution weight are always evaluated in the original coordinates. A contradictory check (no free variable left but a nonzero reduced syndrome bit) therefore never yields a converged shot.

### 4.2 Order of operations

Floating-point results depend on the order of summation. The implementation:

- processes checks in row order and, within a row, variables in increasing column order; the minimum and second minimum use "less than or equal", so on ties the position of the minimum is the last one encountered;
- computes the memory-weighted prior as $L_i(1-\gamma_i)+R_i\gamma_i$ and the posterior by adding the check-to-variable messages in increasing check order;
- forms the extrinsic messages $\mu_{i\to a}$ from prefix and suffix sums rather than by subtracting $m_{a\to i}$ from $R_i$.

In exact arithmetic these forms are equivalent and Proposition 1 holds exactly; in floating point the two sides differ only by rounding.

### 4.3 Reproducible random initialization

Every shot uses its own random stream,

$$
\mathrm{seed}_j=\mathrm{seed}\oplus h(j),
$$

where $j$ is the zero-based global shot index and $h$ is a bijective 64-bit mixing function (xor-shift by 33, multiply by `0xff51afd7ed558ccd`, xor-shift by 33, multiply by `0xc4ceb9fe1a85ec53`, xor-shift by 33). The generator is `StdRng` (ChaCha12) from the Rust `rand` 0.8 crate with `rand::distributions::Uniform`.

The $\gamma_i$ are drawn in variable order, fixed variables included. The output therefore depends only on $(H,p,s,\theta,\mathrm{seed},j)$, not on batching, the number of workers or the execution order.

### 4.4 Output

| Field | Meaning |
|---|---|
| hard decision $\hat e$ | the first hard decision that satisfies the syndrome if converged; otherwise the last one |
| converged | $H\hat e=s$ |
| iterations | iterations actually executed, warm start included; at most $T$ |
| solution weight (`prior_cost` in the API) | $\sum_{i:\hat e_i=1}L_i$ if converged, $+\infty$ otherwise |

The solution weight is the log-likelihood weight of the correction: the smaller it is, the more likely the correction under the noise model. Ensemble selection (§6) uses only this quantity.

---

## 5. Properties

Throughout, $i$ is a free variable and statements are in exact arithmetic.

### Proposition 1 (exact one-step response)

If the controller updated $\gamma$ after iteration $t$, then

$$
R_i^{(t+1)}=L_i+Q_i^{(t+1)}+\gamma_i^{(t+1)}\,D_i^{(t)} .
$$

*Proof.* Iteration $t+1$ uses the stored check-to-variable messages, so its message sum is exactly the $Q_i^{(t+1)}$ computed in the look-ahead. Its memory-weighted prior is $\Lambda_i^{(t+1)}=(1-\gamma_i^{(t+1)})L_i+\gamma_i^{(t+1)}R_i^{(t)}=L_i+\gamma_i^{(t+1)}D_i^{(t)}$. Adding the two gives the claim. $\square$

The controller's prediction is therefore not an extrapolation or approximation: given the next check-to-variable messages, the next posterior is an exact affine function of $\gamma_i$ with slope $D_i^{(t)}$.

### Proposition 2 (the closed-form target is the projected optimum)

If $\lvert D_i^{(t)}\rvert\ge\epsilon$, then $\bar\gamma_i=\Pi_\Gamma(\gamma_i^\star)$ is the unique solution of

$$
\min_{\gamma\in\Gamma}\ \Bigl(L_i+Q_i^{(t+1)}+\gamma D_i^{(t)}-U_i^{(t)}\Bigr)^2 .
$$

*Proof.* The objective is a strictly convex quadratic in $\gamma$ whose unconstrained minimizer makes the residual zero, i.e. $\gamma=\gamma_i^\star$. The minimizer of a strictly convex function of one variable over a closed interval is the projection of the unconstrained minimizer onto the interval. $\square$

**Corollary.** If $\kappa_i^{(t)}=1$ and $\gamma_i^\star\in\Gamma$, then $R_i^{(t+1)}=U_i^{(t)}$: the next posterior lands exactly on the target, with the opposite sign of $R_i^{(t)}$ and magnitude at most $\zeta$. With the paper's parameters $\kappa_0<1$ and $c_i<1$, so $\kappa_i<1$ and this limiting case does not occur; it only shows the direction of the update. In general $\gamma_i^{(t+1)}$ is a convex combination of the current value and the projected optimum (projected once more), and $\kappa_i^{(t)}$ sets how far it moves.

### Proposition 3 (the look-ahead adds no check-node updates)

For any update interval $K\ge1$, if the main stage executes $\tau$ iterations, it performs exactly $\tau$ check-node updates.

*Proof.* The messages $m^{(t+1)}$ computed after an update iteration are stored and used by iteration $t+1$ without recomputation; after other iterations no look-ahead is made and iteration $t+1$ computes its own; no look-ahead is made after a converged or final iteration. Each executed iteration therefore accounts for exactly one check-node update. $\square$

The look-ahead only moves the check-node update of iteration $t+1$ to the end of iteration $t$, where the controller can use it.

### Proposition 4 (complexity and parallelism)

Let $\lvert E\rvert$ be the number of edges of the Tanner graph.

- Each check-node update and each variable-node update costs $O(\lvert E\rvert)$.
- A controller update needs no extra syndrome computation, because $H\hat e$ is already computed for the convergence test. The extra work is $O(\lvert E\rvert)$ to accumulate $\rho_i$ and $Q_i$ along the edges and $O(1)$ scalar operations per variable, $O(N)$ in total.
- The total work is $O\bigl(T(\lvert E\rvert+N+M)\bigr)$ and the memory is $O(\lvert E\rvert+N+M)$.

All check-node updates within an iteration are independent, as are all variable-node updates and, once $r$ and $Q^{(t+1)}$ are available, all memory-strength updates. The controller uses only $\tanh$, clipping and one scalar division, which can be implemented with lookup tables or fixed-point arithmetic. For codes of bounded degree, fully parallel hardware needs only a constant number of additional local operations per iteration, so the latency is governed by the number of iterations. A latency estimate calibrated on an FPGA implementation of Relay-BP is given separately in [Supplementary Note 5](../manuscript/si/note5_hardware.tex).

### Proposition 5 (relation to DMem-BP)

If no controller update is executed in the main stage (for example when $K\ge T-P$), then for the same $\Gamma$, initial interval, seed and shot index, TEMPO-BP and DMem-BP follow the same trajectory iteration by iteration.

*Proof.* Both draw the same initial memory field from the same stream; without updates $\gamma$ keeps its initial value, and the iterations are identical. $\square$

The implementation has a unit test comparing the two bit for bit. The TEMPO-static ablation in the paper (controller switched off, memory field kept at its initial value; recorded as `SGAM-off` in the original runs) is DMem-BP in exactly this sense: it uses the initial interval of the selected TEMPO-BP configuration, so it differs from TEMPO-BP only by the online updates.

### Proposition 6 (locality)

If $\beta=1$ and all checks adjacent to variable $i$ are satisfied after iteration $t$, then $\kappa_i^{(t)}=0$ and $\gamma_i$ is unchanged. The controller then acts only on the first neighbourhood of the unsatisfied checks.

---

## 6. Small ensembles

### 6.1 Definition

An ensemble consists of $S$ TEMPO-BP members with different parameters $\theta^{(1)},\dots,\theta^{(S)}$ (a fixed, ordered list). Members may differ not only in the controller parameters but also in the update interval $K$ and the warm start $P$: the 10 members for BB72 use $K\in\{1,4,8,16,80\}$ and one of them (M09) has $P=80$; the 15 members for BB144 use $K\in\{4,8\}$ and $P=0$. For a total iteration budget $B$, each member is limited to $\lfloor B/S\rfloor$ iterations. In the paper BB72 uses $S=10$ with 1,808 iterations per member, and BB144 and the three transfer codes use $S=15$ with 1,205 iterations per member, matching the 18,080-iteration budget of Relay-BP-5.

All members decode the same syndrome independently, and the output is selected by **minimum weight**:

- among the converged outputs, take the one with the smallest solution weight;
- on ties, take the member that comes first in the list;
- if no member converged, return the output of the first member (non-converged).

### 6.2 Latency

Members are assumed to run in parallel, each on its own decoder. The latency of the ensemble, in iterations, is

$$\tau_{\rm ens}=\max_k \tau_k ,$$

where $\tau_k$ is the number of iterations executed by member $k$ (its limit if it does not converge). It is bounded by the per-member limit $\lfloor B/S\rfloor$, which is a hard bound on the worst-case latency. All ensemble latencies in this repository are reported in this ideal-parallel sense.

### 6.3 Intuition

A single trajectory addresses convergence: it decodes shots on which BP would otherwise be trapped. Convergence does not guarantee the correct logical class, however, and at higher noise late-converging solutions are more often logical errors. Members with different parameters find different converged solutions for the same syndrome; the one with the smallest weight is the most likely error under the noise model. The ensemble therefore addresses correctness after convergence.

---

## 7. Parameters

### 7.1 Configurations used in the paper

| Parameter | BB72 | BB144 (also used for transfer) |
|---|---|---|
| $P$ | 0 | 0 |
| $K$ | 8 | 4 |
| $\alpha$ | 1 | 1 |
| $\Gamma$ | $[-0.1483695,\ 0.5276363]$ | $[-0.0835769,\ 0.8615232]$ |
| initial interval | $[-0.0260065,\ 0.1553204)$ | $[0.2441783,\ 0.3512686)$ |
| $\kappa_0$ | 0.1558472 | 0.6481764 |
| $T_{\rm conf}$ | 2.0960607 | 2.9445846 |
| $\beta$ | 0.9406111 | 0.8013811 |
| $\zeta$ | 0.0864009 | 0.0428231 |
| $T_{\rm tgt}$ | 3.2160564 | 2.1141892 |
| $\epsilon$ | $10^{-4}$ | $10^{-4}$ |
| $T$ (single-trajectory experiments) | 10000 | 10000 |

Values are rounded to 7 significant digits; full precision is in [python/tempo_bp/profiles/](../python/tempo_bp/profiles/), together with the ensemble members. Both configurations were selected on separate tuning samples of the BB codes at $p=0.4\%$ and then frozen; they are applied to LP20, Kasai and Coset-128 without retuning.

### 7.2 Defaults

Unspecified parameters default to $\Gamma=[-0.2963687,\ 1.0723607]$, initial interval $[-0.2262843,\ 0.6216021)$, $\kappa_0=0.3889159$, $T_{\rm conf}=4.3364137$, $\beta=1$, $\zeta=0.02$, $T_{\rm tgt}=2.7000130$, $\epsilon=10^{-4}$ and $K=1$. The initial interval is the one used for Relay-BP in IBM's public bivariate bicycle benchmark (the `BivariateBicycleCodeAnalysis` example of the Relay-BP repository); it is not the default of the Relay-BP code, which is $[-0.24,0.66)$. DMem-BP, DMem-warm and Relay-BP-5 in the paper all set this interval explicitly.

---

## 8. Baselines in the same notation

The baselines of the paper, for consistent use in the methods section. Their implementations are in [reproduce/](../reproduce/) and are not part of the TEMPO-BP package.

| Decoder | Definition | Iteration limit |
|---|---|---|
| BP | min-sum with $\gamma\equiv0$ | 10000 |
| Mem-BP | $\gamma\equiv\gamma_0=0.15$ | 10000 |
| DMem-BP | §2.3 with the public Relay-BP interval | 10000 |
| DMem-warm | 80 iterations of Mem-BP ($\gamma_0=0.15$); if not converged, reset the messages, keep the posterior and run one DMem-BP leg. Equivalent to Relay-BP with a single leg and no restarts. If neither stage converges, the output of the Mem-BP stage is returned (the Relay-BP fallback rule) | 80 + 9920 |
| TEMPO-static | DMem-BP with the initial interval of the selected TEMPO-BP configuration, controller switched off (Proposition 5) | 10000 |
| Relay-BP-5 | 80 iterations of Mem-BP, then at most 300 legs of 60 iterations; each leg resets the messages, keeps the previous leg's posterior and draws a new memory field. Stops after 5 converged solutions and returns the one of minimum weight (ties keep the earlier one). A converged Mem-BP stage counts towards the 5 solutions; if nothing converges, the output of the Mem-BP stage is returned | 80 + 300×60 = 18080 |
| BP+OSD+CS-10 | 80 iterations of min-sum BP followed by OSD-CS post-processing of order 10 (`ldpc` package), as in IBM's public benchmark; the Relay-BP paper uses 10,000 BP iterations | BB single-trajectory part only |

**Cost of BP+OSD+CS-10 on the transfer codes.** BP+OSD+CS-10 is not run on LP20, Kasai or Coset-128. Before the transfer experiments, a pre-declared 20-shot timing test was run on LP20 (circuit-level X memory, p = 0.175%, 20 rounds), with the configuration above, a single worker, one thread and one pinned CPU core (AMD Ryzen Threadripper PRO 9995WX). The mean decode time was 289.28 s per shot (median 245.94 s, range 0.61–804.02 s), excluding circuit and DEM preparation and decoder construction. On that basis the baseline was not extended. This measures cost only: it does not imply that BP+OSD+CS-10 is less accurate there, and it was not measured on Kasai, Coset-128 or other p. For comparison, on BB at p = 0.4% the mean is 2.1 ms (BB72) and 62 ms (BB144) per shot (`data/bb/timing.csv`). The record is in `reproduce/runners/lp20_kasai/docs/experiments/plans/sgam_kasai_lp20_circuit_xmemory_no_bposd_20261104_v2.json` (field `bposd_cost_evidence`); the per-shot blocks are in the LP20 raw archive under `results/sgam-qldpc-circuit-xmemory-pilot-20261103-v1/cost-lp20-00-p001750000/blocks/accuracy-BP_OSD-*`.

### Naming

DMem-BP, TEMPO-static, DMem-warm and Relay-BP-$S$ are all DMem-type decoders: each memory field is drawn once and not adapted within a leg. They differ in three switches: whether there is an 80-iteration Mem-BP stage, which interval the memory field is drawn from, and whether a failed leg is followed by a restart. The names are arranged so that neighbouring decoders differ in one switch:

```text
DMem-BP ──TEMPO initial interval──▶ TEMPO-static ──controller on──▶ TEMPO-BP
   │
   └─80-iteration Mem-BP stage──▶ DMem-warm ──restart failed legs──▶ Relay-BP-1 ──collect 5 solutions──▶ Relay-BP-5
```

Relay-BP-$S$ follows the notation of the Relay-BP paper, where $S$ is the number of converged solutions collected before stopping. The primary comparison uses Relay-BP-5; the Relay-BP-1 supplement is supplied under `data/bb/relay1-*.csv`. The names Relay-BP-5, Relay-BP-1 and BP+OSD+CS-10 follow the Relay-BP paper. In the text DMem-warm should not be called "single-leg Relay-BP", to avoid confusion with Relay-BP-1; the equivalence is stated once in the methods.
