//! TEMPO-BP: min-sum BP whose per-variable memory coefficients are steered
//! online by an exact one-step lookahead. See docs/theory.md.

use crate::graph::{CheckMatrix, MessageGraph};
use crate::params::Params;
use crate::peeling::PeelingPlan;
use num_traits::Signed;
use rand::distributions::{Distribution, Uniform};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::sync::Arc;

/// Result of decoding one syndrome.
#[derive(Clone, Debug)]
pub struct DecodeOutput {
    pub decoding: Vec<u8>,
    /// H decoding == syndrome.
    pub valid: bool,
    /// Executed iterations, warm-up included.
    pub iterations: usize,
    pub warmup_iterations: usize,
    pub main_iterations: usize,
    pub gamma_updates: usize,
    /// Sum of prior LLRs over flipped variables; +inf when invalid.
    pub prior_cost: f64,
    /// Final posterior LLRs; eliminated variables are reported as +-inf.
    pub posterior: Vec<f64>,
    /// RESEARCH: largest |R_i| over free variables and executed iterations (inf if non-finite).
    pub max_abs_posterior: f64,
    /// RESEARCH: largest |R_i| over free variables at the last executed iteration.
    pub final_abs_posterior: f64,
    /// RESEARCH: a non-finite belief occurred.
    pub nonfinite: bool,
    /// RESEARCH: controller events with raw target below / above / inside the interval.
    pub ctrl_events: [u64; 3],
    /// RESEARCH: sum of |delta gamma| for the same three classes.
    pub ctrl_dgamma: [f64; 3],
}

/// Shared, immutable problem description.
#[derive(Debug)]
struct Problem {
    h: CheckMatrix,
    graph: MessageGraph,
    plan: PeelingPlan,
    /// Prior LLRs ln((1-p)/p).
    llr: Vec<f64>,
}

/// One decoder instance. Cloning is cheap apart from the per-shot state and
/// gives an independent worker for parallel batches.
#[derive(Clone)]
pub struct TempoDecoder {
    problem: Arc<Problem>,
    params: Params,
    uniform: Uniform<f64>,
    // Per-shot state.
    check_to_var: Vec<f64>,
    var_to_check: Vec<f64>,
    posterior: Vec<f64>,
    gamma: Vec<f64>,
    decision: Vec<u8>,
    fixed_values: Vec<u8>,
    peeled_syndrome: Vec<u8>,
    decoded_syndrome: Vec<u8>,
    memory_active: bool,
    lookahead_cached: bool,
    // Controller-field ablation state (field_mode 2/3).
    field_prev: Vec<f64>,
    field_current: Vec<f64>,
    // Research instrumentation.
    max_abs_r: f64,
    final_abs_r: f64,
    nonfinite: bool,
    ctrl_events: [u64; 3],
    ctrl_dgamma: [f64; 3],
}

/// Bijective 64-bit mixer that gives every shot an independent random stream.
pub fn shot_stream_key(shot: u64) -> u64 {
    let mut x = shot;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

impl TempoDecoder {
    pub fn new(h: CheckMatrix, priors: &[f64], params: Params) -> Result<Self, String> {
        params.validate()?;
        if priors.len() != h.cols {
            return Err("priors must have one entry per column".into());
        }
        let llr: Vec<f64> = priors.iter().map(|&p| ((1.0 - p) / p).ln()).collect();
        if priors.iter().any(|&p| !(p > 0.0 && p < 1.0)) || llr.iter().any(|l| !l.is_finite()) {
            return Err("priors must lie in (0, 1) and give finite LLRs".into());
        }
        let plan = PeelingPlan::new(&h);
        let graph = MessageGraph::new(&h, &plan.fixed);
        let (rows, cols, edges) = (h.rows, h.cols, graph.num_edges());
        Ok(Self {
            // E1: the degenerate interval is exact uniform memory. The dummy
            // sampler is never used in this branch; nondegenerate RNG is unchanged.
            uniform: if params.init_gamma_min == params.init_gamma_max {
                Uniform::new(0.0, 1.0)
            } else {
                Uniform::new(params.init_gamma_min, params.init_gamma_max)
            },
            params,
            check_to_var: vec![0.0; edges],
            var_to_check: vec![0.0; edges],
            posterior: vec![0.0; cols],
            gamma: vec![0.0; cols],
            decision: vec![0; cols],
            fixed_values: vec![0; cols],
            peeled_syndrome: vec![0; rows],
            decoded_syndrome: vec![0; rows],
            memory_active: false,
            lookahead_cached: false,
            field_prev: vec![0.0; cols],
            field_current: vec![0.0; cols],
            max_abs_r: 0.0,
            final_abs_r: 0.0,
            nonfinite: false,
            ctrl_events: [0; 3],
            ctrl_dgamma: [0.0; 3],
            problem: Arc::new(Problem {
                h,
                graph,
                plan,
                llr,
            }),
        })
    }

    pub fn num_checks(&self) -> usize {
        self.problem.h.rows
    }

    pub fn num_variables(&self) -> usize {
        self.problem.h.cols
    }

    pub fn params(&self) -> &Params {
        &self.params
    }

    /// The memory field drawn for `shot` at the start of the main stage.
    pub fn initial_memory(&self, shot: u64) -> Vec<f64> {
        if self.params.init_gamma_min == self.params.init_gamma_max {
            return vec![self.params.init_gamma_min; self.problem.h.cols];
        }
        let mut rng = StdRng::seed_from_u64(self.params.seed ^ shot_stream_key(shot));
        (0..self.problem.h.cols)
            .map(|_| self.uniform.sample(&mut rng))
            .collect()
    }

    /// Decode one syndrome. `shot` selects the random stream of the initial
    /// memory field, so results do not depend on batching or worker order.
    pub fn decode(&mut self, syndrome: &[u8], shot: u64) -> DecodeOutput {
        assert_eq!(syndrome.len(), self.problem.h.rows, "syndrome length");
        let problem = Arc::clone(&self.problem);
        problem.plan.apply(
            &problem.h,
            syndrome,
            &mut self.fixed_values,
            &mut self.peeled_syndrome,
        );
        let total = self.params.total_iter;
        let warmup = self.params.warmup_iter;
        self.restart_messages(true);
        self.memory_active = false;
        self.gamma.fill(0.0);
        self.max_abs_r = 0.0;
        self.final_abs_r = 0.0;
        self.nonfinite = false;
        self.ctrl_events = [0; 3];
        self.ctrl_dgamma = [0.0; 3];

        let mut warmup_iterations = 0;
        if warmup > 0 {
            let (iterations, _) = self.run_stage(syndrome, warmup, false);
            warmup_iterations = iterations;
            if self.syndrome_matches(syndrome) {
                return self.output(syndrome, warmup_iterations, warmup_iterations, 0, 0);
            }
        }

        // Main stage: keep the warm-up posterior (if any), restart the edge
        // messages and draw this shot's memory field in variable order.
        self.gamma = self.initial_memory(shot);
        self.memory_active = true;
        self.field_prev.fill(0.0);
        self.field_current.fill(0.0);
        self.restart_messages(warmup == 0);
        let (main_iterations, gamma_updates) =
            self.run_stage(syndrome, total - warmup, self.params.adapt);
        self.output(
            syndrome,
            warmup_iterations + main_iterations,
            warmup_iterations,
            main_iterations,
            gamma_updates,
        )
    }

    /// Zero the check-to-variable messages and set variable-to-check messages
    /// to the prior; optionally reset the posterior to the prior as well.
    fn restart_messages(&mut self, reset_posterior: bool) {
        let problem = &self.problem;
        self.check_to_var.fill(0.0);
        self.lookahead_cached = false;
        for (e, v) in problem.graph.check_vars.iter().enumerate() {
            self.var_to_check[e] = problem.llr[*v];
        }
        if reset_posterior {
            self.posterior.copy_from_slice(&problem.llr);
        }
    }

    /// Run at most `cap` iterations; returns (iterations, controller updates).
    fn run_stage(&mut self, syndrome: &[u8], cap: usize, adapt: bool) -> (usize, usize) {
        let interval = self.params.update_interval;
        let mut updates = 0;
        for local in 0..cap {
            self.iterate();
            self.track_amplitude();
            if self.syndrome_matches(syndrome) {
                return (local + 1, updates);
            }
            let completed = local + 1;
            if adapt && !self.nonfinite && completed < cap && completed % interval == 0 {
                // field_mode 1 uses the field already in check_to_var (Q^t) and
                // skips the early check pass; iteration t+1 recomputes m^(t+1).
                if self.params.field_mode != 1 {
                    self.check_pass();
                    self.lookahead_cached = true;
                }
                self.update_memory(syndrome);
                updates += 1;
            }
        }
        (cap, updates)
    }

    /// RESEARCH: record the belief amplitude after an iteration.
    fn track_amplitude(&mut self) {
        let fixed = &self.problem.plan.fixed;
        let mut m = 0.0f64;
        let mut finite = true;
        for (v, &r) in self.posterior.iter().enumerate() {
            if fixed[v] {
                continue;
            }
            if !r.is_finite() {
                finite = false;
            } else if r.abs() > m {
                m = r.abs();
            }
        }
        if !finite {
            self.nonfinite = true;
            self.max_abs_r = f64::INFINITY;
            self.final_abs_r = f64::INFINITY;
        } else {
            self.final_abs_r = m;
            if m > self.max_abs_r {
                self.max_abs_r = m;
            }
        }
    }

    fn iterate(&mut self) {
        if self.lookahead_cached {
            self.lookahead_cached = false;
        } else {
            self.check_pass();
        }
        self.variable_pass();
        self.hard_decision();
    }

    /// Normalized min-sum check-node pass.
    fn check_pass(&mut self) {
        let problem = &self.problem;
        let graph = &problem.graph;
        let alpha = self.params.alpha;
        for c in 0..problem.h.rows {
            let (lo, hi) = (graph.check_ptr[c], graph.check_ptr[c + 1]);
            let mut negative = self.peeled_syndrome[c] == 1;
            let mut min = f64::MAX;
            let mut second = f64::MAX;
            let mut argmin = 0usize;
            for e in lo..hi {
                let m = self.var_to_check[e];
                negative ^= Signed::is_negative(&m);
                let mag = Signed::abs(&m);
                if mag <= min {
                    second = min;
                    min = mag;
                    argmin = graph.check_vars[e];
                } else if mag <= second {
                    second = mag;
                }
            }
            for e in lo..hi {
                let m = self.var_to_check[e];
                let excluded = if graph.check_vars[e] != argmin {
                    min
                } else {
                    second
                };
                let mut out = alpha * excluded;
                if negative ^ Signed::is_negative(&m) {
                    out = -out;
                }
                self.check_to_var[graph.check_to_var_edge[e]] = out;
            }
        }
    }

    /// Variable-node pass with the memory prior (1-g) L + g R_prev.
    fn variable_pass(&mut self) {
        let problem = &self.problem;
        let graph = &problem.graph;
        for v in 0..problem.h.cols {
            if problem.plan.fixed[v] {
                self.posterior[v] = 0.0;
                continue;
            }
            let llr = problem.llr[v];
            let mut sum = if self.memory_active {
                let g = self.gamma[v];
                llr * (1.0 - g) + self.posterior[v] * g
            } else {
                llr
            };
            let (lo, hi) = (graph.var_ptr[v], graph.var_ptr[v + 1]);
            // Extrinsic messages from a prefix sum (forward) plus a suffix sum
            // (backward); no subtraction of the incoming message.
            for e in lo..hi {
                self.var_to_check[graph.var_to_check_edge[e]] = sum;
                sum += self.check_to_var[e];
            }
            self.posterior[v] = sum;
            let mut suffix = 0.0;
            for e in (lo..hi).rev() {
                self.var_to_check[graph.var_to_check_edge[e]] += suffix;
                suffix += self.check_to_var[e];
            }
        }
        // Field-ablation bookkeeping. check_to_var still holds m^(t) here.
        // Mode 2 keeps Q^(t-1) in field_prev; mode 3 stores Q^(t) explicitly.
        let mode = self.params.field_mode;
        if mode == 2 || mode == 3 {
            if mode == 2 {
                self.field_prev.copy_from_slice(&self.field_current);
            }
            for v in 0..problem.h.cols {
                if problem.plan.fixed[v] {
                    self.field_current[v] = 0.0;
                    continue;
                }
                let (lo, hi) = (graph.var_ptr[v], graph.var_ptr[v + 1]);
                let mut field = 0.0;
                for e in lo..hi {
                    field += self.check_to_var[e];
                }
                self.field_current[v] = field;
            }
        }
    }

    fn hard_decision(&mut self) {
        let fixed = &self.problem.plan.fixed;
        for v in 0..self.decision.len() {
            self.decision[v] = if fixed[v] {
                self.fixed_values[v]
            } else {
                u8::from(self.posterior[v] <= 0.0)
            };
        }
    }

    fn syndrome_matches(&mut self, syndrome: &[u8]) -> bool {
        self.problem
            .h
            .syndrome_into(&self.decision, &mut self.decoded_syndrome);
        self.decoded_syndrome == syndrome
    }

    /// Controller update. Requires the next check field in `check_to_var` and
    /// the current decoded syndrome in `decoded_syndrome`.
    fn update_memory(&mut self, syndrome: &[u8]) {
        let problem = &self.problem;
        let graph = &problem.graph;
        let p = &self.params;
        let mut next = self.gamma.clone();
        let mut saw_nonfinite = false;
        let mut stats_events = [0u64; 3];
        let mut stats_dgamma = [0.0f64; 3];
        for v in 0..problem.h.cols {
            if problem.plan.fixed[v] {
                continue;
            }
            let llr = problem.llr[v];
            let posterior = self.posterior[v];
            let gamma = self.gamma[v];
            // RESEARCH: the production core asserts here; ablation arms may diverge, so
            // record the event and leave this variable's memory unchanged instead.
            if !(posterior.is_finite() && gamma.is_finite()) {
                saw_nonfinite = true;
                continue;
            }
            let (lo, hi) = (graph.var_ptr[v], graph.var_ptr[v + 1]);
            let mut field = 0.0;
            let mut unsatisfied = 0usize;
            for e in lo..hi {
                // field_mode 0: Q^(t+1) from the early check pass;
                // field_mode 1: Q^(t), because that check pass was skipped;
                // field_mode 2: Q^(t-1), stored by variable_pass;
                // field_mode 3: Q^(t), stored before the early check pass.
                match self.params.field_mode {
                    2 => field = self.field_prev[v],
                    3 => field = self.field_current[v],
                    _ => field += self.check_to_var[e],
                }
                let c = graph.var_checks[e];
                unsatisfied += usize::from(syndrome[c] ^ self.decoded_syndrome[c]);
            }
            if !field.is_finite() {
                saw_nonfinite = true;
                continue;
            }

            let confidence = (posterior.abs() / p.confidence_temperature).tanh();
            let degree = hi - lo;
            let density = if degree == 0 {
                0.0
            } else {
                unsatisfied as f64 / degree as f64
            };
            let gate = (1.0 - p.beta) + p.beta * density;
            let kappa = if p.control_mode == 2 {
                (p.kappa0 * (1.0 - p.beta)).clamp(0.0, 1.0)
            } else {
                (p.kappa0 * confidence * gate).clamp(0.0, 1.0)
            };
            if kappa == 0.0 {
                continue;
            }
            let slope = posterior - llr;
            let target = -p.zeta * (posterior / p.target_temperature).tanh();
            let raw = if slope.abs() < p.denominator_eps {
                gamma
            } else {
                (target - llr - field) / slope
            };
            if !raw.is_finite() {
                saw_nonfinite = true;
                continue;
            }
            let guarded = slope.abs() < p.denominator_eps;
            let projected = if guarded {
                raw.clamp(p.gamma_min, p.gamma_max)
            } else {
                match p.control_mode {
                    1 | 2 => p.gamma_min,
                    3 => p.gamma_max,
                    _ => raw.clamp(p.gamma_min, p.gamma_max),
                }
            };
            next[v] = ((1.0 - kappa) * gamma + kappa * projected).clamp(p.gamma_min, p.gamma_max);
            if !guarded {
                let class = if raw < p.gamma_min {
                    0
                } else if raw > p.gamma_max {
                    1
                } else {
                    2
                };
                stats_events[class] += 1;
                stats_dgamma[class] += (next[v] - gamma).abs();
            }
        }
        self.gamma = next;
        if saw_nonfinite {
            self.nonfinite = true;
            self.max_abs_r = f64::INFINITY;
        }
        for k in 0..3 {
            self.ctrl_events[k] += stats_events[k];
            self.ctrl_dgamma[k] += stats_dgamma[k];
        }
    }

    fn output(
        &mut self,
        syndrome: &[u8],
        iterations: usize,
        warmup_iterations: usize,
        main_iterations: usize,
        gamma_updates: usize,
    ) -> DecodeOutput {
        let valid = self.syndrome_matches(syndrome);
        let problem = &self.problem;
        let prior_cost = if valid {
            let mut cost = 0.0;
            for (v, &bit) in self.decision.iter().enumerate() {
                if bit == 1 {
                    cost += problem.llr[v];
                }
            }
            cost
        } else {
            f64::INFINITY
        };
        let posterior = (0..problem.h.cols)
            .map(|v| match (problem.plan.fixed[v], self.fixed_values[v]) {
                (true, 0) => f64::INFINITY,
                (true, _) => f64::NEG_INFINITY,
                (false, _) => self.posterior[v],
            })
            .collect();
        DecodeOutput {
            decoding: self.decision.clone(),
            valid,
            iterations,
            warmup_iterations,
            main_iterations,
            gamma_updates,
            prior_cost,
            posterior,
            max_abs_posterior: self.max_abs_r,
            final_abs_posterior: self.final_abs_r,
            nonfinite: self.nonfinite,
            ctrl_events: self.ctrl_events,
            ctrl_dgamma: self.ctrl_dgamma,
        }
    }
}
