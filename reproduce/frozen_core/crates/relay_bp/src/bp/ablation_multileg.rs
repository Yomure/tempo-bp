//! Controlled multi-leg generator for the BB ablation protocol.
//! Each leg receives an explicit gamma field from the original indexed RNG;
//! parameter selection and prepass randomness have independent streams.
use super::min_sum::{AdaptiveGammaConfig, MinSumBPDecoder, MinSumDecoderConfig};
use crate::decoder::{Bit, DecodeResult, Decoder, SparseBitMatrix};
use ndarray::{Array1, ArrayView1};
use rand::{
    distributions::{Distribution, Uniform},
    rngs::StdRng,
    SeedableRng,
};
use std::{collections::HashSet, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prepass {
    Bp,
    Mem,
    Sgam,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OuterStop {
    All,
    Nconv,
    Nunique,
}

#[derive(Clone, Debug)]
pub struct MultilegConfig {
    pub pre_iter: usize,
    pub num_sets: usize,
    pub set_max_iter: usize,
    pub prepass: Prepass,
    pub adaptive: bool,
    pub root_restart: bool,
    pub stopping: OuterStop,
    pub stop_count: usize,
    pub alpha: f64,
    pub gamma0: f64,
    pub seed: u64,
    pub theta_seed: u64,
    pub theta: AdaptiveGammaConfig,
    pub prepass_theta: AdaptiveGammaConfig,
    pub leg_theta_pool: Vec<AdaptiveGammaConfig>,
}

pub fn validate_theta(a: &AdaptiveGammaConfig) -> Result<(), String> {
    if !(a.enabled
        && a.pre_iter == 0
        && a.gamma_min.is_finite()
        && a.gamma_max.is_finite()
        && a.gamma_min <= a.gamma_max
        && a.initial_gamma_min.is_finite()
        && a.initial_gamma_max.is_finite()
        && a.gamma_min <= a.initial_gamma_min
        && a.initial_gamma_min < a.initial_gamma_max
        && a.initial_gamma_max <= a.gamma_max
        && a.kappa0.is_finite()
        && (0.0..=1.0).contains(&a.kappa0)
        && a.beta.is_finite()
        && (0.0..=1.0).contains(&a.beta)
        && a.confidence_temperature.is_finite()
        && a.confidence_temperature > 0.0
        && a.target_temperature.is_finite()
        && a.target_temperature > 0.0
        && a.zeta.is_finite()
        && a.zeta >= 0.0
        && a.denominator_delta.is_finite()
        && a.denominator_delta > 0.0
        && a.update_interval > 0)
    {
        return Err("invalid multi-leg adaptive-gamma configuration".into());
    }
    Ok(())
}
impl MultilegConfig {
    pub fn total_cap(&self) -> Option<usize> {
        self.num_sets
            .checked_mul(self.set_max_iter)?
            .checked_add(self.pre_iter)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.num_sets == 0
            || self.set_max_iter == 0
            || self.total_cap().is_none()
            || self.stop_count == 0
            || !self.alpha.is_finite()
            || self.alpha <= 0.0
            || !self.gamma0.is_finite()
        {
            return Err("invalid multi-leg budgets, stop count, alpha, or gamma0".into());
        }
        validate_theta(&self.theta)?;
        validate_theta(&self.prepass_theta)?;
        for theta in &self.leg_theta_pool {
            validate_theta(theta)?;
        }
        Ok(())
    }
}

pub struct CapturedCandidate {
    pub result: DecodeResult,
    pub stage_id: usize,
    pub cumulative_iterations: usize,
    pub gamma_updates: usize,
}
pub struct MultilegResult {
    pub selected: DecodeResult,
    pub selected_stage_id: usize,
    pub candidates: Vec<CapturedCandidate>,
    pub fixed_mask: Vec<bool>,
    pub fixed_values: Vec<Bit>,
    pub prepass_iterations: usize,
    pub main_iterations: usize,
    pub gamma_updates: usize,
    pub unique_count: usize,
    pub leg_theta_indices: Vec<Option<usize>>,
    pub leg_iterations: Vec<usize>,
    pub leg_gamma_updates: Vec<usize>,
}
#[derive(Debug)]
pub struct MultilegNumericalError {
    pub shot: u64,
    pub stage_id: usize,
    pub variable: usize,
    pub value: f64,
    pub terminal: DecodeResult,
    pub fixed_mask: Vec<bool>,
    pub fixed_values: Vec<Bit>,
}

pub struct MultilegDecoder {
    bp: MinSumBPDecoder<f64>,
    config: MultilegConfig,
}

// Exactly the legacy fmix64 mapping; tags domain-separate only new streams.
fn shot_key(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}
const PREPASS_DOMAIN: u64 = 0x5052455041535331; // ASCII PREPASS1
const THETA_DOMAIN: u64 = 0x54484554415f5631; // ASCII THETA_V1

impl MultilegDecoder {
    pub fn new(matrix: Arc<SparseBitMatrix>, priors: Array1<f64>, config: MultilegConfig) -> Self {
        config.validate().expect("invalid multi-leg config");
        let bp = MinSumBPDecoder::new(
            matrix,
            Arc::new(MinSumDecoderConfig {
                error_priors: priors,
                max_iter: config.total_cap().unwrap(),
                alpha: Some(config.alpha),
                adaptive_gamma: config.theta.clone(),
                ..Default::default()
            }),
        );
        Self { bp, config }
    }
    fn gamma_field(&self, theta: &AdaptiveGammaConfig, rng: &mut StdRng) -> Array1<f64> {
        let dist = Uniform::new(theta.initial_gamma_min, theta.initial_gamma_max);
        Array1::from_iter((0..self.bp.check_matrix().cols()).map(|_| dist.sample(rng)))
    }
    fn stage(
        &mut self,
        syndrome: ArrayView1<Bit>,
        cap: usize,
        adaptive: bool,
        shot: u64,
        stage_id: usize,
    ) -> Result<(DecodeResult, usize), MultilegNumericalError> {
        let mut updates = 0;
        for i in 0..cap {
            self.bp.run_iteration(syndrome);
            self.bp.current_iteration += 1;
            let decoded = self.bp.compute_decoded_detectors();
            if self.bp.check_convergence(syndrome, decoded.view()) {
                break;
            }
            if adaptive
                && i + 1 < cap
                && (i + 1).is_multiple_of(self.bp.config.adaptive_gamma.update_interval)
            {
                self.bp.prepare_adaptive_gamma_lookahead(syndrome);
                self.bp
                    .update_adaptive_gamma_lookahead_field(syndrome, decoded.view());
                updates += 1;
            }
        }
        let terminal = self
            .bp
            .build_result(syndrome, self.config.total_cap().unwrap());
        let (fixed_mask, fixed_values) = self.bp.exact_conditioning_metadata();
        for (variable, &value) in terminal.posterior_ratios.iter().enumerate() {
            if !fixed_mask[variable] && !value.is_finite() {
                return Err(MultilegNumericalError {
                    shot,
                    stage_id,
                    variable,
                    value,
                    terminal,
                    fixed_mask,
                    fixed_values,
                });
            }
        }
        Ok((terminal, updates))
    }
    fn stop(&self, successes: usize, unique: usize) -> bool {
        match self.config.stopping {
            OuterStop::All => false,
            OuterStop::Nconv => successes >= self.config.stop_count,
            OuterStop::Nunique => unique >= self.config.stop_count,
        }
    }
    pub fn decode(
        &mut self,
        syndrome: ArrayView1<Bit>,
        shot: u64,
    ) -> Result<MultilegResult, MultilegNumericalError> {
        let key = shot_key(shot);
        let mut gamma_rng = StdRng::seed_from_u64(self.config.seed ^ key);
        let mut theta_rng = StdRng::seed_from_u64(self.config.theta_seed ^ key ^ THETA_DOMAIN);
        let mut pre_rng = StdRng::seed_from_u64(self.config.seed ^ key ^ PREPASS_DOMAIN);
        self.bp.initialize_experiment_bp_stage();
        if self.config.prepass != Prepass::Bp {
            let gammas = if self.config.prepass == Prepass::Mem {
                Array1::from_elem(self.bp.check_matrix().cols(), self.config.gamma0)
            } else {
                self.gamma_field(&self.config.prepass_theta, &mut pre_rng)
            };
            self.bp.initialize_experiment_configured_stage(
                self.config.prepass_theta.clone(),
                gammas,
                true,
            );
        }
        let (mut selected, mut updates) = self.stage(
            syndrome,
            self.config.pre_iter,
            self.config.prepass == Prepass::Sgam,
            shot,
            0,
        )?;
        let root = self.bp.experiment_posterior_ratios();
        let prepass_iterations = selected.iterations;
        let mut total = prepass_iterations;
        let mut selected_stage_id = 0;
        let mut candidates = Vec::new();
        let mut unique = HashSet::new();
        if selected.success {
            unique.insert(selected.decoding.to_vec());
            candidates.push(CapturedCandidate {
                result: selected.clone(),
                stage_id: 0,
                cumulative_iterations: total,
                gamma_updates: updates,
            });
        }
        let mut leg_theta_indices = Vec::new();
        let mut leg_iterations = Vec::new();
        let mut leg_gamma_updates = Vec::new();
        for leg in 1..=self.config.num_sets {
            if self.stop(candidates.len(), unique.len()) {
                break;
            }
            let index = if self.config.leg_theta_pool.is_empty() {
                None
            } else {
                Some(Uniform::new(0, self.config.leg_theta_pool.len()).sample(&mut theta_rng))
            };
            let theta = index
                .map(|i| &self.config.leg_theta_pool[i])
                .unwrap_or(&self.config.theta)
                .clone();
            let gammas = self.gamma_field(&theta, &mut gamma_rng);
            if self.config.root_restart {
                self.bp.restore_experiment_posterior_ratios(root.view());
            }
            self.bp
                .initialize_experiment_configured_stage(theta, gammas, false);
            let (candidate, leg_updates) = self.stage(
                syndrome,
                self.config.set_max_iter,
                self.config.adaptive,
                shot,
                leg,
            )?;
            total += candidate.iterations;
            updates += leg_updates;
            leg_theta_indices.push(index);
            leg_iterations.push(candidate.iterations);
            leg_gamma_updates.push(leg_updates);
            if candidate.success {
                unique.insert(candidate.decoding.to_vec());
                if !selected.success || candidate.decoding_quality < selected.decoding_quality {
                    selected = candidate.clone();
                    selected_stage_id = leg;
                }
                candidates.push(CapturedCandidate {
                    result: candidate,
                    stage_id: leg,
                    cumulative_iterations: total,
                    gamma_updates: leg_updates,
                });
            }
        }
        // Preserve the original prepass invalid fallback when no stage is valid.
        // The selected posterior therefore always belongs to its correction,
        // while the iteration metadata counts the entire generator's work.
        selected.iterations = total;
        selected.candidate_count = candidates.len();
        let (fixed_mask, fixed_values) = self.bp.exact_conditioning_metadata();
        Ok(MultilegResult {
            selected,
            selected_stage_id,
            candidates,
            fixed_mask,
            fixed_values,
            prepass_iterations,
            main_iterations: total - prepass_iterations,
            gamma_updates: updates,
            unique_count: unique.len(),
            leg_theta_indices,
            leg_iterations,
            leg_gamma_updates,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bp::{
        relay::{RelayDecoder, RelayDecoderConfig, StoppingCriterion},
        sgam_relay_diversity::{
            SgamRelayDiversityDecoder, SgamRelayDiversityDecoderConfig,
            SgamRelayDiversityStoppingCriterion,
        },
    };
    use ndarray::array;
    fn matrix() -> Arc<SparseBitMatrix> {
        Arc::new(sprs::CsMat::new(
            (3, 4),
            vec![0, 3, 6, 9],
            vec![0, 1, 2, 0, 1, 3, 1, 2, 3],
            vec![1u8; 9],
        ))
    }
    fn config() -> MultilegConfig {
        let theta = AdaptiveGammaConfig {
            enabled: true,
            update_interval: 2,
            ..Default::default()
        };
        MultilegConfig {
            pre_iter: 2,
            num_sets: 4,
            set_max_iter: 5,
            prepass: Prepass::Bp,
            adaptive: true,
            root_restart: false,
            stopping: OuterStop::All,
            stop_count: 3,
            alpha: 1.0,
            gamma0: 0.15,
            seed: 9,
            theta_seed: 7,
            theta: theta.clone(),
            prepass_theta: theta,
            leg_theta_pool: vec![],
        }
    }
    fn priors() -> Array1<f64> {
        array![0.1, 0.15, 0.2, 0.12]
    }
    #[test]
    fn fixed_mem_previous_matches_original_relay() {
        let mut c = config();
        c.prepass = Prepass::Mem;
        c.adaptive = false;
        let mut actual = MultilegDecoder::new(matrix(), priors(), c.clone());
        let mut expected = RelayDecoder::<f64>::new(
            matrix(),
            Arc::new(MinSumDecoderConfig {
                error_priors: priors(),
                max_iter: c.pre_iter,
                alpha: Some(1.0),
                gamma0: Some(c.gamma0),
                ..Default::default()
            }),
            Arc::new(RelayDecoderConfig {
                pre_iter: c.pre_iter,
                num_sets: c.num_sets,
                set_max_iter: c.set_max_iter,
                gamma_dist_interval: (c.theta.initial_gamma_min, c.theta.initial_gamma_max),
                seed: c.seed,
                stopping_criterion: StoppingCriterion::All,
                ..Default::default()
            }),
        );
        for shot in 0..16u64 {
            let syndrome = array![
                (shot & 1) as u8,
                ((shot >> 1) & 1) as u8,
                ((shot >> 2) & 1) as u8
            ];
            let a = actual.decode(syndrome.view(), shot).unwrap();
            expected.prepare_for_shot(shot);
            let b = expected.decode_detailed(syndrome.view());
            assert_eq!(a.selected.decoding, b.decoding);
            assert_eq!(a.selected.posterior_ratios, b.posterior_ratios);
            assert_eq!(a.selected.success, b.success);
            assert_eq!(a.selected.iterations, b.iterations);
            assert_eq!(a.candidates.len(), b.candidate_count);
            assert_eq!(a.gamma_updates, 0);
        }
    }
    #[test]
    fn sgam_previous_and_root_match_existing_diversity_state_machines() {
        for root_restart in [false, true] {
            let mut c = config();
            c.root_restart = root_restart;
            c.theta.seed = c.seed;
            let mut actual = MultilegDecoder::new(matrix(), priors(), c.clone());
            let mut expected = SgamRelayDiversityDecoder::<f64>::new(
                matrix(),
                Arc::new(MinSumDecoderConfig {
                    error_priors: priors(),
                    max_iter: c.set_max_iter,
                    alpha: Some(1.0),
                    adaptive_gamma: c.theta.clone(),
                    ..Default::default()
                }),
                Arc::new(SgamRelayDiversityDecoderConfig {
                    pre_iter: c.pre_iter,
                    num_sets: c.num_sets,
                    set_max_iter: c.set_max_iter,
                    posterior_restart_interval: usize::from(root_restart),
                    stopping_criterion: SgamRelayDiversityStoppingCriterion::All,
                    ..Default::default()
                }),
            );
            for shot in 0..16u64 {
                let syndrome = array![
                    (shot & 1) as u8,
                    ((shot >> 1) & 1) as u8,
                    ((shot >> 2) & 1) as u8
                ];
                let a = actual.decode(syndrome.view(), shot).unwrap();
                expected.prepare_for_shot(shot);
                let b = expected.decode_detailed(syndrome.view());
                assert_eq!(a.selected.decoding, b.decoding);
                assert_eq!(a.selected.posterior_ratios, b.posterior_ratios);
                assert_eq!(a.selected.iterations, b.iterations);
                assert_eq!(a.candidates.len(), b.candidate_count);
            }
        }
    }
    #[test]
    fn repeated_success_counts_and_candidate_snapshots_are_not_overwritten() {
        for (stop, expected) in [
            (OuterStop::All, 5),
            (OuterStop::Nconv, 3),
            (OuterStop::Nunique, 5),
        ] {
            let mut c = config();
            c.stopping = stop;
            let mut d = MultilegDecoder::new(matrix(), priors(), c);
            let r = d.decode(array![0, 0, 0].view(), 31).unwrap();
            assert_eq!(r.candidates.len(), expected);
            assert_eq!(r.unique_count, 1);
            assert_eq!(r.leg_iterations.len(), expected - 1);
            let first = r.candidates[0].result.posterior_ratios.clone();
            d.decode(array![1, 1, 1].view(), 32).unwrap();
            assert_eq!(r.candidates[0].result.posterior_ratios, first);
            for (i, candidate) in r.candidates.iter().enumerate() {
                assert_eq!(candidate.stage_id, i);
                assert_eq!(candidate.result.iterations, 1);
            }
        }
    }
    #[test]
    fn parameter_selection_and_prepass_do_not_move_gamma_stream() {
        let mut expected_rng = StdRng::seed_from_u64(9 ^ shot_key(50));
        let dist = Uniform::new(
            config().theta.initial_gamma_min,
            config().theta.initial_gamma_max,
        );
        let mut last = Array1::zeros(4);
        for _ in 0..4 {
            last = Array1::from_iter((0..4).map(|_| dist.sample(&mut expected_rng)));
        }
        for prepass in [Prepass::Bp, Prepass::Mem, Prepass::Sgam] {
            for pooled in [false, true] {
                let mut c = config();
                c.prepass = prepass;
                c.adaptive = false;
                if pooled {
                    c.leg_theta_pool = vec![c.theta.clone(), c.theta.clone()];
                }
                let mut d = MultilegDecoder::new(matrix(), priors(), c);
                let a = d.decode(array![0, 0, 0].view(), 50).unwrap();
                assert_eq!(a.leg_iterations.len(), 4);
                assert_eq!(d.bp.experiment_memory_strengths_f64(), last);
            }
        }
    }
    #[test]
    fn invalid_fallback_is_prepass_and_work_counts_all_stages() {
        let h = Arc::new(sprs::CsMat::new(
            (2, 2),
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![1u8; 4],
        ));
        let c = config();
        let mut d = MultilegDecoder::new(h, array![0.1, 0.2], c.clone());
        d.bp.initialize_experiment_bp_stage();
        let (pre, _) = d.stage(array![0, 1].view(), 2, false, 4, 0).unwrap();
        let r = d.decode(array![0, 1].view(), 4).unwrap();
        assert!(!r.selected.success);
        assert!(r.candidates.is_empty());
        assert_eq!(r.selected.posterior_ratios, pre.posterior_ratios);
        assert_eq!(r.selected.decoding, pre.decoding);
        assert_eq!(r.selected.iterations, 22);
        assert_eq!(r.gamma_updates, 8);
        assert_eq!(r.selected_stage_id, 0);
    }
    #[test]
    fn failed_nonfinite_leg_errors_before_root_restart_can_hide_it() {
        let h = Arc::new(sprs::CsMat::new(
            (2, 2),
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![1u8; 4],
        ));
        let mut c = config();
        c.root_restart = true;
        c.adaptive = false;
        c.theta.gamma_min = 0.0;
        c.theta.gamma_max = 1.2e307;
        c.theta.initial_gamma_min = 1.0e307;
        c.theta.initial_gamma_max = 1.1e307;
        let mut d = MultilegDecoder::new(h, array![0.1, 0.2], c);
        let error = match d.decode(array![0, 1].view(), 61) {
            Err(e) => e,
            Ok(_) => panic!("nonfinite failed leg was silently hidden"),
        };
        assert_eq!(error.shot, 61);
        assert_eq!(error.stage_id, 1);
        assert!(!error.value.is_finite());
        assert!(!error.fixed_mask[error.variable]);
        assert!(!error.terminal.success);
    }
}
