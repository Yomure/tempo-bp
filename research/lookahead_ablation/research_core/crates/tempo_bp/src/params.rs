//! Decoder parameters. Symbols follow docs/theory.md.

#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    /// Total iteration bound T, warm-up included.
    pub total_iter: usize,
    /// Optional memory-free warm-up P (< T).
    pub warmup_iter: usize,
    /// Controller update interval K, counted in main-stage iterations.
    pub update_interval: usize,
    /// Min-sum normalization alpha.
    pub alpha: f64,
    /// Projection interval Gamma.
    pub gamma_min: f64,
    pub gamma_max: f64,
    /// Initial memory field is drawn from [init_gamma_min, init_gamma_max).
    pub init_gamma_min: f64,
    pub init_gamma_max: f64,
    pub kappa0: f64,
    pub confidence_temperature: f64,
    pub beta: f64,
    pub zeta: f64,
    pub target_temperature: f64,
    pub denominator_eps: f64,
    pub seed: u64,
    /// When false the controller never runs; the decoder is then DMem-BP with
    /// the same initial field (the TEMPO-static ablation).
    pub adapt: bool,
    /// RESEARCH ONLY (not in the production core). 0 = TEMPO as published;
    /// 1 = always-lower: same gates, projected target forced to gamma_min;
    /// 2 = blind decay: constant step kappa0 (1 - beta), target gamma_min (no state feedback);
    /// 3 = always-upper: same gates, projected target forced to gamma_max.
    pub control_mode: u8,
    /// RESEARCH ONLY: which check field the controller uses for its one-step
    /// prediction. 0 = look-ahead Q^(t+1) (published); 1 = current Q^(t),
    /// implemented by skipping the early check pass; 2 = stale Q^(t-1);
    /// 3 = current Q^(t) stored explicitly before the early check pass (only
    /// for the 100-shot equivalence check against mode 1).
    pub field_mode: u8,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            total_iter: 10000,
            warmup_iter: 0,
            update_interval: 1,
            alpha: 1.0,
            gamma_min: -0.296368677642675,
            gamma_max: 1.0723607199103,
            init_gamma_min: -0.22628432386414646,
            init_gamma_max: 0.6216020925981884,
            kappa0: 0.3889158850651435,
            confidence_temperature: 4.336413650468335,
            beta: 1.0,
            zeta: 0.02,
            target_temperature: 2.7000129617108777,
            denominator_eps: 1e-4,
            seed: 0,
            adapt: true,
            control_mode: 0,
            field_mode: 0,
        }
    }
}

impl Params {
    pub fn validate(&self) -> Result<(), String> {
        let finite = [
            self.alpha,
            self.gamma_min,
            self.gamma_max,
            self.init_gamma_min,
            self.init_gamma_max,
            self.kappa0,
            self.confidence_temperature,
            self.beta,
            self.zeta,
            self.target_temperature,
            self.denominator_eps,
        ];
        if finite.iter().any(|x| !x.is_finite()) {
            return Err("all real parameters must be finite".into());
        }
        if self.total_iter == 0 || self.warmup_iter >= self.total_iter {
            return Err("require total_iter > warmup_iter >= 0".into());
        }
        if self.update_interval == 0 {
            return Err("update_interval must be positive".into());
        }
        if self.field_mode > 3 {
            return Err("field_mode must lie in 0..=3".into());
        }
        if self.alpha <= 0.0 {
            return Err("alpha must be positive".into());
        }
        if !(self.gamma_min <= self.init_gamma_min
            && self.init_gamma_min <= self.init_gamma_max
            && self.init_gamma_max <= self.gamma_max)
        {
            return Err("require gamma_min <= init_gamma_min <= init_gamma_max <= gamma_max".into());
        }
        if !(0.0..=1.0).contains(&self.kappa0) || !(0.0..=1.0).contains(&self.beta) {
            return Err("kappa0 and beta must lie in [0, 1]".into());
        }
        if self.confidence_temperature <= 0.0
            || self.target_temperature <= 0.0
            || self.denominator_eps <= 0.0
            || self.zeta < 0.0
        {
            return Err(
                "temperatures and denominator_eps must be positive, zeta non-negative".into(),
            );
        }
        Ok(())
    }
}
