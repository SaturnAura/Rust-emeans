use std::f64::consts::PI;

pub const ALPHA_MIN_FACTOR: f64 = 0.1;
pub const CHECK_UNUSED_EVERY: u64 = 5;
pub const INIT_USAGE: f32 = 1.0 / 65536.0;
pub const REMOVAL_THRESHOLD: f64 = 0.3;
pub const SPLIT_GAIN: f64 = 2.0 / PI;
pub const AUTO_QUALITY_MAX_D: usize = 16;
pub const NO_REVIVAL_MAX_D: usize = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchLaw {
    Auto,
    Throughput,
    Quality,
}

impl BatchLaw {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Throughput => "throughput",
            Self::Quality => "quality",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Revival {
    /// Cost-based revival when enabled by dimension, matching the reference.
    Auto,
    /// Fraction of mean EMA mass below which a centroid is revived.
    Mass(f32),
    Disabled,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub nepochs: f64,
    pub batch_law: BatchLaw,
    pub batch_size: Option<usize>,
    pub alpha0: Option<f32>,
    pub seed: u64,
    pub capture_assignments: bool,
    pub spherical: bool,
    pub closing_handover: bool,
    pub revival: Revival,
    pub max_points_per_centroid: Option<usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            nepochs: 5.0,
            batch_law: BatchLaw::Auto,
            batch_size: None,
            alpha0: None,
            seed: 1234,
            capture_assignments: true,
            spherical: false,
            closing_handover: true,
            revival: Revival::Auto,
            max_points_per_centroid: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResolvedRevival {
    Cost,
    Mass,
    Disabled,
}

#[derive(Clone, Debug)]
pub struct Recipe {
    pub d: usize,
    pub k: usize,
    pub n: usize,
    pub nepochs: f64,
    pub batch_law: Option<&'static str>,
    pub batch_law_reason: Option<String>,
    pub batch_size: usize,
    pub alpha0: f32,
    pub steps_per_pass: usize,
    pub total_steps: usize,
    pub epoch_rows: Vec<usize>,
    pub epoch_steps: Vec<usize>,
    pub revival: ResolvedRevival,
    pub unused_threshold: Option<f32>,
    pub seed: u64,
    pub spherical: bool,
}

pub fn round_power_of_two(value: f64) -> usize {
    if !value.is_finite() || value <= 1.0 {
        return 1;
    }
    let low = 2.0_f64.powf(value.log2().floor());
    let high = low * 2.0;
    if value / low < high / value {
        low as usize
    } else {
        high as usize
    }
}

pub fn scheduled_alpha(alpha0: f32, step: usize, total_steps: usize) -> f32 {
    let fraction = step.min(total_steps) as f64 / total_steps.max(1) as f64;
    let cosine = 0.5 * (1.0 + (PI * fraction).cos());
    (alpha0 as f64 * (ALPHA_MIN_FACTOR + (1.0 - ALPHA_MIN_FACTOR) * cosine)) as f32
}

pub fn epoch_rows(n: usize, nepochs: f64) -> Vec<usize> {
    let whole = nepochs.floor() as usize;
    let remainder = ((nepochs - whole as f64) * n as f64).round_ties_even() as usize;
    if whole == 0 {
        return vec![remainder];
    }
    let mut rows = vec![n; whole.saturating_sub(1)];
    if remainder != 0 {
        rows.push(remainder);
    }
    rows.push(n);
    rows
}

pub fn epoch_seed(seed: u64, epoch: usize) -> u64 {
    let mut value = seed.wrapping_mul(1_000_003).wrapping_add(epoch as u64) & 0xffff_ffff;
    if value == seed & 0xffff_ffff {
        value = value.wrapping_add(0x9e37_79b9) & 0xffff_ffff;
    }
    value
}

pub fn resolve_revival(config: &Config, d: usize, k: usize) -> ResolvedRevival {
    match config.revival {
        Revival::Disabled => ResolvedRevival::Disabled,
        Revival::Mass(value) if value <= 0.0 => ResolvedRevival::Disabled,
        Revival::Mass(_) => ResolvedRevival::Mass,
        Revival::Auto if k <= 1 || d <= NO_REVIVAL_MAX_D => ResolvedRevival::Disabled,
        Revival::Auto => ResolvedRevival::Cost,
    }
}

pub fn resolve_recipe(config: &Config, d: usize, k: usize, n: usize) -> Recipe {
    assert!(d > 0 && k > 0 && n > 0);
    assert!(config.nepochs > 0.0 && config.nepochs.is_finite());
    let (resolved_law, reason) = match config.batch_law {
        BatchLaw::Auto if d <= AUTO_QUALITY_MAX_D => {
            (BatchLaw::Quality, Some(format!("d <= {AUTO_QUALITY_MAX_D}")))
        }
        BatchLaw::Auto => {
            (BatchLaw::Throughput, Some(format!("d > {AUTO_QUALITY_MAX_D}")))
        }
        law => (law, None),
    };

    let batch_size = if let Some(value) = config.batch_size {
        value.clamp(1, n)
    } else {
        let (coefficient, k_exp, n_exp, t_exp) = match resolved_law {
            BatchLaw::Quality => (0.00439175, 0.134749, 0.876473, 0.813344),
            BatchLaw::Throughput | BatchLaw::Auto => {
                (0.035134, 0.134749, 0.876473, 0.813344)
            }
        };
        let raw = coefficient
            * (k as f64).powf(k_exp)
            * (n as f64).powf(n_exp)
            * config.nepochs.powf(t_exp);
        let rounded = round_power_of_two(raw);
        let capped = if resolved_law == BatchLaw::Throughput {
            rounded.min(round_power_of_two(n as f64 / 2.0))
        } else {
            rounded.min(n / 2)
        };
        capped.clamp(1, n)
    };

    let alpha0 = config.alpha0.unwrap_or_else(|| {
        let value = 0.8244
            * (k as f64).powf(-0.4617)
            * (batch_size as f64).powf(0.9003)
            * (n as f64).powf(-0.4498)
            * config.nepochs.powf(-0.1057);
        value.clamp(1e-4, 1.0) as f32
    });
    let epoch_rows = epoch_rows(n, config.nepochs);
    let epoch_steps = epoch_rows
        .iter()
        .map(|rows| rows.div_ceil(batch_size))
        .collect::<Vec<_>>();

    let revival = resolve_revival(config, d, k);
    let unused_threshold = match config.revival {
        Revival::Mass(value) if revival != ResolvedRevival::Disabled => Some(value),
        _ => None,
    };

    Recipe {
        d,
        k,
        n,
        nepochs: config.nepochs,
        batch_law: config.batch_size.is_none().then(|| resolved_law.as_str()),
        batch_law_reason: config.batch_size.is_none().then_some(reason).flatten(),
        batch_size,
        alpha0,
        steps_per_pass: n.div_ceil(batch_size),
        total_steps: epoch_steps.iter().sum(),
        epoch_rows,
        epoch_steps,
        revival,
        unused_threshold,
        seed: config.seed,
        spherical: config.spherical,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_of_two_rounding_matches_reference_boundaries() {
        assert_eq!(round_power_of_two(0.5), 1);
        assert_eq!(round_power_of_two(2.9), 4);
        assert_eq!(round_power_of_two(3.1), 4);
        assert_eq!(round_power_of_two(8.0), 8);
    }

    #[test]
    fn fractional_rows_match_reference_order() {
        assert_eq!(epoch_rows(10, 2.5), vec![10, 5, 10]);
        assert_eq!(epoch_rows(10, 0.5), vec![5]);
        assert_eq!(epoch_rows(10, 1.0), vec![10]);
    }

    #[test]
    fn auto_recipe_uses_quality_for_low_dimension() {
        let config = Config::default();
        let recipe = resolve_recipe(&config, 8, 10, 10_000);
        assert_eq!(recipe.batch_law, Some("quality"));
        assert!(recipe.alpha0 >= 1e-4 && recipe.alpha0 <= 1.0);
    }
}
