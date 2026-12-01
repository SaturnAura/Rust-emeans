mod assign;
mod config;
#[cfg(feature = "python")]
mod python;
mod rng;

use assign::{assign_contiguous, assign_indices, centroid_norms};
use config::{
    epoch_seed, resolve_recipe, scheduled_alpha, CHECK_UNUSED_EVERY, INIT_USAGE,
    REMOVAL_THRESHOLD, SPLIT_GAIN,
};
use rng::Rng;
use std::borrow::Cow;
use std::fmt;
use std::time::{Duration, Instant};
use rayon::prelude::*;

pub use config::{BatchLaw, Config, Recipe, ResolvedRevival, Revival};

pub type Result<T> = std::result::Result<T, EmeansError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmeansError {
    InvalidInput(String),
    NotTrained,
}

impl fmt::Display for EmeansError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(f, "{message}"),
            Self::NotTrained => write!(f, "call train before assign"),
        }
    }
}

impl std::error::Error for EmeansError {}

#[derive(Clone, Debug)]
pub struct IterationStat {
    pub objective: f64,
    pub elapsed: Duration,
    pub imbalance_factor: f64,
    pub splits: usize,
}

#[derive(Clone, Debug)]
pub struct TrainingResult {
    pub centroids: Vec<f32>,
    /// Last-pass assignment, or an empty vector when capture is disabled.
    pub labels: Vec<i32>,
    pub objective_history: Vec<f64>,
    pub iteration_stats: Vec<IterationStat>,
    pub recipe: Recipe,
    pub n_splits: usize,
    pub handover_second_nearest: usize,
    pub handover_searched: usize,
    pub elapsed: Duration,
}

#[derive(Clone, Debug)]
pub struct Emeans {
    d: usize,
    k: usize,
    config: Config,
    centroids: Option<Vec<f32>>,
}

impl Emeans {
    pub fn new(d: usize, k: usize, config: Config) -> Result<Self> {
        if d == 0 || k == 0 {
            return Err(EmeansError::InvalidInput(
                "d and k must both be positive".into(),
            ));
        }
        if !config.nepochs.is_finite() || config.nepochs <= 0.0 {
            return Err(EmeansError::InvalidInput(
                "nepochs must be positive and finite".into(),
            ));
        }
        if k > i32::MAX as usize {
            return Err(EmeansError::InvalidInput(
                "k must fit in signed 32-bit labels".into(),
            ));
        }
        Ok(Self {
            d,
            k,
            config,
            centroids: None,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn dimension(&self) -> usize {
        self.d
    }

    pub fn cluster_count(&self) -> usize {
        self.k
    }

    pub fn centroids(&self) -> Option<&[f32]> {
        self.centroids.as_deref()
    }

    /// Train on row-major FP32 vectors and return last-pass labels per row.
    pub fn train(&mut self, x: &[f32]) -> Result<TrainingResult> {
        self.train_with_centroids(x, None)
    }

    /// Train with explicitly supplied starting centroids, shape (k, d).
    pub fn train_with_centroids(
        &mut self,
        x: &[f32],
        init_centroids: Option<&[f32]>,
    ) -> Result<TrainingResult> {
        validate_matrix(x, self.d, "x")?;
        let n = x.len() / self.d;
        if n == 0 {
            return Err(EmeansError::InvalidInput("x must contain rows".into()));
        }
        if self.k > n {
            return Err(EmeansError::InvalidInput(format!(
                "k={} exceeds the number of rows n={}",
                self.k, n
            )));
        }
        if let Some(init) = init_centroids {
            if init.len() != self.k * self.d {
                return Err(EmeansError::InvalidInput(format!(
                    "initial centroids must contain k*d={} values",
                    self.k * self.d
                )));
            }
            if init.iter().any(|value| !value.is_finite()) {
                return Err(EmeansError::InvalidInput(
                    "initial centroids must be finite".into(),
                ));
            }
        }
        if x.iter().any(|value| !value.is_finite()) {
            return Err(EmeansError::InvalidInput(
                "x must contain only finite values".into(),
            ));
        }

        let (training_x, subset) = self.training_subset(x)?;
        let mut result = self.train_core(&training_x, init_centroids)?;
        if let Some(global_indices) = subset {
            if !result.labels.is_empty() {
                let mut labels = vec![-1_i32; n];
                for (local, &global) in global_indices.iter().enumerate() {
                    labels[global] = result.labels[local];
                }
                result.labels = labels;
            }
        }
        self.centroids = Some(result.centroids.clone());
        Ok(result)
    }

    /// Assign vectors to the final centroids.
    ///
    /// Euclidean mode returns squared L2 distances. Spherical mode returns
    /// inner products, where larger values are closer.
    pub fn assign(&self, x: &[f32]) -> Result<(Vec<f32>, Vec<i32>)> {
        validate_matrix(x, self.d, "x")?;
        let centroids = self.centroids.as_deref().ok_or(EmeansError::NotTrained)?;
        let mut distances = Vec::with_capacity(x.len() / self.d);
        let mut labels = Vec::with_capacity(x.len() / self.d);
        for chunk in x.chunks(65_536 * self.d) {
            let result = assign_contiguous(chunk, self.d, centroids, self.config.spherical);
            distances.extend(result.iter().map(|row| row.distance));
            labels.extend(result.iter().map(|row| row.label as i32));
        }
        Ok((distances, labels))
    }

    fn training_subset<'a>(
        &self,
        x: &'a [f32],
    ) -> Result<(Cow<'a, [f32]>, Option<Vec<usize>>)> {
        let n = x.len() / self.d;
        let Some(limit_per_centroid) = self.config.max_points_per_centroid else {
            return Ok((Cow::Borrowed(x), None));
        };
        let limit = limit_per_centroid * self.k;
        if n <= limit {
            return Ok((Cow::Borrowed(x), None));
        }
        let mut indices = (0..n).collect::<Vec<_>>();
        Rng::new(self.config.seed).shuffle(&mut indices);
        indices.truncate(limit);
        indices.sort_unstable();
        let mut sampled = Vec::with_capacity(limit * self.d);
        for &row in &indices {
            sampled.extend_from_slice(&x[row * self.d..(row + 1) * self.d]);
        }
        Ok((Cow::Owned(sampled), Some(indices)))
    }

    fn train_core(
        &self,
        x: &[f32],
        init_centroids: Option<&[f32]>,
    ) -> Result<TrainingResult> {
        let mut trainer = Trainer::new(self, x, init_centroids)?;
        trainer.run()
    }
}

fn validate_matrix(x: &[f32], d: usize, name: &str) -> Result<()> {
    if x.len() % d != 0 {
        return Err(EmeansError::InvalidInput(format!(
            "{name} length {} is not divisible by d={d}",
            x.len()
        )));
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct SplitEvent {
    target: usize,
    source: usize,
    born: usize,
}

struct Trainer<'a> {
    x: &'a [f32],
    n: usize,
    d: usize,
    k: usize,
    config: Config,
    recipe: Recipe,
    centroids: Vec<f32>,
    usage: Vec<f32>,
    axes: Vec<f32>,
    removal: Vec<f32>,
    batch_removal: Vec<f32>,
    batch_sums: Vec<f32>,
    batch_counts: Vec<f32>,
    pass_sums: Option<Vec<f32>>,
    pass_counts: Vec<f64>,
    labels: Vec<i32>,
    second_labels: Vec<i32>,
    moved_at: Vec<i64>,
    splits: Vec<SplitEvent>,
    n_splits: usize,
    step: usize,
    epoch: usize,
    done_in_closing: usize,
    objective: f64,
    objective_history: Vec<f64>,
    iteration_stats: Vec<IterationStat>,
    start: Instant,
    split_rng: Rng,
    profile: bool,
    assignment_time: Duration,
    statistics_time: Duration,
    update_time: Duration,
    revival_time: Duration,
}

impl<'a> Trainer<'a> {
    fn new(model: &Emeans, x: &'a [f32], init: Option<&[f32]>) -> Result<Self> {
        let n = x.len() / model.d;
        let d = model.d;
        let k = model.k;
        let recipe = resolve_recipe(&model.config, d, k, n);
        let mut centroids = if let Some(init) = init {
            init.to_vec()
        } else {
            let mut order = (0..n).collect::<Vec<_>>();
            Rng::new(model.config.seed).shuffle(&mut order);
            let mut centroids = Vec::with_capacity(k * d);
            for &row in &order[..k] {
                centroids.extend_from_slice(&x[row * d..(row + 1) * d]);
            }
            centroids
        };
        if model.config.spherical {
            normalize_rows(&mut centroids, d);
        }

        let usage = vec![INIT_USAGE; k];
        let mut axis_rng = Rng::new(model.config.seed ^ 0xd1b5_4a32_d192_ed03);
        let mut axes = Vec::with_capacity(k * d);
        for _ in 0..k {
            let start = axes.len();
            axes.extend((0..d).map(|_| axis_rng.normal() as f32));
            normalize_row_in_place(&mut axes[start..start + d]);
        }
        let track_removal = recipe.revival != ResolvedRevival::Disabled;
        let removal = if track_removal {
            vec![0.0; k * (d + 1)]
        } else {
            Vec::new()
        };
        let batch_removal = vec![0.0; k * (d + 1)];
        let labels = if model.config.capture_assignments {
            vec![-1; n]
        } else {
            Vec::new()
        };
        let wants_handover = model.config.capture_assignments
            && model.config.closing_handover
            && recipe.revival == ResolvedRevival::Cost;

        Ok(Self {
            x,
            n,
            d,
            k,
            config: model.config.clone(),
            recipe,
            centroids,
            usage,
            axes,
            removal,
            batch_removal,
            batch_sums: vec![0.0; k * d],
            batch_counts: vec![0.0; k],
            pass_sums: None,
            pass_counts: vec![0.0; k],
            labels,
            second_labels: if wants_handover {
                vec![-1; n]
            } else {
                Vec::new()
            },
            moved_at: vec![-1; k],
            splits: Vec::new(),
            n_splits: 0,
            step: 0,
            epoch: 0,
            done_in_closing: 0,
            objective: 0.0,
            objective_history: Vec::new(),
            iteration_stats: Vec::new(),
            start: Instant::now(),
            split_rng: Rng::new(model.config.seed),
            profile: std::env::var_os("EMEANS_PROFILE").is_some(),
            assignment_time: Duration::ZERO,
            statistics_time: Duration::ZERO,
            update_time: Duration::ZERO,
            revival_time: Duration::ZERO,
        })
    }

    fn run(&mut self) -> Result<TrainingResult> {
        for epoch in 0..self.recipe.epoch_rows.len() {
            self.epoch = epoch;
            self.pass_counts.fill(0.0);
            self.objective = 0.0;
            let closing = epoch + 1 == self.recipe.epoch_rows.len();
            self.pass_sums = closing.then(|| vec![0.0; self.k * self.d]);
            if closing && self.handover_active() {
                self.moved_at.fill(-1);
                self.splits.clear();
                self.second_labels.fill(-1);
                self.done_in_closing = 0;
            }

            let mut order = (0..self.n).collect::<Vec<_>>();
            Rng::new(epoch_seed(self.config.seed, epoch)).shuffle(&mut order);
            let rows = self.recipe.epoch_rows[epoch];
            let splits_before = self.n_splits;
            for begin in (0..rows).step_by(self.recipe.batch_size) {
                let end = (begin + self.recipe.batch_size).min(rows);
                let batch = &order[begin..end];
                if closing && self.handover_active() {
                    self.done_in_closing += batch.len();
                }
                self.process_batch(batch, closing)?;
            }

            let count_square = self.pass_counts.iter().map(|count| count * count).sum::<f64>();
            let imbalance = self.k as f64 * count_square / (rows as f64 * rows as f64);
            self.objective_history.push(self.objective);
            self.iteration_stats.push(IterationStat {
                objective: self.objective,
                elapsed: self.start.elapsed(),
                imbalance_factor: imbalance,
                splits: self.n_splits - splits_before,
            });
        }

        let closing_epoch = self.recipe.epoch_rows.len() - 1;
        let closing_rows = self.recipe.epoch_rows[closing_epoch];
        let closing_order = {
            let mut order = (0..self.n).collect::<Vec<_>>();
            Rng::new(epoch_seed(self.config.seed, closing_epoch)).shuffle(&mut order);
            order
        };
        let (handover_second_nearest, handover_searched) =
            if self.handover_active() && self.moved_at.iter().any(|&birth| birth >= 0) {
                self.close_handover(&closing_order[..closing_rows])
            } else {
                (0, 0)
            };

        let centroids = self.finalize_centroids();
        if self.profile {
            eprintln!(
                "profile assignment={:.3}s statistics={:.3}s update={:.3}s revival={:.3}s",
                self.assignment_time.as_secs_f64(),
                self.statistics_time.as_secs_f64(),
                self.update_time.as_secs_f64(),
                self.revival_time.as_secs_f64(),
            );
        }
        Ok(TrainingResult {
            centroids,
            labels: self.labels.clone(),
            objective_history: self.objective_history.clone(),
            iteration_stats: self.iteration_stats.clone(),
            recipe: self.recipe.clone(),
            n_splits: self.n_splits,
            handover_second_nearest,
            handover_searched,
            elapsed: self.start.elapsed(),
        })
    }

    fn process_batch(&mut self, batch: &[usize], closing: bool) -> Result<()> {
        let x = self.x;
        let d = self.d;
        let k = self.k;
        let spherical = self.config.spherical;
        let readout_storage;
        let readout = if spherical {
            readout_storage = normalized_copy(&self.centroids, self.d);
            readout_storage.as_slice()
        } else {
            self.centroids.as_slice()
        };
        let norms = if spherical {
            vec![0.0; self.k]
        } else {
            centroid_norms(readout, self.d)
        };
        let track_removal = self.recipe.revival != ResolvedRevival::Disabled;
        let profile_start = self.profile.then(Instant::now);
        let assignment = assign_indices(
            self.x,
            self.d,
            readout,
            &norms,
            batch,
            spherical,
            track_removal.then_some(self.axes.as_slice()),
        );
        if let Some(start) = profile_start {
            self.assignment_time += start.elapsed();
        }
        self.objective += assignment.objective;
        let handover_active = self.handover_active();

        if self.config.capture_assignments && closing {
            for (&row, scored) in batch.iter().zip(&assignment.rows) {
                self.labels[row] = scored.label as i32;
            }
        }
        if handover_active {
            if self.config.capture_assignments && closing {
                for (&row, scored) in batch.iter().zip(&assignment.rows) {
                    self.second_labels[row] = scored.second_label as i32;
                }
            }
        }

        let profile_start = self.profile.then(Instant::now);
        Self::accumulate_batch_statistics(
            x,
            d,
            k,
            batch,
            &assignment.rows,
            closing,
            track_removal,
            self.recipe.revival == ResolvedRevival::Cost,
            readout,
            &mut self.batch_sums,
            &mut self.batch_counts,
            &mut self.batch_removal,
            self.pass_sums.as_mut(),
            &mut self.pass_counts,
        );
        if let Some(start) = profile_start {
            self.statistics_time += start.elapsed();
        }
        let profile_start = self.profile.then(Instant::now);
        self.update_ema();
        if let Some(start) = profile_start {
            self.update_time += start.elapsed();
        }
        let profile_start = self.profile.then(Instant::now);
        if (self.step + 1) % CHECK_UNUSED_EVERY as usize == 0 {
            self.revive();
        }
        if let Some(start) = profile_start {
            self.revival_time += start.elapsed();
        }

        self.step += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_batch_statistics(
        x: &[f32],
        d: usize,
        k: usize,
        batch: &[usize],
        assignment: &[assign::RowAssignment],
        closing: bool,
        track_removal: bool,
        cost_revival: bool,
        readout: &[f32],
        batch_sums: &mut [f32],
        batch_counts: &mut [f32],
        batch_removal: &mut [f32],
        pass_sums: Option<&mut Vec<f32>>,
        pass_counts: &mut [f64],
    ) {
        let chunk = k.div_ceil(rayon::current_num_threads()).max(1);

        batch_sums
            .par_chunks_mut(chunk * d)
            .zip(batch_counts.par_chunks_mut(chunk))
            .zip(batch_removal.par_chunks_mut(chunk * (d + 1)))
            .enumerate()
            .for_each(|(chunk_index, ((sums, counts), removal))| {
                sums.fill(0.0);
                counts.fill(0.0);
                removal.fill(0.0);
                let start = chunk_index * chunk;
                let end = (start + chunk).min(k);
                for (&row, scored) in batch.iter().zip(assignment) {
                    let label = scored.label;
                    if label < start || label >= end {
                        continue;
                    }
                    let local = label - start;
                    let point = &x[row * d..(row + 1) * d];
                    for (sum, &value) in sums[local * d..(local + 1) * d]
                        .iter_mut()
                        .zip(point)
                    {
                        *sum += value;
                    }
                    counts[local] += 1.0;
                    if track_removal {
                        let centroid = &readout[label * d..(label + 1) * d];
                        let projection = scored.axis_projection;
                        for offset in 0..d {
                            removal[local * (d + 1) + offset] +=
                                projection * (point[offset] - centroid[offset]);
                        }
                        let margin = if cost_revival {
                            let value = scored.second_distance - scored.distance;
                            if value.is_finite() {
                                value
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        };
                        removal[local * (d + 1) + d] += margin;
                    }
                }
            });

        if closing {
            let pass_sums = pass_sums.expect("closing sums");
            pass_sums
                .par_chunks_mut(chunk * d)
                .zip(pass_counts.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(chunk_index, (sums, counts))| {
                    let start = chunk_index * chunk;
                    let end = (start + chunk).min(k);
                    for (&row, scored) in batch.iter().zip(assignment) {
                        let label = scored.label;
                        if label < start || label >= end {
                            continue;
                        }
                        let local = label - start;
                        let point = &x[row * d..(row + 1) * d];
                        for (sum, &value) in sums[local * d..(local + 1) * d]
                            .iter_mut()
                            .zip(point)
                        {
                            *sum += value;
                        }
                        counts[local] += 1.0;
                    }
                });
        }
    }

    fn update_ema(&mut self) {
        let alpha = scheduled_alpha(self.recipe.alpha0, self.step, self.recipe.total_steps);
        let decay = 1.0 - alpha;
        for usage in &mut self.usage {
            *usage *= decay;
        }

        if self.recipe.revival != ResolvedRevival::Disabled {
            for label in 0..self.k {
                let touched = self.batch_counts[label] > 0.0;
                let old = self.removal[label * (self.d + 1) + self.d];
                self.removal[label * (self.d + 1) + self.d] =
                    decay * old + alpha * self.batch_removal[label * (self.d + 1) + self.d];
                for offset in 0..self.d {
                    let index = label * (self.d + 1) + offset;
                    self.removal[index] =
                        decay * self.removal[index] + alpha * self.batch_removal[index];
                }
                if touched {
                    let mut norm2 = 0.0_f64;
                    for offset in 0..self.d {
                        let value =
                            self.removal[label * (self.d + 1) + offset] as f64;
                        norm2 += value * value;
                    }
                    let norm = norm2.sqrt();
                    if norm > 0.0 {
                        for offset in 0..self.d {
                            self.axes[label * self.d + offset] =
                                (self.removal[label * (self.d + 1) + offset] as f64 / norm)
                                    as f32;
                        }
                    }
                }
            }
        }

        for label in 0..self.k {
            let count = self.batch_counts[label];
            if count <= 0.0 {
                continue;
            }
            let retained = self.usage[label];
            let mass = retained + alpha * count;
            let weight = alpha * count / mass;
            let inverse_count = 1.0 / count;
            for offset in 0..self.d {
                let index = label * self.d + offset;
                let mean = self.batch_sums[index] * inverse_count;
                let position = if weight == 1.0 {
                    mean
                } else {
                    self.centroids[index] + weight * (mean - self.centroids[index])
                };
                self.centroids[index] = position;
            }
            self.usage[label] = mass;
        }
    }

    fn handover_active(&self) -> bool {
        !self.second_labels.is_empty()
    }

    fn revive(&mut self) {
        if self.recipe.revival == ResolvedRevival::Disabled {
            return;
        }
        let pairs = match self.recipe.revival {
            ResolvedRevival::Cost => self.choose_cost_splits(),
            ResolvedRevival::Mass => self.choose_mass_splits(),
            ResolvedRevival::Disabled => Vec::new(),
        };
        self.apply_splits(&pairs);
    }

    fn choose_cost_splits(&self) -> Vec<(usize, usize)> {
        let mut removal_ids = (0..self.k).collect::<Vec<_>>();
        removal_ids.sort_by(|&a, &b| {
            self.removal[a * (self.d + 1) + self.d]
                .total_cmp(&self.removal[b * (self.d + 1) + self.d])
                .then(a.cmp(&b))
        });
        let mut removal_sorted = removal_ids
            .iter()
            .map(|&id| self.removal[id * (self.d + 1) + self.d] as f64)
            .collect::<Vec<_>>();
        let median = if self.k % 2 == 0 {
            (removal_sorted[self.k / 2 - 1] + removal_sorted[self.k / 2]) / 2.0
        } else {
            removal_sorted[self.k / 2]
        };
        removal_sorted.clear();

        let mut candidate = vec![false; self.k];
        for id in &removal_ids {
            let cost = self.removal[id * (self.d + 1) + self.d] as f64;
            candidate[*id] = cost <= 0.0 || cost < REMOVAL_THRESHOLD * median;
        }
        let victims = removal_ids
            .into_iter()
            .filter(|&id| candidate[id])
            .collect::<Vec<_>>();
        if victims.is_empty() {
            return Vec::new();
        }

        let mut donors = (0..self.k)
            .filter(|&id| self.usage[id] > 0.0 && !candidate[id])
            .collect::<Vec<_>>();
        donors.sort_by(|&a, &b| {
            let an = axis_norm_f32(&self.removal, a, self.d);
            let bn = axis_norm_f32(&self.removal, b, self.d);
            bn.total_cmp(&an).then(a.cmp(&b))
        });

        let count = victims.len().min(donors.len());
        let mut pairs = Vec::with_capacity(count);
        for i in 0..count {
            let victim = victims[i];
            let donor = donors[i];
            let cost = self.removal[victim * (self.d + 1) + self.d] as f64;
            let gain =
                SPLIT_GAIN * axis_norm_f32(&self.removal, donor, self.d) as f64;
            if cost <= 0.0 || gain > cost {
                pairs.push((donor, victim));
            } else {
                break;
            }
        }
        pairs
    }

    fn choose_mass_splits(&mut self) -> Vec<(usize, usize)> {
        let threshold_coefficient = self.recipe.unused_threshold.unwrap_or(0.0);
        let total = self.usage.iter().fold(0.0_f32, |sum, &value| sum + value);
        let threshold = total * threshold_coefficient / self.k as f32;
        let unused = self
            .usage
            .iter()
            .map(|&mass| mass < threshold)
            .collect::<Vec<_>>();
        let donor_mask = self
            .usage
            .iter()
            .enumerate()
            .map(|(id, &mass)| !unused[id] && mass > 0.0)
            .collect::<Vec<_>>();
        let count = unused.iter().filter(|&&value| value).count()
            .min(donor_mask.iter().filter(|&&value| value).count());
        if count == 0 {
            return Vec::new();
        }

        let mut uniforms = Vec::with_capacity(self.k);
        for _ in 0..self.k {
            uniforms.push(self.split_rng.next_f64().max(f64::MIN_POSITIVE));
        }
        let mut donors = (0..self.k)
            .filter(|&id| donor_mask[id])
            .collect::<Vec<_>>();
        donors.sort_by(|&a, &b| {
            let ka = (self.usage[a] as f64).ln() - (-uniforms[a].ln()).ln();
            let kb = (self.usage[b] as f64).ln() - (-uniforms[b].ln()).ln();
            kb.total_cmp(&ka).then(a.cmp(&b))
        });
        donors.truncate(count);
        let targets = (0..self.k)
            .filter(|&id| unused[id])
            .take(count)
            .collect::<Vec<_>>();
        donors.into_iter().zip(targets).collect()
    }

    fn apply_splits(&mut self, pairs: &[(usize, usize)]) {
        let closing = self.epoch + 1 == self.recipe.epoch_rows.len();
        let handover = closing && self.handover_active();
        let cost_without_handover =
            closing && self.recipe.revival == ResolvedRevival::Cost && !handover;
        for &(source, target) in pairs {
            let mut donor = self.centroids[source * self.d..(source + 1) * self.d].to_vec();
            let mut child = donor.clone();
            let norm = axis_norm_f64(&self.removal, source, self.d);
            let mass = self.usage[source] as f64;
            let spread = if norm > 0.0 && mass > 0.0 && norm.is_finite() && mass.is_finite() {
                (2.0 * norm / mass / std::f64::consts::PI).sqrt()
            } else {
                0.0
            };
            for offset in 0..self.d {
                let delta =
                    spread * self.axes[source * self.d + offset] as f64;
                donor[offset] = (self.centroids[source * self.d + offset] as f64 - delta) as f32;
                child[offset] = (self.centroids[source * self.d + offset] as f64 + delta) as f32;
            }
            if donor == child {
                child[0] = next_up(child[0]);
            }
            let half_usage = self.usage[source] / 2.0;
            self.usage[source] = half_usage;
            self.usage[target] = half_usage;
            self.centroids[source * self.d..(source + 1) * self.d].copy_from_slice(&donor);
            self.centroids[target * self.d..(target + 1) * self.d].copy_from_slice(&child);

            if !self.removal.is_empty() {
                for offset in 0..=self.d {
                    let donor_index = source * (self.d + 1) + offset;
                    self.removal[donor_index] /= 2.0;
                    self.removal[target * (self.d + 1) + offset] =
                        self.removal[donor_index];
                }
                self.axes.copy_within(
                    source * self.d..(source + 1) * self.d,
                    target * self.d,
                );
            }
            if cost_without_handover {
                if let Some(pass_sums) = self.pass_sums.as_mut() {
                    pass_sums[source * self.d..(source + 1) * self.d].fill(0.0);
                    pass_sums[target * self.d..(target + 1) * self.d].fill(0.0);
                }
                self.pass_counts[source] = 0.0;
                self.pass_counts[target] = 0.0;
            }
            if handover {
                self.moved_at[target] = self.done_in_closing as i64;
                self.splits.push(SplitEvent {
                    target,
                    source,
                    born: self.done_in_closing,
                });
            }
            self.n_splits += 1;
        }
    }

    fn close_handover(&mut self, order: &[usize]) -> (usize, usize) {
        let mut stale = vec![false; self.n];
        let mut rebuild = vec![false; self.k];
        let mut searched = Vec::new();
        let mut second_nearest = 0;
        let mut rank_of = vec![usize::MAX; self.n];

        for (rank, &row) in order.iter().enumerate() {
            rank_of[row] = rank;
            let label = self.labels[row] as usize;
            if (rank as i64) < self.moved_at[label] {
                stale[row] = true;
                let second = self.second_labels[row];
                if second >= 0 && self.moved_at[second as usize] <= rank as i64 {
                    self.labels[row] = second;
                    second_nearest += 1;
                } else {
                    searched.push(row);
                }
            }
        }

        if !searched.is_empty() {
            let readout = if self.config.spherical {
                normalized_copy(&self.centroids, self.d)
            } else {
                self.centroids.clone()
            };
            let norms = if self.config.spherical {
                vec![0.0; self.k]
            } else {
                centroid_norms(&readout, self.d)
            };
            for chunk in searched.chunks(65_536) {
                let result = assign_indices(
                    self.x,
                    self.d,
                    &readout,
                    &norms,
                    chunk,
                    self.config.spherical,
                    None,
                );
                for (&row, assigned) in chunk.iter().zip(result.rows) {
                    self.labels[row] = assigned.label as i32;
                }
            }
        }

        for &row in order {
            if stale[row] {
                rebuild[self.labels[row] as usize] = true;
                continue;
            }
            let original = self.labels[row] as usize;
            let rank = rank_of[row];
            let event = self
                .splits
                .iter()
                .filter(|event| event.source == original && event.born > rank)
                .min_by_key(|event| event.born);
            if let Some(event) = event {
                if self.moved_at[event.target] == event.born as i64 {
                    let child = event.target;
                    let own = original;
                    let own_distance = squared_distance_f64(
                        &self.x[row * self.d..(row + 1) * self.d],
                        &self.centroids[own * self.d..(own + 1) * self.d],
                    );
                    let child_distance = squared_distance_f64(
                        &self.x[row * self.d..(row + 1) * self.d],
                        &self.centroids[child * self.d..(child + 1) * self.d],
                    );
                    if child_distance < own_distance
                        || (child_distance == own_distance && child < own)
                    {
                        self.labels[row] = child as i32;
                    }
                }
            }
        }

        for event in &self.splits {
            rebuild[event.source] = true;
            rebuild[event.target] = true;
        }
        for &row in order {
            if stale[row] {
                rebuild[self.labels[row] as usize] = true;
            }
        }

        if let Some(pass_sums) = self.pass_sums.as_mut() {
            for (label, &needed) in rebuild.iter().enumerate() {
                if needed {
                    pass_sums[label * self.d..(label + 1) * self.d].fill(0.0);
                    self.pass_counts[label] = 0.0;
                }
            }
            for &row in order {
                let label = self.labels[row] as usize;
                if !rebuild[label] {
                    continue;
                }
                let point = &self.x[row * self.d..(row + 1) * self.d];
                for (sum, &value) in
                    pass_sums[label * self.d..(label + 1) * self.d].iter_mut().zip(point)
                {
                    *sum += value;
                }
                self.pass_counts[label] += 1.0;
            }
        }
        (second_nearest, searched.len())
    }

    fn finalize_centroids(&self) -> Vec<f32> {
        let mut result = self.centroids.clone();
        if let Some(pass_sums) = self.pass_sums.as_ref() {
            for label in 0..self.k {
                let count = self.pass_counts[label];
                if count > 0.0 {
                    for offset in 0..self.d {
                        result[label * self.d + offset] =
                            (pass_sums[label * self.d + offset] as f64 / count) as f32;
                    }
                }
            }
        }
        if self.config.spherical {
            normalize_rows(&mut result, self.d);
        }
        result
    }
}

fn axis_norm_f32(removal: &[f32], label: usize, d: usize) -> f32 {
    let mut norm2 = 0.0_f32;
    for offset in 0..d {
        let value = removal[label * (d + 1) + offset];
        norm2 += value * value;
    }
    norm2.sqrt()
}

fn axis_norm_f64(removal: &[f32], label: usize, d: usize) -> f64 {
    let mut norm2 = 0.0_f64;
    for offset in 0..d {
        let value = removal[label * (d + 1) + offset] as f64;
        norm2 += value * value;
    }
    norm2.sqrt()
}

fn normalized_copy(source: &[f32], d: usize) -> Vec<f32> {
    let mut output = source.to_vec();
    normalize_rows(&mut output, d);
    output
}

fn normalize_rows(values: &mut [f32], d: usize) {
    for row in values.chunks_exact_mut(d) {
        normalize_row_in_place(row);
    }
}

fn normalize_row_in_place(row: &mut [f32]) {
    let maximum = row.iter().fold(0.0_f32, |best, value| best.max(value.abs()));
    if maximum > 0.0 {
        for value in row.iter_mut() {
            *value /= maximum;
        }
    }
    let mut norm2 = 0.0_f32;
    for &value in row.iter() {
        norm2 += value * value;
    }
    let norm = norm2.sqrt();
    if norm > 0.0 {
        for value in row.iter_mut() {
            *value /= norm;
        }
    }
}

fn squared_distance_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let delta = x as f64 - y as f64;
            delta * delta
        })
        .sum()
}

fn next_up(value: f32) -> f32 {
    if value.is_nan() || value == f32::INFINITY {
        return f32::MAX;
    }
    if value == -f32::INFINITY {
        return -f32::MAX;
    }
    if value == 0.0 {
        return f32::from_bits(1);
    }
    if value > 0.0 {
        f32::from_bits(value.to_bits() + 1)
    } else {
        f32::from_bits(value.to_bits() - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clustered_data() -> Vec<f32> {
        let centers = [
            [-10.0, -10.0, -10.0],
            [-10.0, 10.0, 10.0],
            [10.0, -10.0, 10.0],
            [10.0, 10.0, -10.0],
        ];
        let mut data = Vec::new();
        for i in 0..1600 {
            let center = centers[i % centers.len()];
            for j in 0..3 {
                data.push(center[j] + ((i * 17 + j * 29) % 7) as f32 * 0.03);
            }
        }
        data
    }

    #[test]
    fn finds_four_separated_clusters() {
        let data = clustered_data();
        let config = Config {
            nepochs: 2.0,
            batch_size: Some(256),
            alpha0: Some(0.5),
            seed: 3,
            ..Config::default()
        };
        let mut model = Emeans::new(3, 4, config).unwrap();
        let mut init = Vec::new();
        for row in 0..4 {
            init.extend_from_slice(&data[row * 3..row * 3 + 3]);
        }
        let result = model.train_with_centroids(&data, Some(&init)).unwrap();
        let distances = result
            .labels
            .iter()
            .zip(data.chunks_exact(3))
            .map(|(&label, point)| {
                let c = &result.centroids[label as usize * 3..label as usize * 3 + 3];
                squared_distance_f64(point, c)
            })
            .sum::<f64>()
            / 1600.0;
        assert!(distances < 0.02, "MSE was {distances}");
        assert_eq!(result.labels.iter().collect::<std::collections::HashSet<_>>().len(), 4);
    }

    #[test]
    fn training_is_deterministic() {
        let data = clustered_data();
        let make = || {
            let mut model = Emeans::new(
                3,
                4,
                Config {
                    nepochs: 2.0,
                    seed: 9,
                    batch_size: Some(128),
                    alpha0: Some(0.4),
                    ..Config::default()
                },
            )
            .unwrap();
            model.train(&data).unwrap()
        };
        let a = make();
        let b = make();
        assert_eq!(a.centroids, b.centroids);
        assert_eq!(a.labels, b.labels);
    }

    #[test]
    fn spherical_training_returns_unit_centroids() {
        let mut data = Vec::new();
        for i in 0..600 {
            let angle = i as f32 * 0.01;
            data.extend_from_slice(&[angle.cos(), angle.sin(), 0.0]);
        }
        let mut model = Emeans::new(
            3,
            3,
            Config {
                nepochs: 2.0,
                spherical: true,
                batch_size: Some(64),
                alpha0: Some(0.3),
                ..Config::default()
            },
        )
        .unwrap();
        let result = model.train(&data).unwrap();
        for centroid in result.centroids.chunks_exact(3) {
            let norm = centroid.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn closing_handover_repairs_last_pass_rows() {
        let n = 20_000;
        let d = 8;
        let k = 64;
        let mut rng = Rng::new(12);
        let centers = (0..k * d)
            .map(|_| (rng.normal() * 4.0) as f32)
            .collect::<Vec<_>>();
        let mut x = Vec::with_capacity(n * d);
        for _ in 0..n {
            let label = (rng.next_u64() as usize) % k;
            for offset in 0..d {
                x.push(centers[label * d + offset] + rng.normal() as f32);
            }
        }
        let mut init_rows = (0..n).collect::<Vec<_>>();
        rng.shuffle(&mut init_rows);
        let mut init = Vec::with_capacity(k * d);
        for &row in &init_rows[..k] {
            init.extend_from_slice(&x[row * d..(row + 1) * d]);
        }
        let mut model = Emeans::new(
            d,
            k,
            Config {
                nepochs: 1.0,
                batch_size: Some(500),
                alpha0: Some(0.2),
                seed: 12,
                ..Config::default()
            },
        )
        .unwrap();
        let result = model.train_with_centroids(&x, Some(&init)).unwrap();
        assert!(
            result.handover_second_nearest + result.handover_searched > 0,
            "the fixture should revive a centroid during the closing pass"
        );
        for (label, centroid) in result.centroids.chunks_exact(d).enumerate() {
            assert_eq!(centroid.len(), d, "centroid {label} has the wrong width");
            assert!(centroid.iter().all(|value| value.is_finite()));
        }
    }
}
