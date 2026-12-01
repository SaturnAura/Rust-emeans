use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RowAssignment {
    pub label: usize,
    pub distance: f32,
    pub second_label: usize,
    pub second_distance: f32,
    /// Projection of x-c(label) on the label's Oja axis. Used to build
    /// removal statistics without another random pass over the rows.
    pub axis_projection: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct AssignmentBatch {
    pub rows: Vec<RowAssignment>,
    pub objective: f64,
}

pub(crate) fn centroid_norms(centroids: &[f32], d: usize) -> Vec<f32> {
    centroids
        .par_chunks_exact(d)
        .map(|row| row.iter().fold(0.0, |sum, &value| sum + value * value))
        .collect()
}

pub(crate) fn assign_indices(
    x: &[f32],
    d: usize,
    centroids: &[f32],
    centroid_norms: &[f32],
    rows: &[usize],
    spherical: bool,
    axes: Option<&[f32]>,
) -> AssignmentBatch {
    assert_eq!(centroids.len(), centroid_norms.len() * d);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe {
                assign_rows_avx2(
                    x,
                    d,
                    centroids,
                    centroid_norms,
                    rows,
                    spherical,
                    axes,
                )
            };
        }
    }
    assign_rows_with_dot(
        x,
        d,
        centroids,
        centroid_norms,
        rows,
        spherical,
        axes,
        dot_scalar,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn assign_rows_avx2(
    x: &[f32],
    d: usize,
    centroids: &[f32],
    centroid_norms: &[f32],
    rows: &[usize],
    spherical: bool,
    axes: Option<&[f32]>,
) -> AssignmentBatch {
    let output = rows
        .par_iter()
        .map(|&row| {
            let point = &x[row * d..(row + 1) * d];
            let mut best_score = f32::NEG_INFINITY;
            let mut second_score = f32::NEG_INFINITY;
            let mut best_label = usize::MAX;
            let mut second_label = usize::MAX;
            for (label, centroid) in centroids.chunks_exact(d).enumerate() {
                let product = dot_avx2_fma(point, centroid);
                let score = if spherical {
                    product
                } else {
                    product - 0.5 * centroid_norms[label]
                };
                let better = score > best_score || (score == best_score && label < best_label);
                if better {
                    second_score = best_score;
                    second_label = best_label;
                    best_score = score;
                    best_label = label;
                } else if score > second_score
                    || (score == second_score && label < second_label)
                {
                    second_score = score;
                    second_label = label;
                }
            }

            let point_norm = if spherical {
                0.0
            } else {
                dot_avx2_fma(point, point)
            };
            let distance = if spherical {
                best_score
            } else {
                (point_norm - 2.0 * best_score).max(0.0)
            };
            let second_distance = if spherical {
                second_score
            } else {
                (point_norm - 2.0 * second_score).max(0.0)
            };
            let axis_projection = axes.map_or(0.0, |all_axes| {
                project_difference_avx2_fma(
                    point,
                    &centroids[best_label * d..(best_label + 1) * d],
                    &all_axes[best_label * d..(best_label + 1) * d],
                )
            });
            RowAssignment {
                label: best_label,
                distance,
                second_label: if second_label == usize::MAX {
                    best_label
                } else {
                    second_label
                },
                second_distance: if second_label == usize::MAX {
                    distance
                } else {
                    second_distance
                },
                axis_projection,
            }
        })
        .collect::<Vec<_>>();
    let objective = output
        .iter()
        .map(|row| {
            if spherical {
                2.0 - 2.0 * row.distance as f64
            } else {
                row.distance as f64
            }
        })
        .sum();
    AssignmentBatch {
        rows: output,
        objective,
    }
}

fn assign_rows_with_dot<F>(
    x: &[f32],
    d: usize,
    centroids: &[f32],
    centroid_norms: &[f32],
    rows: &[usize],
    spherical: bool,
    axes: Option<&[f32]>,
    dot: F,
) -> AssignmentBatch
where
    F: Fn(&[f32], &[f32]) -> f32 + Sync,
{
    let output = rows
        .par_iter()
        .map(|&row| {
            let point = &x[row * d..(row + 1) * d];
            let mut best_score = f32::NEG_INFINITY;
            let mut second_score = f32::NEG_INFINITY;
            let mut best_label = usize::MAX;
            let mut second_label = usize::MAX;
            for (label, centroid) in centroids.chunks_exact(d).enumerate() {
                let product = dot(point, centroid);
                let score = if spherical {
                    product
                } else {
                    product - 0.5 * centroid_norms[label]
                };
                let better = score > best_score || (score == best_score && label < best_label);
                if better {
                    second_score = best_score;
                    second_label = best_label;
                    best_score = score;
                    best_label = label;
                } else if score > second_score
                    || (score == second_score && label < second_label)
                {
                    second_score = score;
                    second_label = label;
                }
            }

            let point_norm = if spherical {
                0.0
            } else {
                dot(point, point)
            };
            let distance = if spherical {
                best_score
            } else {
                (point_norm - 2.0 * best_score).max(0.0)
            };
            let second_distance = if spherical {
                second_score
            } else {
                (point_norm - 2.0 * second_score).max(0.0)
            };
            let axis_projection = axes.map_or(0.0, |all_axes| {
                let centroid = &centroids[best_label * d..(best_label + 1) * d];
                let axis = &all_axes[best_label * d..(best_label + 1) * d];
                project_difference(point, centroid, axis)
            });

            RowAssignment {
                label: best_label,
                distance,
                second_label: if second_label == usize::MAX {
                    best_label
                } else {
                    second_label
                },
                second_distance: if second_label == usize::MAX {
                    distance
                } else {
                    second_distance
                },
                axis_projection,
            }
        })
        .collect::<Vec<_>>();
    let objective = output
        .iter()
        .map(|row| {
            if spherical {
                2.0 - 2.0 * row.distance as f64
            } else {
                row.distance as f64
            }
        })
        .sum();
    AssignmentBatch {
        rows: output,
        objective,
    }
}

pub(crate) fn assign_contiguous(
    x: &[f32],
    d: usize,
    centroids: &[f32],
    spherical: bool,
) -> Vec<RowAssignment> {
    let norms = if spherical {
        vec![0.0; centroids.len() / d]
    } else {
        centroid_norms(centroids, d)
    };
    let rows = (0..x.len() / d).collect::<Vec<_>>();
    assign_indices(
        x,
        d,
        centroids,
        &norms,
        &rows,
        spherical,
        None,
    )
    .rows
}

fn project_difference(point: &[f32], centroid: &[f32], axis: &[f32]) -> f32 {
    let dot = point
        .iter()
        .zip(centroid)
        .zip(axis)
        .fold(0.0, |sum, ((&x, &c), &a)| sum + (x - c) * a);
    dot
}

#[inline]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0, |sum, (&x, &y)| sum + x * y)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    let mut accum0 = _mm256_setzero_ps();
    let mut accum1 = _mm256_setzero_ps();
    let mut accum2 = _mm256_setzero_ps();
    let mut accum3 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= a.len() {
        let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
        let a1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let b1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        let a2 = _mm256_loadu_ps(a.as_ptr().add(i + 16));
        let b2 = _mm256_loadu_ps(b.as_ptr().add(i + 16));
        let a3 = _mm256_loadu_ps(a.as_ptr().add(i + 24));
        let b3 = _mm256_loadu_ps(b.as_ptr().add(i + 24));
        accum0 = _mm256_fmadd_ps(a0, b0, accum0);
        accum1 = _mm256_fmadd_ps(a1, b1, accum1);
        accum2 = _mm256_fmadd_ps(a2, b2, accum2);
        accum3 = _mm256_fmadd_ps(a3, b3, accum3);
        i += 32;
    }
    while i + 8 <= a.len() {
        let av = _mm256_loadu_ps(a.as_ptr().add(i));
        let bv = _mm256_loadu_ps(b.as_ptr().add(i));
        accum0 = _mm256_fmadd_ps(av, bv, accum0);
        i += 8;
    }
    accum0 = _mm256_add_ps(_mm256_add_ps(accum0, accum1), _mm256_add_ps(accum2, accum3));
    let mut lanes = [0.0_f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), accum0);
    let mut sum = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
    while i < a.len() {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn project_difference_avx2_fma(
    point: &[f32],
    centroid: &[f32],
    axis: &[f32],
) -> f32 {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };

    let mut accum = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= point.len() {
        let p = _mm256_loadu_ps(point.as_ptr().add(i));
        let c = _mm256_loadu_ps(centroid.as_ptr().add(i));
        let a = _mm256_loadu_ps(axis.as_ptr().add(i));
        accum = _mm256_fmadd_ps(_mm256_sub_ps(p, c), a, accum);
        i += 8;
    }
    let mut lanes = [0.0_f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), accum);
    let mut sum = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
    while i < point.len() {
        sum += (*point.get_unchecked(i) - *centroid.get_unchecked(i))
            * *axis.get_unchecked(i);
        i += 1;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_two_uses_lower_label_for_ties() {
        let x = [0.0, 0.0];
        let c = [1.0, 0.0, 1.0, 0.0, 2.0, 0.0];
        let norms = centroid_norms(&c, 2);
        let result = assign_indices(&x, 2, &c, &norms, &[0], false, None);
        assert_eq!(result.rows[0].label, 0);
        assert_eq!(result.rows[0].second_label, 1);
        assert_eq!(result.rows[0].distance, 1.0);
    }

    #[test]
    fn score_assignment_matches_brute_force_l2() {
        let d = 7;
        let x: Vec<f32> = (0..50 * d)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0)
            .collect();
        let c: Vec<f32> = (0..9 * d)
            .map(|i| ((i * 19 % 89) as f32 - 44.0) / 11.0)
            .collect();
        let norms = centroid_norms(&c, d);
        let rows = (0..50).collect::<Vec<_>>();
        let result = assign_indices(&x, d, &c, &norms, &rows, false, None);
        for (row, got) in result.rows.iter().enumerate() {
            let expected = (0..9)
                .min_by(|&a, &b| {
                    let da: f32 = (0..d)
                        .map(|j| (x[row * d + j] - c[a * d + j]).powi(2))
                        .sum();
                    let db: f32 = (0..d)
                        .map(|j| (x[row * d + j] - c[b * d + j]).powi(2))
                        .sum();
                    da.total_cmp(&db)
                })
                .unwrap();
            assert_eq!(got.label, expected);
        }
    }
}
