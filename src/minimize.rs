//! Limited-memory BFGS with a bounded step.

use std::collections::VecDeque;

use crate::energy::{dot, sub, total, Energy, Mode, Terms, V3};

const MEMORY: usize = 10;
const MARGIN: f64 = 2.0; // Angstrom; pairs this far beyond the cutoff are listed too
const ENOUGH: f64 = 1e-4; // the part of the expected decrease that a step must reach

pub struct Outcome {
    pub x: Vec<V3>,
    pub terms: Terms,
    pub steps: usize,
    pub gradient: f64, // root mean square over the free coordinates
}

/// Go downhill until the gradient is below `tolerance` (kcal/mol/A) or no step helps. No atom
/// moves more than `reach` Angstrom in a step, which keeps strained starts under control.
pub fn minimize(
    field: &Energy,
    start: &[V3],
    free: &[bool],
    mode: Mode,
    max_steps: usize,
    tolerance: f64,
    reach: f64,
) -> Outcome {
    let moving: Vec<usize> = (0..start.len()).filter(|&i| free[i]).collect();
    let count = (3 * moving.len()).max(1) as f64;
    let mut list = List { field, free, at: Vec::new(), pairs: Vec::new() };
    let mut x = start.to_vec();
    let (mut terms, mut g) = list.compute(&x, mode, &moving);
    let mut past: VecDeque<(Vec<V3>, Vec<V3>, f64)> = VecDeque::new();
    let mut steps = 0;
    while steps < max_steps && (product(&g, &g) / count).sqrt() > tolerance {
        let mut way = direction(&g, &past);
        let mut slope = product(&way, &g);
        if slope >= 0.0 {
            past.clear();
            way = direction(&g, &past);
            slope = product(&way, &g);
        }
        let longest = way.iter().map(|d| dot(*d, *d)).fold(0.0, f64::max).sqrt();
        // without a history the length of the gradient means nothing
        let first = if past.is_empty() { 0.02 / longest } else { 1.0 };
        let mut size = f64::min(first, reach / longest);
        let before = total(&terms);
        let mut found = None;
        for _ in 0..20 {
            let mut next = x.clone();
            for (&i, d) in moving.iter().zip(&way) {
                for k in 0..3 {
                    next[i][k] += size * d[k];
                }
            }
            let (e, gradient) = list.compute(&next, mode, &moving);
            if total(&e) <= before + ENOUGH * size * slope {
                found = Some((next, e, gradient));
                break;
            }
            size *= 0.3;
        }
        let Some((next, e, gradient)) = found else {
            if past.is_empty() {
                break;
            }
            past.clear(); // once more, straight down
            continue;
        };
        steps += 1;
        let s: Vec<V3> = moving.iter().map(|&i| sub(next[i], x[i])).collect();
        let y: Vec<V3> = gradient.iter().zip(&g).map(|(a, b)| sub(*a, *b)).collect();
        let curvature = product(&s, &y);
        if curvature > 1e-10 * product(&y, &y).sqrt() * product(&s, &s).sqrt() {
            past.push_back((s, y, 1.0 / curvature));
            if past.len() > MEMORY {
                past.pop_front();
            }
        }
        (x, terms, g) = (next, e, gradient);
    }
    Outcome { x, terms, steps, gradient: (product(&g, &g) / count).sqrt() }
}

/// The energy with a list of pairs that is renewed when atoms have moved far enough.
struct List<'a> {
    field: &'a Energy,
    free: &'a [bool],
    at: Vec<V3>,
    pairs: Vec<(u32, u32)>,
}

impl List<'_> {
    fn compute(&mut self, x: &[V3], mode: Mode, moving: &[usize]) -> (Terms, Vec<V3>) {
        let far = |&i: &usize| {
            let d = sub(x[i], self.at[i]);
            dot(d, d) > (MARGIN / 2.0).powi(2)
        };
        if self.at.is_empty() || moving.iter().any(far) {
            self.pairs = self.field.neighbors(x, self.free, MARGIN);
            self.at = x.to_vec();
        }
        let mut g = vec![[0.0; 3]; x.len()];
        let terms = self.field.compute(x, &self.pairs, mode, &mut g);
        (terms, moving.iter().map(|&i| g[i]).collect())
    }
}

fn product(a: &[V3], b: &[V3]) -> f64 {
    a.iter().zip(b).map(|(a, b)| dot(*a, *b)).sum()
}

/// Minus the gradient times the approximate inverse Hessian.
fn direction(g: &[V3], past: &VecDeque<(Vec<V3>, Vec<V3>, f64)>) -> Vec<V3> {
    let mut q: Vec<V3> = g.iter().map(|v| v.map(|c| -c)).collect();
    let shift = |q: &mut Vec<V3>, scale: f64, by: &[V3]| {
        for (q, v) in q.iter_mut().zip(by) {
            for k in 0..3 {
                q[k] += scale * v[k];
            }
        }
    };
    let mut weights = Vec::with_capacity(past.len());
    for (s, y, rho) in past.iter().rev() {
        let a = rho * product(s, &q);
        shift(&mut q, -a, y);
        weights.push(a);
    }
    if let Some((_, y, rho)) = past.back() {
        let scale = 1.0 / (rho * product(y, y));
        q.iter_mut().for_each(|v| *v = v.map(|c| c * scale));
    }
    for ((s, y, rho), a) in past.iter().zip(weights.into_iter().rev()) {
        let b = rho * product(y, &q);
        shift(&mut q, a - b, s);
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::energy::{Angle, Bond};

    #[test]
    fn finds_the_shape_of_water_and_leaves_fixed_atoms() {
        let bond = |j| Bond { atoms: [0, j], k: 450.0, r0: 0.9572 };
        let angle = Angle { atoms: [1, 0, 2], k: 55.0, theta0: 1.824 };
        let field =
            Energy { bonds: vec![bond(1), bond(2)], angles: vec![angle], ..Energy::default() };
        let start = [[0.0, 0.0, 0.0], [3.0, 0.1, 0.0], [0.2, -2.0, 0.4]];
        let mode = Mode { soft: 0.0, guards: false };
        let out = minimize(&field, &start, &[false, true, true], mode, 500, 1e-6, 0.2);
        assert!(total(&out.terms) < 1e-9 && out.gradient < 1e-6);
        assert_eq!(out.x[0], start[0]);
    }
}
