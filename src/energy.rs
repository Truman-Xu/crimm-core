//! The energy of a molecular system and its gradient, in kcal/mol and Angstrom.
//!
//! The functional forms are those of CHARMM and Amber. Terms among fixed atoms only are left out
//! when the energy is prepared, so the cost depends on the part that moves.

use crate::grid::Grid;

pub type V3 = [f64; 3];

pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn add(to: &mut V3, scale: f64, v: V3) {
    for k in 0..3 {
        to[k] += scale * v[k];
    }
}

/// k (r - r0)^2
pub struct Bond {
    pub atoms: [usize; 2],
    pub k: f64,
    pub r0: f64,
}

/// k (theta - theta0)^2, in radians
pub struct Angle {
    pub atoms: [usize; 3],
    pub k: f64,
    pub theta0: f64,
}

/// k (1 + cos(n phi - delta)); for n = 0 it is k (phi - delta)^2
pub struct Torsion {
    pub atoms: [usize; 4],
    pub k: f64,
    pub n: f64,
    pub delta: f64,
}

/// k (volume - floor)^2 while `sign` times the volume of a, b, c seen from the centre is less
/// than `floor` (cubic Angstrom). Keeps the hand of a tetrahedral atom.
pub struct Hand {
    pub atoms: [usize; 4],
    pub k: f64,
    pub sign: f64,
    pub floor: f64,
}

pub struct Cmap {
    pub atoms: [usize; 8],
    pub map: usize,
}

/// k |x - x0|^2
pub struct Anchor {
    pub atom: usize,
    pub k: f64,
    pub at: V3,
}

/// A pair three bonds apart, with values of its own.
pub struct Pair {
    pub atoms: [usize; 2],
    pub charge: f64, // product, with the Coulomb constant
    pub depth: f64,
    pub reach: f64,
}

#[derive(Default)]
pub struct Nonbonded {
    pub charge: Vec<f64>, // times the square root of the Coulomb constant
    pub kind: Vec<usize>,
    pub n_kinds: usize,
    pub depth: Vec<f64>,         // (kinds, kinds)
    pub reach: Vec<f64>,         // distance of the minimum
    pub excluded: Vec<Vec<u32>>, // sorted; pairs three bonds apart included
    pub cutoff: f64,             // infinite: all pairs
    pub switch: f64,
}

pub const TERMS: [&str; 10] = [
    "bond",
    "angle",
    "urey-bradley",
    "dihedral",
    "improper",
    "cmap",
    "lennard-jones",
    "electrostatic",
    "restraint",
    "guard",
];

#[derive(Default)]
pub struct Energy {
    pub bonds: Vec<Bond>,
    pub angles: Vec<Angle>,
    pub urey: Vec<Bond>,
    pub dihedrals: Vec<Torsion>,
    pub impropers: Vec<Torsion>,
    pub cmaps: Vec<Cmap>,
    pub maps: Vec<Spline>,
    pub fourth: Vec<Pair>,
    pub nonbonded: Nonbonded,
    pub anchors: Vec<Anchor>,
    pub held_bonds: Vec<Bond>,
    pub held_angles: Vec<Angle>,
    pub held_torsions: Vec<Torsion>,
    pub guarded_torsions: Vec<Torsion>,
    pub hands: Vec<Hand>,
}

/// What a stage of a minimization uses.
#[derive(Clone, Copy)]
pub struct Mode {
    /// Above 0: Lennard-Jones is finite at any distance and charges are off, so that atoms on top
    /// of each other can pass instead of being shot through their neighbours.
    pub soft: f64,
    pub guards: bool,
}

pub type Terms = [f64; TERMS.len()];

pub fn total(terms: &Terms) -> f64 {
    terms.iter().sum()
}

impl Energy {
    /// Leave out what cannot change when only `free` atoms move.
    pub fn restrict(&mut self, free: &[bool]) {
        let any = |atoms: &[usize]| atoms.iter().any(|&i| free[i]);
        for bonds in [&mut self.bonds, &mut self.urey, &mut self.held_bonds] {
            bonds.retain(|t| any(&t.atoms));
        }
        for angles in [&mut self.angles, &mut self.held_angles] {
            angles.retain(|t| any(&t.atoms));
        }
        for torsions in [
            &mut self.dihedrals,
            &mut self.impropers,
            &mut self.held_torsions,
            &mut self.guarded_torsions,
        ] {
            torsions.retain(|t| any(&t.atoms));
        }
        self.cmaps.retain(|t| any(&t.atoms));
        self.fourth.retain(|t| any(&t.atoms));
        self.hands.retain(|t| any(&t.atoms));
        self.anchors.retain(|t| free[t.atom]);
    }

    /// The energy of each term; the gradient is added to `g`.
    pub fn compute(&self, x: &[V3], pairs: &[(u32, u32)], mode: Mode, g: &mut [V3]) -> Terms {
        let mut e = [0.0; TERMS.len()];
        e[0] = harmonic_bonds(&self.bonds, x, g);
        e[1] = harmonic_angles(&self.angles, x, g);
        e[2] = harmonic_bonds(&self.urey, x, g);
        e[3] = torsions(&self.dihedrals, x, g);
        e[4] = torsions(&self.impropers, x, g);
        e[5] = self.cmaps.iter().map(|t| self.cmap(t, x, g)).sum();
        (e[6], e[7]) = self.pairs(x, pairs, mode.soft, g);
        for t in &self.anchors {
            let d = sub(x[t.atom], t.at);
            e[8] += t.k * dot(d, d);
            add(&mut g[t.atom], 2.0 * t.k, d);
        }
        e[8] += harmonic_bonds(&self.held_bonds, x, g);
        e[8] += harmonic_angles(&self.held_angles, x, g);
        e[8] += torsions(&self.held_torsions, x, g);
        if mode.guards {
            e[9] = torsions(&self.guarded_torsions, x, g);
            e[9] += self.hands.iter().map(|t| hand(t, x, g)).sum::<f64>();
        }
        e
    }

    fn cmap(&self, t: &Cmap, x: &[V3], g: &mut [V3]) -> f64 {
        let (first, second) = t.atoms.split_at(4);
        let first: [usize; 4] = first.try_into().expect("four atoms");
        let second: [usize; 4] = second.try_into().expect("four atoms");
        let (phi, dphi) = torsion(first.map(|i| x[i]));
        let (psi, dpsi) = torsion(second.map(|i| x[i]));
        let (e, slope) = self.maps[t.map].at(phi, psi);
        for k in 0..4 {
            add(&mut g[first[k]], slope[0], dphi[k]);
            add(&mut g[second[k]], slope[1], dpsi[k]);
        }
        e
    }

    fn pairs(&self, x: &[V3], pairs: &[(u32, u32)], soft: f64, g: &mut [V3]) -> (f64, f64) {
        let nb = &self.nonbonded;
        let form = Form::new(nb.cutoff, nb.switch, soft);
        let (mut lj, mut coulomb) = (0.0, 0.0);
        let mut one = |i: usize, j: usize, charge: f64, depth: f64, reach: f64| {
            let d = sub(x[i], x[j]);
            let square = dot(d, d);
            if square >= form.off {
                return;
            }
            // slopes are (dE/dr) / r
            let (e, slope) = form.lennard_jones(square, depth, reach);
            let (c, pull) = if soft > 0.0 { (0.0, 0.0) } else { form.coulomb(square, charge) };
            lj += e;
            coulomb += c;
            add(&mut g[i], slope + pull, d);
            add(&mut g[j], -slope - pull, d);
        };
        for &(i, j) in pairs {
            let (i, j) = (i as usize, j as usize);
            let both = nb.kind[i] * nb.n_kinds + nb.kind[j];
            one(i, j, nb.charge[i] * nb.charge[j], nb.depth[both], nb.reach[both]);
        }
        for t in &self.fourth {
            one(t.atoms[0], t.atoms[1], t.charge, t.depth, t.reach);
        }
        (lj, coulomb)
    }

    /// Pairs within `margin` beyond the cutoff with at least one free atom, without exclusions.
    pub fn neighbors(&self, x: &[V3], free: &[bool], margin: f64) -> Vec<(u32, u32)> {
        let nb = &self.nonbonded;
        let mut out = Vec::new();
        if nb.charge.is_empty() {
            return out;
        }
        let everything: Vec<u32> = (0..x.len() as u32).collect();
        let grid = nb.cutoff.is_finite().then(|| Grid::new(x, nb.cutoff + margin));
        let mut found = Vec::new();
        for i in (0..x.len()).filter(|&i| free[i]) {
            let near = match &grid {
                Some(grid) => {
                    grid.around(&x[i], &mut found);
                    &found
                }
                None => &everything,
            };
            for &j in near {
                let other = j as usize;
                let once = other > i || (other < i && !free[other]);
                if once && nb.excluded[i].binary_search(&j).is_err() {
                    out.push((i as u32, j));
                }
            }
        }
        out
    }
}

/// The nonbonded functions. With a cutoff, Lennard-Jones is switched off as with CHARMM's VSWITCH
/// and charges as with FSHIFT; both have a continuous force.
struct Form {
    off: f64, // squares of the distances
    on: f64,
    scale: f64,
    shift: f64, // 1 / cutoff
    soft: f64,
}

impl Form {
    fn new(cutoff: f64, switch: f64, soft: f64) -> Self {
        let (off, on) = (cutoff * cutoff, switch * switch);
        let shift = if cutoff.is_finite() { 1.0 / cutoff } else { 0.0 };
        Form { off, on, scale: 1.0 / (off - on).powi(3), shift, soft }
    }

    fn lennard_jones(&self, square: f64, depth: f64, reach: f64) -> (f64, f64) {
        if depth == 0.0 {
            return (0.0, 0.0);
        }
        let r6 = square.powi(3);
        let top = reach.powi(6);
        let x = top / (r6 + self.soft * top).max(1e-30);
        let mut e = depth * x * (x - 2.0);
        // dx/dr / r = -6 r^4 x^2 / top
        let mut slope = -12.0 * depth * (x - 1.0) * x * x * square * square / top;
        if square > self.on && self.off.is_finite() {
            let left = self.off - square;
            let switch = left * left * (self.off + 2.0 * square - 3.0 * self.on) * self.scale;
            let change = 12.0 * left * (self.on - square) * self.scale;
            slope = slope * switch + e * change;
            e *= switch;
        }
        (e, slope)
    }

    fn coulomb(&self, square: f64, charge: f64) -> (f64, f64) {
        let r = square.max(1e-12).sqrt();
        let left = 1.0 - r * self.shift;
        let slope = -charge * (1.0 / square.max(1e-12) - self.shift * self.shift) / r;
        (charge / r * left * left, slope)
    }
}

fn harmonic_bonds(terms: &[Bond], x: &[V3], g: &mut [V3]) -> f64 {
    let mut e = 0.0;
    for t in terms {
        let [i, j] = t.atoms;
        let d = sub(x[i], x[j]);
        let r = dot(d, d).sqrt().max(1e-8);
        let off = r - t.r0;
        e += t.k * off * off;
        let slope = 2.0 * t.k * off / r;
        add(&mut g[i], slope, d);
        add(&mut g[j], -slope, d);
    }
    e
}

fn harmonic_angles(terms: &[Angle], x: &[V3], g: &mut [V3]) -> f64 {
    let mut e = 0.0;
    for t in terms {
        let [i, j, k] = t.atoms;
        let (a, b) = (sub(x[i], x[j]), sub(x[k], x[j]));
        let (aa, bb) = (dot(a, a).max(1e-12), dot(b, b).max(1e-12));
        let ab = (aa * bb).sqrt();
        let cosine = (dot(a, b) / ab).clamp(-1.0, 1.0);
        let off = cosine.acos() - t.theta0;
        e += t.k * off * off;
        // a straight angle has no direction to bend; the floor keeps the force finite
        let slope = -2.0 * t.k * off / (1.0 - cosine * cosine).max(1e-8).sqrt();
        let mut da = [0.0; 3];
        add(&mut da, slope / ab, b);
        add(&mut da, -slope * cosine / aa, a);
        let mut db = [0.0; 3];
        add(&mut db, slope / ab, a);
        add(&mut db, -slope * cosine / bb, b);
        add(&mut g[i], 1.0, da);
        add(&mut g[k], 1.0, db);
        add(&mut g[j], -1.0, da);
        add(&mut g[j], -1.0, db);
    }
    e
}

/// A dihedral angle and its gradient (Blondel and Karplus, 1996).
pub fn torsion(p: [V3; 4]) -> (f64, [V3; 4]) {
    let (f, axis, h) = (sub(p[0], p[1]), sub(p[1], p[2]), sub(p[3], p[2]));
    let (a, b) = (cross(f, axis), cross(h, axis));
    let (aa, bb) = (dot(a, a).max(1e-6), dot(b, b).max(1e-6));
    let length = dot(axis, axis).max(1e-12).sqrt();
    let angle = (dot(cross(b, a), axis) / length).atan2(dot(a, b));
    let (fa, hb) = (dot(f, axis) / (aa * length), dot(h, axis) / (bb * length));
    let mut out = [[0.0; 3]; 4];
    add(&mut out[0], -length / aa, a);
    add(&mut out[1], length / aa + fa, a);
    add(&mut out[1], -hb, b);
    add(&mut out[2], -fa, a);
    add(&mut out[2], hb - length / bb, b);
    add(&mut out[3], length / bb, b);
    (angle, out)
}

fn torsions(terms: &[Torsion], x: &[V3], g: &mut [V3]) -> f64 {
    use std::f64::consts::{PI, TAU};
    let mut e = 0.0;
    for t in terms {
        let (phi, d) = torsion(t.atoms.map(|i| x[i]));
        let slope = if t.n > 0.0 {
            let (sine, cosine) = (t.n * phi - t.delta).sin_cos();
            e += t.k * (1.0 + cosine);
            -t.k * t.n * sine
        } else {
            let off = (phi - t.delta + PI).rem_euclid(TAU) - PI;
            e += t.k * off * off;
            2.0 * t.k * off
        };
        for (i, d) in t.atoms.into_iter().zip(d) {
            add(&mut g[i], slope, d);
        }
    }
    e
}

fn hand(t: &Hand, x: &[V3], g: &mut [V3]) -> f64 {
    let [o, a, b, c] = t.atoms;
    let (u, v, w) = (sub(x[a], x[o]), sub(x[b], x[o]), sub(x[c], x[o]));
    let short = t.floor - t.sign * dot(u, cross(v, w));
    if short <= 0.0 {
        return 0.0;
    }
    let slope = -2.0 * t.k * short * t.sign;
    for (atom, d) in [(a, cross(v, w)), (b, cross(w, u)), (c, cross(u, v))] {
        add(&mut g[atom], slope, d);
        add(&mut g[o], -slope, d);
    }
    t.k * short * short
}

/// A periodic map over two dihedrals, interpolated by bicubic splines.
pub struct Spline {
    n: usize,
    /// value, slopes along phi and psi (per step), and the mixed one, at each point
    nodes: Vec<[f64; 4]>,
}

impl Spline {
    /// `values` start at -180 degrees and vary psi fastest.
    pub fn new(values: &[f64], n: usize) -> Self {
        let along = |values: &[f64], phi: bool| {
            let mut out = vec![0.0; n * n];
            for line in 0..n {
                let at = |i: usize| if phi { i * n + line } else { line * n + i };
                let y: Vec<f64> = (0..n).map(|i| values[at(i)]).collect();
                for (i, d) in periodic_slopes(&y).into_iter().enumerate() {
                    out[at(i)] = d;
                }
            }
            out
        };
        let (phi, psi) = (along(values, true), along(values, false));
        let mixed = along(&phi, false);
        let nodes = (0..n * n).map(|i| [values[i], phi[i], psi[i], mixed[i]]).collect();
        Spline { n, nodes }
    }

    /// The energy and its slopes at two angles in radians.
    fn at(&self, phi: f64, psi: f64) -> (f64, [f64; 2]) {
        use std::f64::consts::{PI, TAU};
        let steps = self.n as f64 / TAU;
        let place = |angle: f64| {
            let t = (angle + PI).rem_euclid(TAU) * steps;
            let cell = (t.floor() as usize).min(self.n - 1);
            (cell, t - cell as f64)
        };
        let ((i, t), (j, u)) = (place(phi), place(psi));
        let (a, da) = hermite(t);
        let (b, db) = hermite(u);
        let (mut e, mut slope) = (0.0, [0.0; 2]);
        for p in 0..2 {
            for q in 0..2 {
                let node = self.nodes[(i + p) % self.n * self.n + (j + q) % self.n];
                for (k, value) in node.into_iter().enumerate() {
                    let (r, s) = (p + 2 * (k & 1), q + 2 * (k >> 1));
                    e += value * a[r] * b[s];
                    slope[0] += value * da[r] * b[s];
                    slope[1] += value * a[r] * db[s];
                }
            }
        }
        (e, slope.map(|d| d * steps))
    }
}

/// Weights of the values at 0 and 1 and of the slopes there, and their derivatives.
fn hermite(t: f64) -> ([f64; 4], [f64; 4]) {
    let (t2, t3) = (t * t, t * t * t);
    (
        [2.0 * t3 - 3.0 * t2 + 1.0, 3.0 * t2 - 2.0 * t3, t3 - 2.0 * t2 + t, t3 - t2],
        [6.0 * (t2 - t), 6.0 * (t - t2), 3.0 * t2 - 4.0 * t + 1.0, 3.0 * t2 - 2.0 * t],
    )
}

/// Slopes of the periodic cubic spline through equally spaced values: the solution of
/// d[i-1] + 4 d[i] + d[i+1] = 3 (y[i+1] - y[i-1]), found by iteration, which halves the error
/// each time.
fn periodic_slopes(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut d = vec![0.0; n];
    for _ in 0..60 {
        for i in 0..n {
            let (before, after) = ((i + n - 1) % n, (i + 1) % n);
            d[i] = (3.0 * (y[after] - y[before]) - d[before] - d[after]) / 4.0;
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scatter(n: usize) -> Vec<V3> {
        (0..n).map(|i| [17.0, 31.0, 47.0].map(|p| 2.5 * (i as f64 * p + p).sin())).collect()
    }

    /// One of each term over eight atoms.
    fn everything(cutoff: f64) -> Energy {
        let values: Vec<f64> = (0..576).map(|i| ((i * 7919) % 101) as f64 / 25.0).collect();
        let torsion = |n: f64| Torsion { atoms: [0, 1, 2, 3], k: 1.3, n, delta: 0.7 };
        Energy {
            bonds: vec![Bond { atoms: [0, 1], k: 300.0, r0: 1.5 }],
            angles: vec![Angle { atoms: [1, 2, 3], k: 50.0, theta0: 1.9 }],
            dihedrals: vec![torsion(3.0)],
            impropers: vec![torsion(0.0)],
            cmaps: vec![Cmap { atoms: [0, 1, 2, 3, 4, 5, 6, 7], map: 0 }],
            maps: vec![Spline::new(&values, 24)],
            fourth: vec![Pair { atoms: [0, 3], charge: 20.0, depth: 0.1, reach: 3.0 }],
            nonbonded: Nonbonded {
                charge: (0..8).map(|i| if i % 2 == 0 { 5.0 } else { -4.0 }).collect(),
                kind: vec![0; 8],
                n_kinds: 1,
                depth: vec![0.1],
                reach: vec![3.5],
                excluded: vec![vec![3], vec![], vec![], vec![0], vec![], vec![], vec![], vec![]],
                cutoff,
                switch: cutoff - 2.0,
            },
            anchors: vec![Anchor { atom: 5, k: 2.0, at: [1.0, 1.0, 1.0] }],
            hands: [1.0, -1.0]
                .map(|sign| Hand { atoms: [4, 5, 6, 7], k: 3.0, sign, floor: 1.5 })
                .into(),
            ..Energy::default()
        }
    }

    #[test]
    fn gradient_is_the_slope_of_the_energy() {
        for cutoff in [f64::INFINITY, 5.0] {
            for soft in [0.0, 0.1] {
                let (field, mut x) = (everything(cutoff), scatter(8));
                let mode = Mode { soft, guards: true };
                let pairs = field.neighbors(&x, &[true; 8], 1.0);
                let mut g = vec![[0.0; 3]; 8];
                let start = field.compute(&x, &pairs, mode, &mut g);
                // rounding of a large energy limits the difference of two of them
                let rounding = 1e-9 * start.iter().map(|e| e.abs()).sum::<f64>();
                for i in 0..8 {
                    for k in 0..3 {
                        let mut at = |step: f64| {
                            x[i][k] += step;
                            let e = field.compute(&x, &pairs, mode, &mut [[0.0; 3]; 8]);
                            x[i][k] -= step;
                            e
                        };
                        let (up, down) = (at(1e-6), at(-1e-6));
                        let slopes: Vec<f64> =
                            up.iter().zip(&down).map(|(a, b)| (a - b) / 2e-6).collect();
                        let slope: f64 = slopes.iter().sum();
                        let allowed = 1e-4 * (1.0 + slope.abs()) + rounding;
                        let shown = (cutoff, soft, i, k, g[i][k], &slopes);
                        assert!((slope - g[i][k]).abs() < allowed, "{shown:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn fixed_atoms_cost_nothing() {
        let mut field = everything(5.0);
        let mut free = [false; 8];
        free[7] = true;
        assert_eq!(field.neighbors(&scatter(8), &free, 50.0).len(), 7);
        field.restrict(&free);
        assert!(field.bonds.is_empty() && field.dihedrals.is_empty() && field.anchors.is_empty());
        assert_eq!((field.cmaps.len(), field.hands.len()), (1, 2));
    }
}
