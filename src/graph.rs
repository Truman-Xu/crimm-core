//! Kernels on the bond graph. Atoms are 0..n; bonds are pairs of atom indices.

/// Neighbours of every atom in compressed form, sorted within each atom.
pub struct Adjacency {
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
}

impl Adjacency {
    /// Fails with the offending bond if an index is out of range or a bond is a loop.
    pub fn new(n_atoms: usize, bonds: &[[u32; 2]]) -> Result<Self, [u32; 2]> {
        let mut offsets = vec![0u32; n_atoms + 1];
        for &bond in bonds {
            if bond[0] == bond[1] || bond.iter().any(|&a| a as usize >= n_atoms) {
                return Err(bond);
            }
            for a in bond {
                offsets[a as usize + 1] += 1;
            }
        }
        for i in 0..n_atoms {
            offsets[i + 1] += offsets[i];
        }
        let mut next = offsets.clone();
        let mut neighbors = vec![0u32; 2 * bonds.len()];
        for &[a, b] in bonds {
            for (from, to) in [(a, b), (b, a)] {
                neighbors[next[from as usize] as usize] = to;
                next[from as usize] += 1;
            }
        }
        for i in 0..n_atoms {
            neighbors[offsets[i] as usize..offsets[i + 1] as usize].sort_unstable();
        }
        Ok(Adjacency { offsets, neighbors })
    }

    pub fn n_atoms(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn of(&self, atom: u32) -> &[u32] {
        let at = atom as usize;
        &self.neighbors[self.offsets[at] as usize..self.offsets[at + 1] as usize]
    }
}

/// Every i-j-k with i < k, ordered by the central atom j.
pub fn angles(graph: &Adjacency) -> Vec<u32> {
    let mut out = Vec::new();
    for j in 0..graph.n_atoms() as u32 {
        let around = graph.of(j);
        for (n, &i) in around.iter().enumerate() {
            for &k in &around[n + 1..] {
                out.extend([i, j, k]);
            }
        }
    }
    out
}

/// Every i-j-k-l about each central bond j < k. Three-membered rings give none (i == l).
pub fn dihedrals(graph: &Adjacency) -> Vec<u32> {
    let mut out = Vec::new();
    for j in 0..graph.n_atoms() as u32 {
        for &k in graph.of(j).iter().filter(|&&k| k > j) {
            for &i in graph.of(j).iter().filter(|&&i| i != k) {
                for &l in graph.of(k).iter().filter(|&&l| l != j && l != i) {
                    out.extend([i, j, k, l]);
                }
            }
        }
    }
    out
}

/// Connected component of every atom, numbered in order of each component's first atom.
pub fn components(graph: &Adjacency) -> Vec<i32> {
    let mut label = vec![-1i32; graph.n_atoms()];
    let mut stack = Vec::new();
    let mut count = 0;
    for seed in 0..graph.n_atoms() as u32 {
        if label[seed as usize] >= 0 {
            continue;
        }
        label[seed as usize] = count;
        stack.push(seed);
        while let Some(atom) = stack.pop() {
            for &next in graph.of(atom) {
                if label[next as usize] < 0 {
                    label[next as usize] = count;
                    stack.push(next);
                }
            }
        }
        count += 1;
    }
    label
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn butane_and_cyclopropane() {
        let butane = Adjacency::new(5, &[[0, 1], [2, 1], [2, 3]]).unwrap();
        assert_eq!(angles(&butane), [0, 1, 2, 1, 2, 3]);
        assert_eq!(dihedrals(&butane), [0, 1, 2, 3]);
        assert_eq!(components(&butane), [0, 0, 0, 0, 1]);
        let ring = Adjacency::new(3, &[[0, 1], [1, 2], [2, 0]]).unwrap();
        assert_eq!(angles(&ring).len(), 9);
        assert!(dihedrals(&ring).is_empty());
    }

    #[test]
    fn bad_bonds() {
        assert!(Adjacency::new(2, &[[0, 2]]).is_err());
        assert!(Adjacency::new(2, &[[1, 1]]).is_err());
    }
}
