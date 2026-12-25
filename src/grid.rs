//! Neighbour search in space with a grid of cubic cells.

/// Points sorted into cells whose edge is the search radius.
pub struct Grid<'a> {
    points: &'a [[f64; 3]],
    cutoff: f64,
    low: [f64; 3],
    shape: [usize; 3],
    offsets: Vec<u32>, // where each cell starts in `order`
    order: Vec<u32>,
}

const MAX_CELLS_PER_AXIS: f64 = 512.0;

impl<'a> Grid<'a> {
    /// Points with a coordinate that is not finite are left out.
    pub fn new(points: &'a [[f64; 3]], cutoff: f64) -> Self {
        let used: Vec<u32> = (0..points.len() as u32)
            .filter(|&i| points[i as usize].iter().all(|x| x.is_finite()))
            .collect();
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for &i in &used {
            for (axis, &x) in points[i as usize].iter().enumerate() {
                low[axis] = low[axis].min(x);
                high[axis] = high[axis].max(x);
            }
        }
        let mut shape = [1; 3];
        if !used.is_empty() {
            for axis in 0..3 {
                let cells = ((high[axis] - low[axis]) / cutoff).floor() + 1.0;
                shape[axis] = cells.min(MAX_CELLS_PER_AXIS) as usize;
            }
        }
        let mut grid = Grid { points, cutoff, low, shape, offsets: Vec::new(), order: Vec::new() };
        let cells: Vec<usize> = used.iter().map(|&i| grid.home(&points[i as usize])).collect();
        let mut offsets = vec![0u32; shape.iter().product::<usize>() + 1];
        for &cell in &cells {
            offsets[cell + 1] += 1;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut next = offsets.clone();
        let mut order = vec![0u32; used.len()];
        for (&i, &cell) in used.iter().zip(&cells) {
            order[next[cell] as usize] = i;
            next[cell] += 1;
        }
        grid.offsets = offsets;
        grid.order = order;
        grid
    }

    /// The cell of a coordinate along one axis; coordinates outside go to the border cells.
    fn cell(&self, axis: usize, x: f64) -> usize {
        let cell = ((x - self.low[axis]) / self.cutoff).floor();
        cell.clamp(0.0, (self.shape[axis] - 1) as f64) as usize
    }

    fn home(&self, point: &[f64; 3]) -> usize {
        let [i, j, k] = [0, 1, 2].map(|axis| self.cell(axis, point[axis]));
        (i * self.shape[1] + j) * self.shape[2] + k
    }

    /// The points within the cutoff of `point`, in ascending order.
    pub fn around(&self, point: &[f64; 3], found: &mut Vec<u32>) {
        found.clear();
        if !point.iter().all(|x| x.is_finite()) || self.order.is_empty() {
            return;
        }
        let reach = [0, 1, 2].map(|axis| {
            self.cell(axis, point[axis] - self.cutoff)..=self.cell(axis, point[axis] + self.cutoff)
        });
        for i in reach[0].clone() {
            for j in reach[1].clone() {
                let row = (i * self.shape[1] + j) * self.shape[2];
                let start = self.offsets[row + reach[2].start()] as usize;
                let stop = self.offsets[row + reach[2].end() + 1] as usize;
                for &other in &self.order[start..stop] {
                    let q = &self.points[other as usize];
                    let square: f64 = (0..3).map(|axis| (q[axis] - point[axis]).powi(2)).sum();
                    if square <= self.cutoff * self.cutoff {
                        found.push(other);
                    }
                }
            }
        }
        found.sort_unstable();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agrees_with_all_pairs() {
        // a deterministic scatter, denser than one point per cell and with a far outlier
        let mut points: Vec<[f64; 3]> = (0..300)
            .map(|i| [17.0, 31.0, 47.0].map(|p| (i as f64 * p * 0.618_034) % 12.0 - 6.0))
            .collect();
        points.push([4000.0, 0.0, 0.0]);
        points.push([f64::NAN, 0.0, 0.0]);
        let grid = Grid::new(&points, 2.0);
        let mut found = Vec::new();
        for p in points.iter().chain(&[[9.0, 9.0, 9.0], [-50.0, 0.0, 0.0]]) {
            grid.around(p, &mut found);
            let near = |q: &[f64; 3]| (0..3).map(|k| (q[k] - p[k]).powi(2)).sum::<f64>() <= 4.0;
            let all: Vec<u32> =
                (0..points.len() as u32).filter(|&i| near(&points[i as usize])).collect();
            assert_eq!(found, all);
        }
    }
}
