//! Python bindings. The documented API is `python/crimm_core/_native.pyi`.

mod cif;
mod energy;
mod graph;
mod grid;
mod minimize;

use std::io::Read;
use std::sync::Arc;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

pyo3::create_exception!(_native, CifError, PyValueError, "The text is not valid CIF.");

struct Source {
    data: Vec<u8>,
    blocks: Vec<cif::Block>,
}

/// The data blocks of a CIF file.
#[pyclass(frozen)]
struct Document(Arc<Source>);

/// One data block: a set of tables looked up by category name.
#[pyclass(frozen)]
struct Block {
    source: Arc<Source>,
    index: usize,
}

/// One category. Columns are decoded on request into NumPy arrays.
#[pyclass(frozen)]
struct Table {
    source: Arc<Source>,
    block: usize,
    index: Option<usize>, // None: a category the file does not have
    name: String,
}

/// Parse CIF text, gzip-compressed or not.
#[pyfunction]
fn parse(py: Python<'_>, data: Vec<u8>) -> PyResult<Document> {
    py.detach(move || {
        let data = if data.starts_with(&[0x1f, 0x8b]) {
            let mut text = Vec::with_capacity(6 * data.len());
            flate2::read::MultiGzDecoder::new(&data[..]).read_to_end(&mut text)?;
            text
        } else {
            data
        };
        let blocks = cif::parse(&data).map_err(|e| CifError::new_err(e.to_string()))?;
        Ok(Document(Arc::new(Source { data, blocks })))
    })
}

#[pymethods]
impl Document {
    #[getter]
    fn blocks(&self) -> Vec<Block> {
        let block = |index| Block { source: self.0.clone(), index };
        (0..self.0.blocks.len()).map(block).collect()
    }
}

#[pymethods]
impl Block {
    #[getter]
    fn name(&self) -> &str {
        &self.source.blocks[self.index].name
    }

    #[getter]
    fn categories(&self) -> Vec<&str> {
        self.source.blocks[self.index].tables.iter().map(|t| t.name.as_str()).collect()
    }

    fn __contains__(&self, category: &str) -> bool {
        self.source.blocks[self.index].find(category).is_some()
    }

    /// The table of a category; one without rows if the file does not have it.
    fn __getitem__(&self, category: String) -> Table {
        let index = self.source.blocks[self.index].find(&category);
        Table { source: self.source.clone(), block: self.index, index, name: category }
    }
}

impl Table {
    fn inner(&self) -> Option<&cif::Table> {
        self.index.map(|i| &self.source.blocks[self.block].tables[i])
    }

    /// The table and column position; None if the column is absent and has a default.
    fn locate(&self, column: &str, optional: bool) -> PyResult<Option<(&cif::Table, usize)>> {
        let Some(table) = self.inner() else { return Ok(None) };
        match table.column_index(column) {
            Some(i) => Ok(Some((table, i))),
            None if optional => Ok(None),
            None => Err(PyKeyError::new_err(format!("_{}.{column} is not in the file", self.name))),
        }
    }

    fn numbers<T: Copy>(
        &self,
        column: &str,
        missing: Option<T>,
        parse: fn(&[u8]) -> Option<T>,
        kind: &str,
    ) -> PyResult<Vec<T>> {
        let Some((table, at)) = self.locate(column, missing.is_some())? else {
            return Ok(missing.map_or_else(Vec::new, |m| vec![m; self.__len__()]));
        };
        let data = &self.source.data;
        let decode = |(row, value): (usize, cif::Value)| {
            let found = value.present(data);
            found.map_or(missing, parse).ok_or_else(|| {
                let shown = String::from_utf8_lossy(found.unwrap_or(b"a missing value"));
                PyValueError::new_err(format!(
                    "_{}.{column}, row {}: {shown} is not {kind}",
                    self.name,
                    row + 1
                ))
            })
        };
        table.column(at).enumerate().map(decode).collect()
    }
}

#[pymethods]
impl Table {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[getter]
    fn columns(&self) -> Vec<String> {
        self.inner().map_or_else(Vec::new, |t| t.columns.clone())
    }

    fn __len__(&self) -> usize {
        self.inner().map_or(0, cif::Table::n_rows)
    }

    fn __contains__(&self, column: &str) -> bool {
        self.inner().is_some_and(|t| t.column_index(column).is_some())
    }

    #[pyo3(signature = (column, missing=None))]
    fn codes<'py>(
        &self,
        py: Python<'py>,
        column: &str,
        missing: Option<&str>,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Vec<String>)> {
        let fill = missing.unwrap_or("").as_bytes();
        let (codes, categories) = match self.locate(column, missing.is_some())? {
            Some((table, at)) => cif::encode(&self.source.data, table.column(at), fill),
            None if self.__len__() == 0 => (Vec::new(), Vec::new()),
            None => (vec![0; self.__len__()], vec![fill]),
        };
        let categories = categories.iter().map(|b| String::from_utf8_lossy(b).into_owned());
        Ok((codes.into_pyarray(py), categories.collect()))
    }

    #[pyo3(signature = (column, missing=None))]
    fn floats<'py>(
        &self,
        py: Python<'py>,
        column: &str,
        missing: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self.numbers(column, missing, cif::parse_float, "a number")?.into_pyarray(py))
    }

    #[pyo3(signature = (column, missing=None))]
    fn ints<'py>(
        &self,
        py: Python<'py>,
        column: &str,
        missing: Option<i64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        Ok(self.numbers(column, missing, cif::parse_int, "an integer")?.into_pyarray(py))
    }

    /// Rows as tuples of str, with None for `?`, `.` and absent columns.
    #[pyo3(signature = (*columns))]
    fn rows(&self, columns: Vec<String>) -> Vec<Vec<Option<String>>> {
        let mut rows = vec![Vec::with_capacity(columns.len()); self.__len__()];
        let Some(table) = self.inner() else { return rows };
        for column in &columns {
            match table.column_index(column) {
                None => rows.iter_mut().for_each(|row| row.push(None)),
                Some(at) => {
                    for (row, value) in rows.iter_mut().zip(table.column(at)) {
                        let found = value.present(&self.source.data);
                        row.push(found.map(|b| String::from_utf8_lossy(b).into_owned()));
                    }
                }
            }
        }
        rows
    }
}

fn adjacency(n_atoms: usize, bonds: &PyReadonlyArray2<'_, i32>) -> PyResult<graph::Adjacency> {
    let view = bonds.as_array();
    if view.ncols() != 2 {
        return Err(PyValueError::new_err("bonds must have shape (n, 2)"));
    }
    // a negative index wraps to a huge one, which Adjacency refuses
    let pairs: Vec<_> = view.rows().into_iter().map(|b| [b[0] as u32, b[1] as u32]).collect();
    graph::Adjacency::new(n_atoms, &pairs).map_err(|[a, b]| {
        PyValueError::new_err(format!(
            "bond ({}, {}) is not valid for {n_atoms} atoms",
            a as i32, b as i32
        ))
    })
}

fn matrix(py: Python<'_>, flat: Vec<u32>, width: usize) -> Bound<'_, PyArray2<i32>> {
    let flat: Vec<i32> = flat.into_iter().map(|x| x as i32).collect();
    let shape = (flat.len() / width, width);
    Array2::from_shape_vec(shape, flat).expect("whole rows").into_pyarray(py)
}

/// (angles, dihedrals) of a bond graph, as index arrays of shape (n, 3) and (n, 4).
#[pyfunction]
fn enumerate_paths<'py>(
    py: Python<'py>,
    n_atoms: usize,
    bonds: PyReadonlyArray2<'py, i32>,
) -> PyResult<Bound<'py, PyTuple>> {
    let graph = adjacency(n_atoms, &bonds)?;
    let (angles, dihedrals) = py.detach(|| (graph::angles(&graph), graph::dihedrals(&graph)));
    (matrix(py, angles, 3), matrix(py, dihedrals, 4)).into_pyobject(py)
}

/// The connected component each atom belongs to.
#[pyfunction]
fn connected_components<'py>(
    py: Python<'py>,
    n_atoms: usize,
    bonds: PyReadonlyArray2<'py, i32>,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let graph = adjacency(n_atoms, &bonds)?;
    Ok(graph::components(&graph).into_pyarray(py))
}

fn points(xyz: &PyReadonlyArray2<'_, f64>) -> PyResult<Vec<[f64; 3]>> {
    let view = xyz.as_array();
    if view.ncols() != 3 {
        return Err(PyValueError::new_err("coordinates must have shape (n, 3)"));
    }
    Ok(view.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

/// Pairs (row of `queries`, row of `xyz`) at most `cutoff` apart, sorted.
#[pyfunction]
fn neighbors<'py>(
    py: Python<'py>,
    queries: PyReadonlyArray2<'py, f64>,
    xyz: PyReadonlyArray2<'py, f64>,
    cutoff: f64,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    if !(cutoff > 0.0 && cutoff.is_finite()) {
        return Err(PyValueError::new_err("the cutoff must be a positive number"));
    }
    let (queries, xyz) = (points(&queries)?, points(&xyz)?);
    let flat = py.detach(|| {
        let grid = grid::Grid::new(&xyz, cutoff);
        let (mut flat, mut found) = (Vec::new(), Vec::new());
        for (i, query) in queries.iter().enumerate() {
            grid.around(query, &mut found);
            for &j in &found {
                flat.extend([i as u32, j]);
            }
        }
        flat
    });
    Ok(matrix(py, flat, 2))
}

type Rows<'py> = PyReadonlyArray2<'py, i64>;
type Values<'py> = PyReadonlyArray1<'py, f64>;

/// An energy function, filled term by term from Python.
#[pyclass]
struct Energy {
    field: energy::Energy,
    n_atoms: usize,
}

impl Energy {
    /// The atoms of each term, checked, followed by its values.
    fn terms<const N: usize, const M: usize>(
        &self,
        atoms: &Rows<'_>,
        values: [&Values<'_>; M],
    ) -> PyResult<Vec<([usize; N], [f64; M])>> {
        let (atoms, values) = (atoms.as_array(), values.map(|v| v.as_array()));
        if atoms.ncols() != N || values.iter().any(|v| v.len() != atoms.nrows()) {
            return Err(PyValueError::new_err(format!("terms need {N} atoms and a value each")));
        }
        if atoms.iter().any(|&i| i < 0 || i as usize >= self.n_atoms) {
            return Err(PyValueError::new_err("a term has an atom that is not there"));
        }
        let row =
            |i: usize| (std::array::from_fn(|k| atoms[[i, k]] as usize), values.map(|v| v[i]));
        Ok((0..atoms.nrows()).map(row).collect())
    }

    fn torsions(
        &self,
        atoms: &Rows<'_>,
        k: &Values<'_>,
        n: &Values<'_>,
        delta: &Values<'_>,
    ) -> PyResult<Vec<energy::Torsion>> {
        let terms = self.terms(atoms, [k, n, delta])?;
        let new =
            |(atoms, [k, n, delta]): ([usize; 4], [f64; 3])| energy::Torsion { atoms, k, n, delta };
        Ok(terms.into_iter().map(new).collect())
    }

    fn mask(&self, free: &PyReadonlyArray1<'_, bool>) -> PyResult<Vec<bool>> {
        let free = free.as_array().to_vec();
        if free.len() != self.n_atoms {
            return Err(PyValueError::new_err("a mask needs a value for each atom"));
        }
        Ok(free)
    }

    fn coordinates(&self, xyz: &PyReadonlyArray2<'_, f64>) -> PyResult<Vec<[f64; 3]>> {
        let x = points(xyz)?;
        if x.len() != self.n_atoms || !x.iter().flatten().all(|c| c.is_finite()) {
            return Err(PyValueError::new_err("every atom needs finite coordinates"));
        }
        Ok(x)
    }
}

fn by_name<'py>(py: Python<'py>, terms: &energy::Terms) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (name, value) in energy::TERMS.iter().zip(terms) {
        out.set_item(name, value)?;
    }
    Ok(out)
}

fn coordinates_array(py: Python<'_>, x: Vec<[f64; 3]>) -> Bound<'_, PyArray2<f64>> {
    let shape = (x.len(), 3);
    Array2::from_shape_vec(shape, x.into_flattened()).expect("three each").into_pyarray(py)
}

#[pymethods]
impl Energy {
    #[new]
    fn new(n_atoms: usize) -> Self {
        Energy { field: energy::Energy::default(), n_atoms }
    }

    fn bonds(&mut self, kind: &str, atoms: Rows, k: Values, r0: Values) -> PyResult<()> {
        let terms = self.terms(&atoms, [&k, &r0])?;
        let terms = terms.into_iter().map(|(atoms, [k, r0])| energy::Bond { atoms, k, r0 });
        match kind {
            "bond" => self.field.bonds.extend(terms),
            "urey-bradley" => self.field.urey.extend(terms),
            "restraint" => self.field.held_bonds.extend(terms),
            _ => return Err(PyValueError::new_err(format!("no kind of bond is {kind}"))),
        }
        Ok(())
    }

    fn angles(&mut self, kind: &str, atoms: Rows, k: Values, theta0: Values) -> PyResult<()> {
        let terms = self.terms(&atoms, [&k, &theta0])?;
        let new = |(atoms, [k, theta0]): ([usize; 3], [f64; 2])| energy::Angle { atoms, k, theta0 };
        let terms = terms.into_iter().map(new);
        match kind {
            "angle" => self.field.angles.extend(terms),
            "restraint" => self.field.held_angles.extend(terms),
            _ => return Err(PyValueError::new_err(format!("no kind of angle is {kind}"))),
        }
        Ok(())
    }

    fn dihedrals(
        &mut self,
        kind: &str,
        atoms: Rows,
        k: Values,
        n: Values,
        delta: Values,
    ) -> PyResult<()> {
        let terms = self.torsions(&atoms, &k, &n, &delta)?;
        match kind {
            "dihedral" => self.field.dihedrals.extend(terms),
            "improper" => self.field.impropers.extend(terms),
            "restraint" => self.field.held_torsions.extend(terms),
            "guard" => self.field.guarded_torsions.extend(terms),
            _ => return Err(PyValueError::new_err(format!("no kind of dihedral is {kind}"))),
        }
        Ok(())
    }

    fn hands(&mut self, atoms: Rows, k: Values, sign: Values, floor: Values) -> PyResult<()> {
        let terms = self.terms(&atoms, [&k, &sign, &floor])?;
        let new = |(atoms, [k, sign, floor]): ([usize; 4], [f64; 3])| energy::Hand {
            atoms,
            k,
            sign,
            floor,
        };
        self.field.hands.extend(terms.into_iter().map(new));
        Ok(())
    }

    fn cmaps(
        &mut self,
        atoms: Rows,
        map: PyReadonlyArray1<i64>,
        maps: numpy::PyReadonlyArray3<f64>,
    ) -> PyResult<()> {
        let (maps, map) = (maps.as_array(), map.as_array());
        let terms = self.terms::<8, 0>(&atoms, [])?;
        let known = map.iter().all(|&m| m >= 0 && (m as usize) < maps.shape()[0]);
        if map.len() != terms.len() || !known || maps.shape()[1] != maps.shape()[2] {
            return Err(PyValueError::new_err("each term needs one of the square maps"));
        }
        let spline = |grid: numpy::ndarray::ArrayView2<f64>| {
            energy::Spline::new(&grid.iter().copied().collect::<Vec<_>>(), grid.nrows())
        };
        self.field.maps = maps.outer_iter().map(spline).collect();
        let new = |((atoms, _), &map): (_, &i64)| energy::Cmap { atoms, map: map as usize };
        self.field.cmaps = terms.into_iter().zip(map).map(new).collect();
        Ok(())
    }

    fn anchors(&mut self, atoms: Rows, k: Values, at: PyReadonlyArray2<f64>) -> PyResult<()> {
        let (terms, at) = (self.terms::<1, 1>(&atoms, [&k])?, points(&at)?);
        if at.len() != terms.len() {
            return Err(PyValueError::new_err("each restrained atom needs a position"));
        }
        let new = |(([atom], [k]), at): (([usize; 1], [f64; 1]), [f64; 3])| energy::Anchor {
            atom,
            k,
            at,
        };
        self.field.anchors.extend(terms.into_iter().zip(at).map(new));
        Ok(())
    }

    /// Pairs three bonds apart: product of the charges, well depth and distance of the minimum.
    fn fourth(
        &mut self,
        atoms: Rows,
        charge: Values,
        depth: Values,
        reach: Values,
    ) -> PyResult<()> {
        let terms = self.terms(&atoms, [&charge, &depth, &reach])?;
        let new = |(atoms, [charge, depth, reach]): ([usize; 2], [f64; 3])| energy::Pair {
            atoms,
            charge,
            depth,
            reach,
        };
        self.field.fourth.extend(terms.into_iter().map(new));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nonbonded(
        &mut self,
        charge: Values,
        kind: PyReadonlyArray1<i64>,
        depth: PyReadonlyArray2<f64>,
        reach: PyReadonlyArray2<f64>,
        excluded: Rows,
        cutoff: f64,
        switch: f64,
    ) -> PyResult<()> {
        let kind: Vec<usize> = kind.as_array().iter().map(|&k| k as usize).collect();
        let (depth, reach) = (depth.as_array(), reach.as_array());
        let n_kinds = depth.nrows();
        let square = depth.dim() == (n_kinds, n_kinds) && reach.dim() == depth.dim();
        let one_each = kind.len() == self.n_atoms && charge.as_array().len() == self.n_atoms;
        if !square || !one_each || kind.iter().any(|&k| k >= n_kinds) {
            return Err(PyValueError::new_err("every atom needs a charge and a known kind"));
        }
        if !(switch > 0.0 && switch < cutoff) && cutoff.is_finite() {
            return Err(PyValueError::new_err("the switch must start before the cutoff"));
        }
        let mut lists = vec![Vec::new(); self.n_atoms];
        for ([i, j], _) in self.terms::<2, 0>(&excluded, [])? {
            lists[i].push(j as u32);
            lists[j].push(i as u32);
        }
        for list in &mut lists {
            list.sort_unstable();
            list.dedup();
        }
        self.field.nonbonded = energy::Nonbonded {
            charge: charge.as_array().to_vec(),
            kind,
            n_kinds,
            depth: depth.iter().copied().collect(),
            reach: reach.iter().copied().collect(),
            excluded: lists,
            cutoff,
            switch,
        };
        Ok(())
    }

    /// Leave out the terms that cannot change when only `free` atoms move.
    fn restrict(&mut self, free: PyReadonlyArray1<bool>) -> PyResult<()> {
        let free = self.mask(&free)?;
        self.field.restrict(&free);
        Ok(())
    }

    /// The energy of each term, and the gradient on every atom.
    #[pyo3(signature = (xyz, free, soft=0.0, guards=false))]
    fn compute<'py>(
        &self,
        py: Python<'py>,
        xyz: PyReadonlyArray2<'py, f64>,
        free: PyReadonlyArray1<'py, bool>,
        soft: f64,
        guards: bool,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyArray2<f64>>)> {
        let (x, free) = (self.coordinates(&xyz)?, self.mask(&free)?);
        let mode = energy::Mode { soft, guards };
        let (terms, g) = py.detach(|| {
            let mut g = vec![[0.0; 3]; x.len()];
            let pairs = self.field.neighbors(&x, &free, 0.0);
            (self.field.compute(&x, &pairs, mode, &mut g), g)
        });
        Ok((by_name(py, &terms)?, coordinates_array(py, g)))
    }

    /// (coordinates, energy by term, steps, gradient) after going downhill.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn minimize<'py>(
        &self,
        py: Python<'py>,
        xyz: PyReadonlyArray2<'py, f64>,
        free: PyReadonlyArray1<'py, bool>,
        soft: f64,
        guards: bool,
        steps: usize,
        tolerance: f64,
        reach: f64,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyDict>, usize, f64)> {
        let (x, free) = (self.coordinates(&xyz)?, self.mask(&free)?);
        let mode = energy::Mode { soft, guards };
        let out =
            py.detach(|| minimize::minimize(&self.field, &x, &free, mode, steps, tolerance, reach));
        Ok((coordinates_array(py, out.x), by_name(py, &out.terms)?, out.steps, out.gradient))
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CifError", m.py().get_type::<CifError>())?;
    m.add_class::<Document>()?;
    m.add_class::<Block>()?;
    m.add_class::<Table>()?;
    m.add_class::<Energy>()?;
    m.add_function(wrap_pyfunction!(parse, m)?)?;
    m.add_function(wrap_pyfunction!(enumerate_paths, m)?)?;
    m.add_function(wrap_pyfunction!(connected_components, m)?)?;
    m.add_function(wrap_pyfunction!(neighbors, m)?)?;
    Ok(())
}
