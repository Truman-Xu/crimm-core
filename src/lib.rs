//! Python bindings. The documented API is `python/crimm_core/_native.pyi`.

mod cif;
mod graph;
mod grid;

use std::io::Read;
use std::sync::Arc;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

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

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CifError", m.py().get_type::<CifError>())?;
    m.add_class::<Document>()?;
    m.add_class::<Block>()?;
    m.add_class::<Table>()?;
    m.add_function(wrap_pyfunction!(parse, m)?)?;
    m.add_function(wrap_pyfunction!(enumerate_paths, m)?)?;
    m.add_function(wrap_pyfunction!(connected_components, m)?)?;
    m.add_function(wrap_pyfunction!(neighbors, m)?)?;
    Ok(())
}
