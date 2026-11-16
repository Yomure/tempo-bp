//! Exact substitution of variables fixed by degree-one parity checks.

use crate::decoder::{Bit, SparseBitMatrix};
use ndarray::{Array1, ArrayView1};
use std::collections::VecDeque;

#[derive(Clone)]
pub(super) struct Conditioning {
    pub fixed: Vec<bool>,
    pub values: Array1<Bit>,
    pub syndrome: Array1<Bit>,
    pub ready: bool,
    steps: Vec<(usize, usize)>,
}

impl Conditioning {
    /// The elimination order depends only on topology, not on the syndrome.
    pub fn new(matrix: &SparseBitMatrix) -> Option<Self> {
        let csr = matrix.to_csr();
        let mut degrees: Vec<_> = csr.outer_iterator().map(|row| row.nnz()).collect();
        if !degrees.contains(&1) {
            return None;
        }
        let csc = matrix.to_csc();
        let mut queue: VecDeque<_> = degrees
            .iter()
            .enumerate()
            .filter_map(|(row, &degree)| (degree == 1).then_some(row))
            .collect();
        let mut fixed = vec![false; matrix.cols()];
        let mut steps = Vec::new();
        while let Some(row) = queue.pop_front() {
            if degrees[row] != 1 {
                continue;
            }
            let variable = csr
                .outer_view(row)
                .unwrap()
                .indices()
                .iter()
                .copied()
                .find(|&variable| !fixed[variable])
                .unwrap();
            fixed[variable] = true;
            steps.push((variable, row));
            for &neighbor in csc.outer_view(variable).unwrap().indices() {
                degrees[neighbor] -= 1;
                if degrees[neighbor] == 1 {
                    queue.push_back(neighbor);
                }
            }
        }
        Some(Self {
            fixed,
            values: Array1::zeros(matrix.cols()),
            syndrome: Array1::zeros(matrix.rows()),
            ready: false,
            steps,
        })
    }

    /// Keep the physical indexing while removing fixed variables from messages.
    pub fn message_matrix(&self, matrix: &SparseBitMatrix) -> SparseBitMatrix {
        let csc = matrix.to_csc();
        let mut indptr = vec![0];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for (variable, column) in csc.outer_iterator().enumerate() {
            if !self.fixed[variable] {
                for (row, &value) in column.iter() {
                    indices.push(row);
                    data.push(value);
                }
            }
            indptr.push(indices.len());
        }
        SparseBitMatrix::new_csc(matrix.shape(), indptr, indices, data)
    }

    pub fn prepare(&mut self, matrix: &SparseBitMatrix, syndrome: ArrayView1<Bit>) {
        self.syndrome.assign(&syndrome);
        let csc = matrix.to_csc();
        for &(variable, row) in &self.steps {
            let value = self.syndrome[row];
            self.values[variable] = value;
            for &neighbor in csc.outer_view(variable).unwrap().indices() {
                self.syndrome[neighbor] ^= value;
            }
        }
        // Any contradictory empty row remains visible in the original H*x=s
        // check; it must never be promoted to a successful decoding.
        self.ready = true;
    }
}
