//! Sparse Tanner-graph storage.

/// A binary check matrix with sorted, duplicate-free CSR and CSC indices.
#[derive(Clone, Debug)]
pub struct CheckMatrix {
    pub rows: usize,
    pub cols: usize,
    pub row_ptr: Vec<usize>,
    pub row_cols: Vec<usize>,
    pub col_ptr: Vec<usize>,
    pub col_rows: Vec<usize>,
}

impl CheckMatrix {
    /// Build from CSR arrays. Column indices within each row must be strictly
    /// increasing and lie in `0..cols`.
    pub fn from_csr(
        rows: usize,
        cols: usize,
        row_ptr: Vec<usize>,
        row_cols: Vec<usize>,
    ) -> Result<Self, String> {
        if row_ptr.len() != rows + 1 || row_ptr[0] != 0 || row_ptr[rows] != row_cols.len() {
            return Err("row pointer does not match the matrix shape".into());
        }
        for r in 0..rows {
            let (lo, hi) = (row_ptr[r], row_ptr[r + 1]);
            if lo > hi {
                return Err("row pointer must be non-decreasing".into());
            }
            for k in lo..hi {
                if row_cols[k] >= cols || (k > lo && row_cols[k] <= row_cols[k - 1]) {
                    return Err("column indices must be sorted, unique and in range".into());
                }
            }
        }
        let (col_ptr, col_rows) = transpose(rows, cols, &row_ptr, &row_cols);
        Ok(Self {
            rows,
            cols,
            row_ptr,
            row_cols,
            col_ptr,
            col_rows,
        })
    }

    pub fn row(&self, r: usize) -> &[usize] {
        &self.row_cols[self.row_ptr[r]..self.row_ptr[r + 1]]
    }

    pub fn col(&self, c: usize) -> &[usize] {
        &self.col_rows[self.col_ptr[c]..self.col_ptr[c + 1]]
    }

    /// H x mod 2.
    pub fn syndrome_into(&self, x: &[u8], out: &mut [u8]) {
        for (r, s) in out.iter_mut().enumerate() {
            let mut parity = 0u8;
            for &c in self.row(r) {
                parity ^= x[c] & 1;
            }
            *s = parity;
        }
    }
}

/// Transpose CSR index structure into CSC; indices stay sorted.
fn transpose(rows: usize, cols: usize, ptr: &[usize], idx: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut counts = vec![0usize; cols + 1];
    for &c in idx {
        counts[c + 1] += 1;
    }
    for c in 0..cols {
        counts[c + 1] += counts[c];
    }
    let t_ptr = counts.clone();
    let mut next = counts;
    let mut t_idx = vec![0usize; idx.len()];
    for r in 0..rows {
        for &c in &idx[ptr[r]..ptr[r + 1]] {
            t_idx[next[c]] = r;
            next[c] += 1;
        }
    }
    (t_ptr, t_idx)
}

/// Edges between free variables and checks, stored twice: check-major for the
/// check-node pass and variable-major for the variable-node pass.
#[derive(Clone, Debug)]
pub struct MessageGraph {
    /// Check-major (CSR) edge storage.
    pub check_ptr: Vec<usize>,
    pub check_vars: Vec<usize>,
    /// Variable-major (CSC) edge storage.
    pub var_ptr: Vec<usize>,
    pub var_checks: Vec<usize>,
    /// Check-major edge index -> variable-major edge index.
    pub check_to_var_edge: Vec<usize>,
    /// Variable-major edge index -> check-major edge index.
    pub var_to_check_edge: Vec<usize>,
}

impl MessageGraph {
    /// Keep every edge of `h` whose variable is not fixed.
    pub fn new(h: &CheckMatrix, fixed: &[bool]) -> Self {
        let mut check_ptr = vec![0usize];
        let mut check_vars = Vec::new();
        for r in 0..h.rows {
            check_vars.extend(h.row(r).iter().copied().filter(|&c| !fixed[c]));
            check_ptr.push(check_vars.len());
        }
        let (var_ptr, var_checks) = transpose(h.rows, h.cols, &check_ptr, &check_vars);

        let mut cursor = var_ptr.clone();
        let mut check_to_var_edge = vec![0usize; check_vars.len()];
        let mut var_to_check_edge = vec![0usize; check_vars.len()];
        for r in 0..h.rows {
            for e in check_ptr[r]..check_ptr[r + 1] {
                let c = check_vars[e];
                check_to_var_edge[e] = cursor[c];
                var_to_check_edge[cursor[c]] = e;
                cursor[c] += 1;
            }
        }
        Self {
            check_ptr,
            check_vars,
            var_ptr,
            var_checks,
            check_to_var_edge,
            var_to_check_edge,
        }
    }

    pub fn num_edges(&self) -> usize {
        self.check_vars.len()
    }
}
