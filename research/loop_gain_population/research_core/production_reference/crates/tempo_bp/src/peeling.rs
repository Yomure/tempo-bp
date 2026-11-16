//! Exact elimination of degree-one checks.
//!
//! A check whose only free neighbour is variable `v` fixes `v` to the check's
//! (residual) syndrome bit. Elimination repeats until no degree-one check is
//! left. The order depends only on H; each shot replays it on its syndrome.

use crate::graph::CheckMatrix;
use std::collections::VecDeque;

#[derive(Clone, Debug)]
pub struct PeelingPlan {
    /// `fixed[v]` is true when variable `v` is determined by elimination.
    pub fixed: Vec<bool>,
    /// (variable, check) pairs in elimination order.
    steps: Vec<(usize, usize)>,
}

impl PeelingPlan {
    pub fn new(h: &CheckMatrix) -> Self {
        let mut degree: Vec<usize> = (0..h.rows).map(|r| h.row(r).len()).collect();
        let mut queue: VecDeque<usize> = (0..h.rows).filter(|&r| degree[r] == 1).collect();
        let mut fixed = vec![false; h.cols];
        let mut steps = Vec::new();
        while let Some(r) = queue.pop_front() {
            if degree[r] != 1 {
                continue;
            }
            let v = *h.row(r).iter().find(|&&v| !fixed[v]).unwrap();
            fixed[v] = true;
            steps.push((v, r));
            for &n in h.col(v) {
                degree[n] -= 1;
                if degree[n] == 1 {
                    queue.push_back(n);
                }
            }
        }
        Self { fixed, steps }
    }

    /// Fill the fixed values and the residual syndrome seen by message passing.
    pub fn apply(&self, h: &CheckMatrix, syndrome: &[u8], values: &mut [u8], residual: &mut [u8]) {
        residual.copy_from_slice(syndrome);
        values.fill(0);
        for &(v, r) in &self.steps {
            let bit = residual[r];
            values[v] = bit;
            for &n in h.col(v) {
                residual[n] ^= bit;
            }
        }
    }
}
