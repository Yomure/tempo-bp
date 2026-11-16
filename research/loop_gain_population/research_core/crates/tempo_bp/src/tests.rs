use super::*;

/// Distance-5 repetition code with a trailing degree-one check, so both the
/// message-passing path and exact elimination are exercised.
fn repetition() -> CheckMatrix {
    let n = 5;
    let mut ptr = vec![0];
    let mut cols = Vec::new();
    for r in 0..n - 1 {
        cols.extend([r, r + 1]);
        ptr.push(cols.len());
    }
    cols.push(n - 1);
    ptr.push(cols.len());
    CheckMatrix::from_csr(n, n, ptr, cols).unwrap()
}

/// A small (3,4)-regular-ish code without degree-one checks.
fn ldpc() -> CheckMatrix {
    let rows: [&[usize]; 6] = [
        &[0, 1, 2, 3],
        &[4, 5, 6, 7],
        &[0, 4, 8, 9],
        &[1, 5, 8, 10],
        &[2, 6, 9, 11],
        &[3, 7, 10, 11],
    ];
    let mut ptr = vec![0];
    let mut cols = Vec::new();
    for r in rows {
        cols.extend_from_slice(r);
        ptr.push(cols.len());
    }
    CheckMatrix::from_csr(6, 12, ptr, cols).unwrap()
}

fn params(update_interval: usize) -> Params {
    Params {
        total_iter: 40,
        update_interval,
        ..Params::default()
    }
}

#[test]
fn shot_stream_key_keeps_zero_and_mixes_others() {
    assert_eq!(shot_stream_key(0), 0);
    assert_ne!(shot_stream_key(1), 1);
    assert_ne!(shot_stream_key(1), shot_stream_key(2));
}

#[test]
fn elimination_fixes_values_and_output_is_valid() {
    let h = repetition();
    let mut d = TempoDecoder::new(h.clone(), &[0.05; 5], params(1)).unwrap();
    // Error on variable 4 only: checks 3 and 4 fire.
    let out = d.decode(&[0, 0, 0, 1, 1], 3);
    assert!(out.valid);
    assert_eq!(out.decoding, vec![0, 0, 0, 0, 1]);
    assert_eq!(out.posterior[4], f64::NEG_INFINITY);
    let mut s = vec![0; 5];
    h.syndrome_into(&out.decoding, &mut s);
    assert_eq!(s, vec![0, 0, 0, 1, 1]);
}

#[test]
fn trivial_syndrome_returns_after_one_iteration_with_zero_cost() {
    let mut d = TempoDecoder::new(ldpc(), &[0.02; 12], params(1)).unwrap();
    let out = d.decode(&[0; 6], 0);
    assert!(out.valid);
    assert_eq!(out.iterations, 1);
    assert_eq!(out.prior_cost, 0.0);
    assert_eq!(out.gamma_updates, 0);
}

#[test]
fn invalid_output_reports_infinite_cost_and_full_budget() {
    // A single parity check of weight 4 with both checks of a pair contradicting.
    let h = CheckMatrix::from_csr(2, 2, vec![0, 2, 4], vec![0, 1, 0, 1]).unwrap();
    let mut d = TempoDecoder::new(h, &[0.1, 0.2], params(3)).unwrap();
    let out = d.decode(&[0, 1], 9);
    assert!(!out.valid);
    assert_eq!(out.iterations, 40);
    assert_eq!(out.prior_cost, f64::INFINITY);
    assert_eq!(out.gamma_updates, (40 - 1) / 3);
}

#[test]
fn no_updates_equals_disabled_controller() {
    let h = ldpc();
    let priors = [0.08; 12];
    let mut off = TempoDecoder::new(
        h.clone(),
        &priors,
        Params {
            adapt: false,
            ..params(1)
        },
    )
    .unwrap();
    let mut never = TempoDecoder::new(h, &priors, params(1000)).unwrap();
    for (shot, syndrome) in [[1, 0, 1, 0, 0, 0], [1, 1, 0, 0, 1, 1], [0, 1, 1, 1, 0, 0]]
        .iter()
        .enumerate()
    {
        let a = off.decode(syndrome, shot as u64);
        let b = never.decode(syndrome, shot as u64);
        assert_eq!(a.decoding, b.decoding);
        assert_eq!(a.iterations, b.iterations);
        assert_eq!(b.gamma_updates, 0);
        for (x, y) in a.posterior.iter().zip(&b.posterior) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
}

#[test]
fn batch_equals_sequential_and_does_not_depend_on_order() {
    let h = ldpc();
    let decoder = TempoDecoder::new(h, &[0.08; 12], params(2)).unwrap();
    let syndromes: Vec<[u8; 6]> = vec![
        [1, 0, 1, 0, 0, 0],
        [1, 1, 0, 0, 1, 1],
        [0, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1],
    ];
    let shots = [17u64, 3, 99, 4];
    let flat: Vec<u8> = syndromes.iter().flatten().copied().collect();
    let batch = decode_batch(&decoder, &flat, &shots);
    // Decode in reverse order with a reused instance.
    let mut seq = decoder.clone();
    for k in (0..shots.len()).rev() {
        let out = seq.decode(&syndromes[k], shots[k]);
        assert_eq!(out.decoding, batch[k].decoding);
        assert_eq!(out.iterations, batch[k].iterations);
        assert_eq!(out.prior_cost.to_bits(), batch[k].prior_cost.to_bits());
    }
}

#[test]
fn warmup_success_skips_the_main_stage() {
    let mut d = TempoDecoder::new(
        ldpc(),
        &[0.02; 12],
        Params {
            warmup_iter: 5,
            ..params(1)
        },
    )
    .unwrap();
    let out = d.decode(&[0; 6], 0);
    assert!(out.valid);
    assert_eq!((out.warmup_iterations, out.main_iterations), (1, 0));
}

#[test]
fn invalid_parameters_are_rejected() {
    let h = ldpc();
    let bad = [
        Params {
            warmup_iter: 40,
            ..params(1)
        },
        Params {
            update_interval: 0,
            ..params(1)
        },
        Params {
            init_gamma_min: 0.7,
            ..params(1)
        },
        Params {
            kappa0: 1.5,
            ..params(1)
        },
    ];
    for p in bad {
        assert!(TempoDecoder::new(h.clone(), &[0.1; 12], p).is_err());
    }
    assert!(TempoDecoder::new(h, &[0.0; 12], params(1)).is_err());
}
