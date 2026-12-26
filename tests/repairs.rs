use robo_kinematics::{
    dh_param::DhParam, forward::*, inverse::*, jacobian::*, workspace::*, DhParams,
};

#[test]
fn analytical_jacobian_matches_finite_differences_on_random_arms() {
    let mut s = 1u64;
    let mut r = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0
    };
    for _ in 0..200 {
        let p = DhParams::new((0..4).map(|_| DhParam::new(r(), r(), r(), r())).collect());
        let a = compute_analytical_jacobian(&p);
        let n = compute_jacobian(&p, &p.get_angles());
        for (ra, rn) in a.data.iter().zip(&n) {
            for (x, y) in ra.iter().zip(rn) {
                assert!((x - y).abs() < 1e-5, "{x} {y}");
            }
        }
    }
}

#[test]
fn condition_number_is_a_ratio() {
    let j = Jacobian::from_vec(vec![vec![10.0, 0.0], vec![0.0, 2.0]]);
    assert!((j.condition_number() - 5.0).abs() < 1e-9);
}

#[test]
fn a_stretched_planar_arm_is_singular() {
    let arm = two_link_arm(1.0, 1.0, 0.0, 0.0);
    let j = compute_analytical_jacobian(&arm);
    let j = Jacobian::from_vec(j.data[..2].to_vec());
    assert!(j.is_singular(1e-6), "{}", j.manipulability());
}

#[test]
fn ik_ok_means_within_tolerance() {
    let arm = two_link_arm(1.0, 1.0, 0.0, 0.0);
    // no iterations: the start is 0.05 from the target
    assert!(inverse_kinematics(&arm, (2.0, 0.05, 0.0), &[0.0, 0.0], 0, 0.01, 0.1).is_err());
}

#[test]
fn analytic_2link_refuses_impossible_input() {
    assert!(ik_2link(f64::NAN, 1.0, 1.0, 0.0).is_err());
    assert!(ik_2link(1.0, 1.0, f64::NAN, 0.0).is_err());
    assert!(ik_2link(0.0, 1.0, 1.0, 0.0).is_err());
}

#[test]
fn points_outside_the_map_are_not_drawn_on_its_edge() {
    let arm = two_link_arm(1.0, 1.0, 0.0, 0.0);
    let limits = [(3.0, 3.3), (-0.1, 0.1)];
    let m = reachability_map_2d(&arm, &limits, 5, 10, (0.0, -0.5, 2.0, 0.5), 0.0).unwrap();
    assert!(m.iter().flatten().all(|&c| !c));
}

#[test]
fn oversized_or_mismatched_sampling_is_an_error() {
    let arm = two_link_arm(1.0, 1.0, 0.0, 0.0);
    let l = [(-1.0, 1.0), (-1.0, 1.0)];
    assert!(analyze_workspace(&arm, &l, usize::MAX).is_err());
    assert!(analyze_workspace(&arm, &l, 0).is_err());
    assert!(analyze_workspace(&arm, &l[..1], 3).is_err());
    assert!(workspace_volume(&arm, &l, 3, 0.0).is_err());
}

#[test]
fn analytic_2link_round_trips_random_targets() {
    let mut s = 7u64;
    let mut r = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for i in 0..2000 {
        let (l1, l2, t1) = (0.1 + 3.0 * r(), 0.1 + 3.0 * r(), 6.0 * r() - 3.0);
        // every fourth case is exactly stretched or folded
        let t2 = if i % 4 == 0 {
            std::f64::consts::PI * (i % 8 / 4) as f64
        } else {
            6.0 * r() - 3.0
        };
        let (x, y, _) = end_effector_position(&two_link_arm(l1, l2, t1, t2));
        let (a, b) = ik_2link(l1, l2, x, y).unwrap();
        let (u, v, _) = end_effector_position(&two_link_arm(l1, l2, a, b));
        assert!((u - x).hypot(v - y) < 1e-6, "{i}: {l1} {l2} {t1} {t2}");
    }
}

/// Values from numpy.linalg.svd (numpy, via /tmp/ev/bin/python).
#[test]
fn singular_values_match_numpy() {
    let j = Jacobian::from_vec(vec![
        vec![1.0, 2.0, 3.0, 4.0],
        vec![0.5, -1.0, 2.0, 0.0],
        vec![-3.0, 1.0, 0.0, 1.0],
    ]);
    let s = j.singular_values().unwrap();
    let want = [5.5779945536006705, 3.444582412852563, 1.8085432704439428];
    for (a, b) in s.iter().zip(want) {
        assert!((a - b).abs() < 1e-12, "{s:?}");
    }
}
