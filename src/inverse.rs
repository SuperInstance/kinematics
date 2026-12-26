//! Inverse kinematics using Jacobian-based methods.

use crate::dh_param::DhParams;
use crate::forward::end_effector_position;
use crate::jacobian::compute_jacobian;

/// Largest `max_iterations` accepted by [`inverse_kinematics`].
pub const MAX_IK_ITERATIONS: usize = 100_000;

fn distance(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1).hypot(a.2 - b.2)
}

/// Solve inverse kinematics using the damped least-squares (Levenberg-Marquardt) Jacobian method.
/// Returns joint angles that place the end-effector within `tolerance` of the target (x, y, z).
///
/// `Ok` always means the final error is below `tolerance`. `Err` means no such
/// angles were found; it does not prove the target is unreachable. Joint limits
/// and collisions are not checked, and angles are not wrapped.
pub fn inverse_kinematics(
    base_params: &DhParams,
    target: (f64, f64, f64),
    initial_angles: &[f64],
    max_iterations: usize,
    tolerance: f64,
    damping: f64,
) -> Result<Vec<f64>, String> {
    let n = base_params.n_joints();
    if initial_angles.len() != n {
        return Err("Initial angles must match number of joints".to_string());
    }
    let finite = [target.0, target.1, target.2, damping]
        .iter()
        .chain(initial_angles)
        .all(|v| v.is_finite());
    if !finite || !base_params.is_finite() || !tolerance.is_finite() || tolerance <= 0.0 {
        return Err("inputs must be finite and tolerance positive".to_string());
    }
    if max_iterations > MAX_IK_ITERATIONS {
        return Err(format!("max_iterations is above {MAX_IK_ITERATIONS}"));
    }

    let mut angles = initial_angles.to_vec();
    let lambda_sq = damping * damping;
    let mut params = base_params.clone();

    for iteration in 0..=max_iterations {
        params.set_angles(&angles)?;
        let (x, y, z) = end_effector_position(&params);
        let error = distance(target, (x, y, z));
        if error < tolerance {
            return Ok(angles);
        }
        if iteration == max_iterations {
            return Err(format!("IK did not converge, error={error}"));
        }

        let j = compute_jacobian(base_params, &angles);

        // Damped least squares: dθ = J^T (J J^T + λ²I)^{-1} e
        let mut a = mat_mul_3n_nt(&j, n);
        // A small floor keeps the system solvable at singular poses.
        let floor = 1e-12 * (1.0 + a[0][0] + a[1][1] + a[2][2]);
        for i in 0..3 {
            a[i][i] += lambda_sq.max(floor);
        }
        let e = [target.0 - x, target.1 - y, target.2 - z];
        let tmp = solve_3x3(a, e);
        let delta = jt_vec_mul(&j, &tmp, n);

        for i in 0..n {
            angles[i] += delta[i];
        }
        if angles.iter().any(|v| !v.is_finite()) {
            return Err("IK diverged".to_string());
        }
    }
    Err("IK did not converge".to_string())
}

/// Analytical IK for 2-link planar arm.
pub fn ik_2link(l1: f64, l2: f64, x: f64, y: f64) -> Result<(f64, f64), String> {
    if ![l1, l2, x, y].iter().all(|v| v.is_finite()) || l1 <= 0.0 || l2 <= 0.0 {
        return Err("link lengths must be positive and all inputs finite".to_string());
    }
    let d = x.hypot(y);
    // Allow for rounding at full extension and full fold.
    let slack = 1e-12 * (l1 + l2);

    if d > l1 + l2 + slack {
        return Err("Target out of reach".to_string());
    }
    if d < (l1 - l2).abs() - slack {
        return Err("Target too close (singular)".to_string());
    }

    let cos_theta2 = ((d / l1) * (d / l2) - l1 / l2 - l2 / l1) / 2.0;
    let cos_theta2 = cos_theta2.clamp(-1.0, 1.0);
    let theta2 = cos_theta2.acos();

    let k1 = l1 + l2 * cos_theta2;
    let k2 = l2 * theta2.sin();
    let theta1 = y.atan2(x) - k2.atan2(k1);

    if theta1.is_finite() && theta2.is_finite() {
        Ok((theta1, theta2))
    } else {
        Err("numbers too large to solve".to_string())
    }
}

fn mat_mul_3n_nt(j: &Vec<Vec<f64>>, n: usize) -> [[f64; 3]; 3] {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            for l in 0..n {
                r[i][k] += j[i][l] * j[k][l];
            }
        }
    }
    r
}

/// Gaussian elimination with partial pivoting. The matrix is positive definite.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for c in 0..3 {
        let p = (c..3).fold(c, |p, r| if a[r][c].abs() > a[p][c].abs() { r } else { p });
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..3 {
            let f = a[r][c] / a[c][c];
            for k in c..3 {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = [0.0; 3];
    for r in (0..3).rev() {
        let s: f64 = (r + 1..3).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    x
}

fn jt_vec_mul(j: &[Vec<f64>], v: &[f64; 3], n: usize) -> Vec<f64> {
    let mut r = vec![0.0; n];
    for i in 0..n {
        for k in 0..3 {
            r[i] += j[k][i] * v[k];
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::two_link_arm;

    #[test]
    fn test_analytical_ik_2link_reachable() {
        let (t1, t2) = ik_2link(1.0, 1.0, 1.0, 1.0).unwrap();
        // Verify via FK
        let arm = two_link_arm(1.0, 1.0, t1, t2);
        let (x, y, _) = crate::forward::end_effector_position(&arm);
        assert!((x - 1.0).abs() < 0.01, "x={}", x);
        assert!((y - 1.0).abs() < 0.01, "y={}", y);
    }

    #[test]
    fn test_analytical_ik_2link_out_of_reach() {
        let result = ik_2link(1.0, 1.0, 5.0, 5.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_jacobian_ik_2link() {
        let base = two_link_arm(1.0, 1.0, 0.0, 0.0);
        let result = inverse_kinematics(&base, (1.5, 0.5, 0.0), &[0.5, 0.5], 100, 0.01, 0.1);
        assert!(result.is_ok());
        let angles = result.unwrap();
        let mut arm = base.clone();
        arm.set_angles(&angles).unwrap();
        let (x, y, _) = crate::forward::end_effector_position(&arm);
        assert!((x - 1.5).abs() < 0.1, "x={}", x);
        assert!((y - 0.5).abs() < 0.1, "y={}", y);
    }

    #[test]
    fn test_analytical_ik_roundtrip() {
        // Set random angles, compute FK, then solve IK
        let arm = two_link_arm(1.0, 1.0, 0.8, 0.6);
        let (x, y, _) = crate::forward::end_effector_position(&arm);
        let (t1, t2) = ik_2link(1.0, 1.0, x, y).unwrap();
        let arm2 = two_link_arm(1.0, 1.0, t1, t2);
        let (x2, y2, _) = crate::forward::end_effector_position(&arm2);
        assert!((x - x2).abs() < 0.01);
        assert!((y - y2).abs() < 0.01);
    }

    #[test]
    fn test_analytical_ik_full_extension() {
        let (t1, _t2) = ik_2link(1.0, 1.0, 2.0, 0.0).unwrap();
        assert!(t1.abs() < 0.01);
    }
}
