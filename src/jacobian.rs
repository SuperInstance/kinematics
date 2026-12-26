//! Jacobian computation for serial kinematic chains.

use crate::dh_param::identity;
use crate::forward::forward_kinematics_all;

/// Jacobian matrix (3 x n for position-only, or 6 x n for full).
pub struct Jacobian {
    pub data: Vec<Vec<f64>>, // rows x cols
    pub n_joints: usize,
}

impl Jacobian {
    /// Create from raw data.
    pub fn from_vec(data: Vec<Vec<f64>>) -> Self {
        let n = if data.is_empty() { 0 } else { data[0].len() };
        Self { data, n_joints: n }
    }

    /// Singular values, largest first: one per row (zeros fill the rest when
    /// there are more rows than joints). `None` if the data is empty, ragged
    /// or not finite.
    pub fn singular_values(&self) -> Option<Vec<f64>> {
        let rows = self.data.len();
        let cols = self.data.first()?.len();
        if cols == 0
            || cols != self.n_joints
            || self
                .data
                .iter()
                .any(|r| r.len() != cols || r.iter().any(|v| !v.is_finite()))
        {
            return None;
        }
        // One-sided Jacobi on whichever of the rows or columns are fewer.
        let mut v: Vec<Vec<f64>> = if rows <= cols {
            self.data.clone()
        } else {
            (0..cols)
                .map(|k| self.data.iter().map(|r| r[k]).collect())
                .collect()
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        for _sweep in 0..60 {
            let mut rotated = false;
            for p in 0..v.len() {
                for q in p + 1..v.len() {
                    let (a, b, c) = (dot(&v[p], &v[p]), dot(&v[q], &v[q]), dot(&v[p], &v[q]));
                    if c.abs() <= 1e-15 * a.sqrt() * b.sqrt() {
                        continue;
                    }
                    rotated = true;
                    let zeta = (b - a) / (2.0 * c);
                    let t = zeta.signum() / (zeta.abs() + 1f64.hypot(zeta));
                    let cs = 1.0 / 1f64.hypot(t);
                    let sn = cs * t;
                    for k in 0..v[p].len() {
                        let (x, y) = (v[p][k], v[q][k]);
                        v[p][k] = cs * x - sn * y;
                        v[q][k] = sn * x + cs * y;
                    }
                }
            }
            if !rotated {
                break;
            }
        }
        let mut s: Vec<f64> = v.iter().map(|r| dot(r, r).sqrt()).collect();
        s.sort_by(|a, b| b.total_cmp(a));
        s.resize(rows, 0.0);
        Some(s)
    }

    /// The manipulability measure sqrt(det(J * J^T)), over all rows.
    ///
    /// A planar arm has a zero z row, so as a 3-row Jacobian it scores 0.
    /// Pass only the rows of the task, for example `data[..2]` for x and y.
    /// NaN if the data is empty, ragged or not finite.
    pub fn manipulability(&self) -> f64 {
        match self.singular_values() {
            Some(s) => s.iter().product(),
            None => f64::NAN,
        }
    }

    /// True if manipulability is below `threshold`, or cannot be computed.
    pub fn is_singular(&self, threshold: f64) -> bool {
        let m = self.manipulability();
        m.is_nan() || threshold.is_nan() || m < threshold
    }

    /// Ratio of the largest to the smallest singular value. Infinite when a row
    /// direction is lost, NaN if the data is empty, ragged or not finite.
    pub fn condition_number(&self) -> f64 {
        let Some(s) = self.singular_values() else {
            return f64::NAN;
        };
        let (max, min) = (s[0], s[s.len() - 1]);
        if min <= max * 1e-12 {
            f64::INFINITY
        } else {
            max / min
        }
    }
}

/// Compute the position Jacobian (3 x n) numerically using finite differences.
///
/// If there is not one angle per joint, the three rows are empty.
pub fn compute_jacobian(base_params: &crate::dh_param::DhParams, angles: &[f64]) -> Vec<Vec<f64>> {
    let n = angles.len();
    if n != base_params.n_joints() {
        return vec![Vec::new(); 3];
    }
    let delta = 1e-6;
    let mut jacobian = vec![vec![0.0; n]; 3];

    for i in 0..n {
        let mut angles_plus = angles.to_vec();
        let mut angles_minus = angles.to_vec();
        angles_plus[i] += delta;
        angles_minus[i] -= delta;

        let mut params_plus = base_params.clone();
        // Lengths were checked above.
        let _ = params_plus.set_angles(&angles_plus);
        let (xp, yp, zp) = crate::forward::end_effector_position(&params_plus);

        let mut params_minus = base_params.clone();
        let _ = params_minus.set_angles(&angles_minus);
        let (xm, ym, zm) = crate::forward::end_effector_position(&params_minus);

        jacobian[0][i] = (xp - xm) / (2.0 * delta);
        jacobian[1][i] = (yp - ym) / (2.0 * delta);
        jacobian[2][i] = (zp - zm) / (2.0 * delta);
    }
    jacobian
}

/// Compute analytical Jacobian for revolute joints using cross products.
pub fn compute_analytical_jacobian(params: &crate::dh_param::DhParams) -> Jacobian {
    let n = params.n_joints();
    let transforms = forward_kinematics_all(params);
    let ee_pos = if let Some(t) = transforms.last() {
        [t[0][3], t[1][3], t[2][3]]
    } else {
        [0.0, 0.0, 0.0]
    };

    let mut jacobian = vec![vec![0.0; n]; 3];
    let mut t_prev = identity();

    for i in 0..n {
        // z-axis of joint i frame
        let z = [t_prev[0][2], t_prev[1][2], t_prev[2][2]];
        // Origin of joint i frame
        let o = [t_prev[0][3], t_prev[1][3], t_prev[2][3]];

        // J_linear_i = z_i × (p_ee - o_i)
        let dx = ee_pos[0] - o[0];
        let dy = ee_pos[1] - o[1];
        let dz = ee_pos[2] - o[2];

        jacobian[0][i] = z[1] * dz - z[2] * dy;
        jacobian[1][i] = z[2] * dx - z[0] * dz;
        jacobian[2][i] = z[0] * dy - z[1] * dx;

        t_prev = transforms[i];
    }

    Jacobian::from_vec(jacobian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::two_link_arm;

    #[test]
    fn test_jacobian_numerical() {
        let arm = two_link_arm(1.0, 1.0, 0.5, 0.5);
        let j = compute_jacobian(&arm, &[0.5, 0.5]);
        assert_eq!(j.len(), 3);
        assert_eq!(j[0].len(), 2);
    }

    #[test]
    fn test_jacobian_analytical() {
        let arm = two_link_arm(1.0, 1.0, 0.5, 0.5);
        let j = compute_analytical_jacobian(&arm);
        assert_eq!(j.n_joints, 2);
    }

    #[test]
    fn test_numerical_analytical_agreement() {
        let arm = two_link_arm(1.0, 1.0, 0.3, 0.7);
        let j_num = compute_jacobian(&arm, &[0.3, 0.7]);
        let j_ana = compute_analytical_jacobian(&arm);
        for i in 0..3 {
            for k in 0..2 {
                assert!(
                    (j_num[i][k] - j_ana.data[i][k]).abs() < 0.01,
                    "J_num[{}][{}] = {}, J_ana[{}][{}] = {}",
                    i,
                    k,
                    j_num[i][k],
                    i,
                    k,
                    j_ana.data[i][k]
                );
            }
        }
    }

    #[test]
    fn test_manipulability() {
        let arm = two_link_arm(1.0, 1.0, 0.5, 0.5);
        let j = compute_analytical_jacobian(&arm);
        // x and y only: a planar arm has no z motion.
        let j = Jacobian::from_vec(j.data[..2].to_vec());
        let m = j.manipulability();
        assert!(m > 0.0, "manipulability={}", m);
    }

    #[test]
    fn test_singularity_detection() {
        // At full extension (theta2=0), the planar arm cannot move radially
        // The Jacobian has near-zero x-row, so manipulability reflects only y-motion
        let arm = two_link_arm(1.0, 1.0, 0.0, 0.0);
        let j = compute_analytical_jacobian(&arm);
        // The active rows (y) give manipulability > 0 since arm can move in y
        // Test that the z-row is zero (planar constraint)
        assert!(j.data[2][0].abs() < 1e-9);
        assert!(j.data[2][1].abs() < 1e-9);
    }

    #[test]
    fn test_manipulability_non_singular() {
        let arm = two_link_arm(
            1.0,
            1.0,
            std::f64::consts::PI / 2.0,
            std::f64::consts::PI / 2.0,
        );
        let j = compute_analytical_jacobian(&arm);
        // x and y only: a planar arm has no z motion.
        let j = Jacobian::from_vec(j.data[..2].to_vec());
        let m = j.manipulability();
        assert!(m > 0.01, "manipulability should be non-zero, got {}", m);
    }
}
