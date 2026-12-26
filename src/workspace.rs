//! Workspace analysis for robotic manipulators.

use crate::dh_param::DhParams;
use crate::forward::end_effector_position;

/// Workspace analysis results.
#[derive(Debug, Clone)]
pub struct WorkspaceAnalysis {
    /// Minimum reach
    pub min_reach: f64,
    /// Maximum reach
    pub max_reach: f64,
    /// Samples used
    pub samples: usize,
    /// All sampled points (x, y, z)
    pub points: Vec<(f64, f64, f64)>,
}

/// Largest number of poses one analysis will sample.
pub const MAX_SAMPLES: usize = 2_000_000;
/// Largest `grid_size` accepted by [`reachability_map_2d`].
pub const MAX_GRID: usize = 4096;

/// Analyze the workspace of a kinematic chain by sampling joint angles.
///
/// Needs one finite `(low, high)` limit per joint and at least one sample per
/// joint. Fails if that would mean more than [`MAX_SAMPLES`] poses.
pub fn analyze_workspace(
    base_params: &DhParams,
    angle_limits: &[(f64, f64)],
    samples_per_joint: usize,
) -> Result<WorkspaceAnalysis, String> {
    let n = base_params.n_joints();
    if n == 0 || angle_limits.len() != n {
        return Err(format!("{} limits for {n} joints", angle_limits.len()));
    }
    let bad_limit = |&(lo, hi): &(f64, f64)| !(lo <= hi && (hi - lo).is_finite());
    if !base_params.is_finite() || angle_limits.iter().any(bad_limit) {
        return Err("DH values and limits must be finite, with low <= high".to_string());
    }
    let total = u32::try_from(n)
        .ok()
        .and_then(|n| samples_per_joint.checked_pow(n))
        .filter(|&t| t > 0 && t <= MAX_SAMPLES && n <= 64)
        .ok_or_else(|| format!("sample count must be from 1 to {MAX_SAMPLES} poses"))?;

    let mut points = Vec::with_capacity(total);
    let mut min_reach = f64::INFINITY;
    let mut max_reach = f64::NEG_INFINITY;
    let mut params = base_params.clone();
    let mut angles = vec![0.0; n];

    for index in 0..total {
        let mut rest = index;
        for (angle, &(lo, hi)) in angles.iter_mut().zip(angle_limits).rev() {
            let t = (rest % samples_per_joint) as f64 / (samples_per_joint - 1).max(1) as f64;
            rest /= samples_per_joint;
            *angle = lo + t * (hi - lo);
        }
        params.set_angles(&angles)?;
        let (x, y, z) = end_effector_position(&params);
        let reach = x.hypot(y).hypot(z);
        if !reach.is_finite() {
            return Err("a sampled pose is not finite".to_string());
        }
        min_reach = min_reach.min(reach);
        max_reach = max_reach.max(reach);
        points.push((x, y, z));
    }

    Ok(WorkspaceAnalysis {
        min_reach,
        max_reach,
        samples: points.len(),
        points,
    })
}

/// Look for a sampled pose within `tolerance` of the target.
///
/// `Ok(false)` means no sample was that close. It does not prove that the target
/// is unreachable: use more samples or [`crate::inverse_kinematics`].
pub fn is_reachable(
    base_params: &DhParams,
    angle_limits: &[(f64, f64)],
    target: (f64, f64, f64),
    samples_per_joint: usize,
    tolerance: f64,
) -> Result<bool, String> {
    if ![target.0, target.1, target.2, tolerance]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err("target and tolerance must be finite".to_string());
    }
    let ws = analyze_workspace(base_params, angle_limits, samples_per_joint)?;
    Ok(ws
        .points
        .iter()
        .any(|&(x, y, z)| (x - target.0).hypot(y - target.1).hypot(z - target.2) < tolerance))
}

/// Approximate the workspace volume by counting the voxels that hold a sample.
pub fn workspace_volume(
    base_params: &DhParams,
    angle_limits: &[(f64, f64)],
    samples_per_joint: usize,
    voxel_size: f64,
) -> Result<f64, String> {
    if !(voxel_size.is_finite() && voxel_size > 0.0) {
        return Err("voxel_size must be positive".to_string());
    }
    let ws = analyze_workspace(base_params, angle_limits, samples_per_joint)?;
    if ws.max_reach / voxel_size > 1e15 {
        return Err("voxel_size is too small for this arm".to_string());
    }
    let mut voxels = std::collections::HashSet::new();
    for &(x, y, z) in &ws.points {
        let vx = (x / voxel_size).round() as i64;
        let vy = (y / voxel_size).round() as i64;
        let vz = (z / voxel_size).round() as i64;
        voxels.insert((vx, vy, vz));
    }
    Ok(voxels.len() as f64 * voxel_size.powi(3))
}

/// Mark the cells of a 2D cross-section that hold a sampled end-effector point.
///
/// `grid[row][col]`, rows along y. Points within two cell widths of `z_plane`
/// count. A `false` cell was not sampled; it is not proved unreachable.
pub fn reachability_map_2d(
    base_params: &DhParams,
    angle_limits: &[(f64, f64)],
    samples_per_joint: usize,
    grid_size: usize,
    bounds: (f64, f64, f64, f64), // (min_x, min_y, max_x, max_y)
    z_plane: f64,
) -> Result<Vec<Vec<bool>>, String> {
    let dx = (bounds.2 - bounds.0) / grid_size as f64;
    let dy = (bounds.3 - bounds.1) / grid_size as f64;
    let good = |v: f64| v.is_finite() && v > 0.0;
    if grid_size > MAX_GRID || !good(dx) || !good(dy) || !z_plane.is_finite() {
        return Err("bad grid size, bounds or z plane".to_string());
    }
    let ws = analyze_workspace(base_params, angle_limits, samples_per_joint)?;
    let mut grid = vec![vec![false; grid_size]; grid_size];

    for &(px, py, pz) in &ws.points {
        if (pz - z_plane).abs() > dx * 2.0 {
            continue;
        }
        let gx = ((px - bounds.0) / dx).floor();
        let gy = ((py - bounds.1) / dy).floor();
        let inside = |g: f64| g >= 0.0 && g < grid_size as f64;
        if inside(gx) && inside(gy) {
            grid[gy as usize][gx as usize] = true;
        }
    }
    Ok(grid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::two_link_arm;

    #[test]
    fn test_workspace_2link() {
        let arm = two_link_arm(1.0, 1.0, 0.0, 0.0);
        let limits = vec![
            (-std::f64::consts::PI, std::f64::consts::PI),
            (-std::f64::consts::PI, std::f64::consts::PI),
        ];
        let ws = analyze_workspace(&arm, &limits, 20).unwrap();
        assert!(ws.max_reach > 1.9, "max_reach={}", ws.max_reach);
        assert!(ws.min_reach < 0.5);
        assert!(ws.samples > 0);
    }

    #[test]
    fn test_reachability() {
        let arm = two_link_arm(1.0, 1.0, 0.0, 0.0);
        let limits = vec![
            (-std::f64::consts::PI, std::f64::consts::PI),
            (-std::f64::consts::PI, std::f64::consts::PI),
        ];
        // (1.5, 0, 0) should be reachable
        assert!(is_reachable(&arm, &limits, (1.5, 0.0, 0.0), 20, 0.2).unwrap());
        // (5, 0, 0) should not be reachable
        assert!(!is_reachable(&arm, &limits, (5.0, 0.0, 0.0), 20, 0.2).unwrap());
    }

    #[test]
    fn test_workspace_min_max() {
        // For a 2-link arm with equal links, max reach = l1 + l2, min reach = 0
        let arm = two_link_arm(1.0, 1.0, 0.0, 0.0);
        let limits = vec![
            (-std::f64::consts::PI, std::f64::consts::PI),
            (-std::f64::consts::PI, std::f64::consts::PI),
        ];
        let ws = analyze_workspace(&arm, &limits, 30).unwrap();
        assert!(
            (ws.max_reach - 2.0).abs() < 0.1,
            "max_reach={}",
            ws.max_reach
        );
    }

    #[test]
    fn test_workspace_volume_positive() {
        let arm = two_link_arm(1.0, 1.0, 0.0, 0.0);
        let limits = vec![(0.0, std::f64::consts::PI), (0.0, std::f64::consts::PI)];
        let vol = workspace_volume(&arm, &limits, 15, 0.1).unwrap();
        assert!(vol > 0.0);
    }

    #[test]
    fn test_reachability_map_2d() {
        let arm = two_link_arm(1.0, 1.0, 0.0, 0.0);
        let limits = vec![
            (-std::f64::consts::PI, std::f64::consts::PI),
            (-std::f64::consts::PI, std::f64::consts::PI),
        ];
        let map = reachability_map_2d(&arm, &limits, 20, 20, (-3.0, -3.0, 3.0, 3.0), 0.0).unwrap();
        // Center should be reachable
        let cx = 10;
        let cy = 10;
        assert!(map[cy][cx] || map[cy + 1][cx] || map[cy][cx + 1]);
    }
}
