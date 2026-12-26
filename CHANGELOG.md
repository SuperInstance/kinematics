# Changelog

## 0.2.0

- `compute_analytical_jacobian` uses the joint z axis. It was wrong for arms with non-zero twist.
- `condition_number` returns a ratio of singular values, not the largest one.
- `manipulability` uses every row. It no longer drops zero rows, which could report a
  singular pose as not singular. For a planar arm pass `data[..2]`. Two tests that
  expected the old behaviour were corrected.
- `inverse_kinematics` returns `Ok` only within the tolerance (it allowed 10 times).
- `ik_2link` rejects non-finite input and non-positive link lengths.
- `set_angles`, `analyze_workspace`, `is_reachable`, `workspace_volume` and
  `reachability_map_2d` return `Result`. Sampling and grid sizes are limited.
- `reachability_map_2d` no longer marks outside points on the left and bottom edges.
