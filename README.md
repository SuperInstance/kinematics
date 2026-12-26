# kinematics

Robot kinematics library: forward kinematics using Denavit-Hartenberg parameters, inverse kinematics via Jacobian methods, workspace analysis. Pure Rust, no external dependencies.

## Features

- **DH Parameters**: Standard DH convention with 4x4 homogeneous transforms
- **Forward Kinematics**: Compute end-effector pose from joint angles
- **Inverse Kinematics**: Damped least-squares Jacobian method, analytical 2-link IK. `Ok` means within your tolerance. Joint limits and collisions are not checked
- **Jacobian**: Numerical and analytical position Jacobian, manipulability, condition number, singularity detection. For a planar arm pass only the x and y rows
- **Workspace Analysis**: Sampled reachability, volume estimation, 2D cross-sections. A point no sample hit is not proved unreachable

## Version history

See CHANGELOG.md and crates.io.

## License

MIT
