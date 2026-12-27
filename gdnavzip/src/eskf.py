"""Error-state Kalman filter (ESKF), horizontal navigation model.

Nominal state   x = [p(2), v(2), b(2)]   position, velocity, accelerometer bias
Error state     e = x_true - x_nominal    (same ordering, 6 elements)

Prediction propagates the nominal state with the bias-corrected IMU reading and
propagates the error covariance. An absolute position fix (from SAN or TAN)
produces an estimated error that is injected back into the nominal state;
because the error dynamics here are linear, the reset Jacobian is the identity.

Fixes are gated with a chi-square test on the normalised innovation squared
(NIS), so wrong matches are rejected instead of corrupting the state.
"""
from __future__ import annotations

import numpy as np

# 99% chi-square quantile for 2 degrees of freedom
CHI2_2DOF_99 = 9.21


class HorizontalESKF:
    def __init__(self, p0, v0, pos_std: float = 5.0, vel_std: float = 0.1,
                 bias_std: float = 0.006, accel_noise_std: float = 0.002,
                 bias_rw_std: float = 2e-5, b0=(0.0, 0.0)):
        self.p = np.array(p0, dtype=float)
        self.v = np.array(v0, dtype=float)
        self.b = np.array(b0, dtype=float)
        self.P = np.diag([pos_std**2] * 2 + [vel_std**2] * 2 + [bias_std**2] * 2)
        self.accel_noise_std = accel_noise_std
        self.bias_rw_std = bias_rw_std

    # ------------------------------------------------------------------ predict
    def predict(self, a_meas, dt: float):
        """Propagate one step. Returns the displacement dp applied to the nominal position."""
        a = np.asarray(a_meas, dtype=float) - self.b
        dp = self.v * dt + 0.5 * a * dt * dt
        self.p = self.p + dp
        self.v = self.v + a * dt

        eye2 = np.eye(2)
        F = np.eye(6)
        F[0:2, 2:4] = eye2 * dt
        F[0:2, 4:6] = -0.5 * eye2 * dt * dt
        F[2:4, 4:6] = -eye2 * dt
        G = np.zeros((6, 2))          # accelerometer white noise enters p and v
        G[0:2] = 0.5 * dt * dt * eye2
        G[2:4] = dt * eye2
        Q = G @ G.T * self.accel_noise_std**2
        Q[4:6, 4:6] += eye2 * self.bias_rw_std**2 * dt
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        return dp

    # ------------------------------------------------------------------- update
    def update_position(self, z, R, gate: float = CHI2_2DOF_99):
        """Absolute position fix z (2,) with covariance R (2x2 or scalar variance).

        Returns (accepted: bool, nis: float). If rejected, the state is unchanged.
        """
        z = np.asarray(z, dtype=float)
        R = np.eye(2) * R if np.isscalar(R) else np.asarray(R, dtype=float)
        y = z - self.p
        S = self.P[0:2, 0:2] + R
        nis = float(y @ np.linalg.solve(S, y))
        if not np.isfinite(nis) or nis > gate:
            return False, nis
        K = np.linalg.solve(S, self.P[0:2, :]).T          # P H^T S^-1, H = [I 0 0]
        dx = K @ y
        self.p = self.p + dx[0:2]
        self.v = self.v + dx[2:4]
        self.b = self.b + dx[4:6]
        H = np.zeros((2, 6))
        H[:, 0:2] = np.eye(2)
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T      # Joseph form
        self.P = 0.5 * (self.P + self.P.T)
        return True, nis

    # ------------------------------------------------------------------ helpers
    def pos_sigma(self) -> float:
        """Largest 1-sigma horizontal position uncertainty [m] (sqrt of the top eigenvalue)."""
        return float(np.sqrt(np.max(np.linalg.eigvalsh(self.P[0:2, 0:2]))))

    def nees(self, p_true, v_true=None, b_true=None) -> float:
        """Normalised estimation error squared for position (2 dof) - filter consistency check."""
        e = np.asarray(p_true, dtype=float) - self.p
        return float(e @ np.linalg.solve(self.P[0:2, 0:2], e))
