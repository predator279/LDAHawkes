"""
kernel.py
---------
Weibull temporal decay kernel for the Hawkes process.

The kernel f_Delta(dt) captures:
    - How long it takes for a paper's influence to build up
    - How long that influence lasts
    - Shape: can model both pure decay (k<1) and rise-then-fall (k>1)

Weibull PDF:
    f(dt; k, lam) = (k/lam) * (dt/lam)^(k-1) * exp(-(dt/lam)^k)

    k   : shape parameter  (k>1 = rise then fall, k=1 = exponential decay)
    lam : scale parameter  (controls how long influence lasts, in years)

Integral of Weibull from 0 to T (used for compensator):
    F(T; k, lam) = 1 - exp(-(T/lam)^k)
"""

import numpy as np


class WeibullKernel:
    """
    Weibull temporal kernel with learnable parameters k and lam.

    Parameters are stored in log-space for numerical stability
    and to ensure positivity (exp always > 0).
    """

    def __init__(self, k_init=1.5, lam_init=2.0):
        """
        k_init   : initial shape (1.5 = slight rise then fall)
        lam_init : initial scale in years (2.0 = ~2 year influence window)
        """
        # Store in log-space: k = exp(log_k), lam = exp(log_lam)
        self.log_k   = np.log(k_init)
        self.log_lam = np.log(lam_init)

        # Gradients
        self.d_log_k   = 0.0
        self.d_log_lam = 0.0

        # Cache for backward
        self._cache = {}

    @property
    def k(self):
        return np.exp(self.log_k)

    @property
    def lam(self):
        return np.exp(self.log_lam)

    def forward(self, dt, eps=1e-8):
        """
        Compute kernel values for time differences dt.

        Args:
            dt : float or np.ndarray  time differences (must be > 0)

        Returns:
            f  : same shape as dt     kernel values
        """
        dt = np.asarray(dt, dtype=np.float64)
        dt = np.clip(dt, eps, None)   # avoid log(0)

        k   = self.k
        lam = self.lam

        # f(dt) = (k/lam) * (dt/lam)^(k-1) * exp(-(dt/lam)^k)
        dt_over_lam = dt / lam
        f = (k / lam) * (dt_over_lam ** (k - 1)) * np.exp(-(dt_over_lam ** k))

        # Cache for backward
        self._cache = {
            "dt": dt,
            "dt_over_lam": dt_over_lam,
            "f": f,
            "k": k,
            "lam": lam,
        }

        return f

    def cdf(self, dt, eps=1e-8):
        """
        CDF: P(influence arrives within dt) = 1 - exp(-(dt/lam)^k)
        Used for computing the compensator integral.

        Args:
            dt : float or np.ndarray

        Returns:
            F  : same shape as dt
        """
        dt = np.asarray(dt, dtype=np.float64)
        dt = np.clip(dt, eps, None)

        k   = self.k
        lam = self.lam

        F = 1.0 - np.exp(-((dt / lam) ** k))
        return F

    def survival(self, dt, eps=1e-8):
        """
        Survival function: 1 - CDF = exp(-(dt/lam)^k)
        """
        return 1.0 - self.cdf(dt, eps)

    def compensator(self, t_start, t_end, t_event, eps=1e-8):
        """
        Integral of kernel from t_start to t_end for an event at t_event.
        = integral_{t_start}^{t_end} f(t - t_event) dt
        = F(t_end - t_event) - F(t_start - t_event)

        This is the expected number of events triggered by t_event
        in the interval [t_start, t_end].

        Args:
            t_start : float  start of interval
            t_end   : float  end of interval
            t_event : float  time of triggering event (must be <= t_start)

        Returns:
            integral : float
        """
        dt_end   = max(t_end   - t_event, eps)
        dt_start = max(t_start - t_event, eps)

        return self.cdf(dt_end) - self.cdf(dt_start)

    def backward(self, d_f):
        """
        Backpropagate gradient through kernel.

        d_f : gradient w.r.t. f (same shape as forward output)

        Updates self.d_log_k and self.d_log_lam.
        """
        cache = self._cache
        dt          = cache["dt"]
        dt_over_lam = cache["dt_over_lam"]
        f           = cache["f"]
        k           = cache["k"]
        lam         = cache["lam"]

        # ── Gradient w.r.t. k (chain rule through log_k) ──
        # f = (k/lam) * x^(k-1) * exp(-x^k),   x = dt/lam
        #
        # df/dk = f * [ 1/k + log(x) - x^k * log(x) ]
        #       = f * [ 1/k + log(x) * (1 - x^k) ]
        #
        # Since k = exp(log_k), d/d(log_k) = k * df/dk

        log_x  = np.log(dt_over_lam + 1e-10)
        x_k    = dt_over_lam ** k

        df_dk = f * (1.0 / k + log_x * (1.0 - x_k))
        d_log_k = np.sum(d_f * df_dk * k)   # chain rule: *k for log_k

        # ── Gradient w.r.t. lam (chain rule through log_lam) ──
        # df/dlam = f * [ -1/lam + (-(k-1)/lam) + k * x^(k-1)/lam ]
        #         = f/lam * [ -1 - (k-1) + k*x^(k-1)... ]
        #
        # More carefully:
        # df/dlam = f * [ -k/lam + k*(k-1)/lam * 1/x ... ]
        # Let's compute directly:
        # f = A * B * C where:
        #   A = k/lam                   dA/dlam = -k/lam^2
        #   B = (dt/lam)^(k-1)         dB/dlam = -(k-1)/lam * B
        #   C = exp(-(dt/lam)^k)       dC/dlam = C * k/lam * (dt/lam)^k
        #
        # df/dlam = (dA/dlam)*B*C + A*(dB/dlam)*C + A*B*(dC/dlam)
        #         = f/lam * [-1 - (k-1) + k*(dt/lam)^k]
        #         = f/lam * [-k + k*x^k]
        #         = f*k/lam * (x^k - 1)

        df_dlam = f * k / lam * (x_k - 1.0)
        d_log_lam = np.sum(d_f * df_dlam * lam)  # chain rule: *lam for log_lam

        # Accumulate gradients
        self.d_log_k   += d_log_k
        self.d_log_lam += d_log_lam

    def backward_cdf(self, dt, d_F, eps=1e-8):
        """
        Backpropagate gradient through CDF F(dt) = 1 - exp(-(dt/lam)^k).
        Used for the compensator term: Lambda_k += theta_e[k] * A_ed * F(t_d - t_e).
        d_F: [N_prev]  d(total_loss)/d(F_dt[e])
        """
        dt  = np.asarray(dt, dtype=np.float64)
        dt  = np.clip(dt, eps, None)
        k, lam = self.k, self.lam
        x   = dt / lam
        x_k = x ** k
        S   = np.exp(-x_k)            # survival = 1 - F
        log_x = np.log(x + eps)
        # dF/d(log_k)   = S * x^k * log(x) * k
        # dF/d(log_lam) = -S * k * x^k
        self.d_log_k   += float(np.sum(d_F * S * x_k * log_x * k))
        self.d_log_lam += float(np.sum(d_F * (-S * k * x_k)))


    def update(self, lr, grad_clip=1.0):
        """SGD update in log-space."""
        self.d_log_k   = np.clip(self.d_log_k,   -grad_clip, grad_clip)
        self.d_log_lam = np.clip(self.d_log_lam, -grad_clip, grad_clip)

        self.log_k   -= lr * self.d_log_k
        self.log_lam -= lr * self.d_log_lam

        # Keep k and lam in reasonable ranges
        self.log_k   = np.clip(self.log_k,   np.log(0.5),  np.log(5.0))
        self.log_lam = np.clip(self.log_lam, np.log(0.1),  np.log(10.0))

        # Reset gradients
        self.d_log_k   = 0.0
        self.d_log_lam = 0.0

    def get_params(self):
        return {"log_k": self.log_k, "log_lam": self.log_lam,
                "k": self.k, "lam": self.lam}

    def set_params(self, params):
        self.log_k   = params["log_k"]
        self.log_lam = params["log_lam"]

    def __repr__(self):
        return f"WeibullKernel(k={self.k:.3f}, lam={self.lam:.3f})"


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kernel = WeibullKernel(k_init=1.5, lam_init=2.0)
    print(kernel)

    # Plot kernel shape for different k values
    dt = np.linspace(0.01, 8, 200)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Different shape parameters
    for k_val in [0.8, 1.0, 1.5, 2.0, 3.0]:
        k_test = WeibullKernel(k_init=k_val, lam_init=2.0)
        f = k_test.forward(dt)
        axes[0].plot(dt, f, label=f"k={k_val}")

    axes[0].set_title("Weibull Kernel: Effect of shape k (lam=2.0)")
    axes[0].set_xlabel("Time difference (years)")
    axes[0].set_ylabel("Kernel value f(dt)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Different scale parameters
    for lam_val in [0.5, 1.0, 2.0, 4.0]:
        lam_test = WeibullKernel(k_init=1.5, lam_init=lam_val)
        f = lam_test.forward(dt)
        axes[1].plot(dt, f, label=f"lam={lam_val}")

    axes[1].set_title("Weibull Kernel: Effect of scale lam (k=1.5)")
    axes[1].set_xlabel("Time difference (years)")
    axes[1].set_ylabel("Kernel value f(dt)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/weibull_kernel.png", dpi=100)
    print("Kernel plot saved.")

    # Test compensator
    comp = kernel.compensator(t_start=2020.0, t_end=2023.0, t_event=2018.0)
    print(f"Compensator (2020→2023 for event at 2018): {comp:.4f}")

    # Test gradient
    dt_test = np.array([0.5, 1.0, 2.0, 3.0])
    f = kernel.forward(dt_test)
    kernel.backward(np.ones_like(f))
    print(f"d_log_k: {kernel.d_log_k:.6f}")
    print(f"d_log_lam: {kernel.d_log_lam:.6f}")