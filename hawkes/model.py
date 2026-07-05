"""
model.py
--------
Full Hawkes Topic Model.

Intensity for topic k at time t_d:
    λ_k(t_d) = μ_k + Σ_{e: t_e < t_d} θ_e[k] · A_{e,d} · f_Δ(t_d - t_e)

Loss (minimized):
    total_loss = -hawkes_ll + γ * citation_loss
    hawkes_ll  = Σ_d [ Σ_k log λ_k(t_d) − Λ_k(t_d) ]
    Λ_k(t_d)  = μ_k * T_norm + Σ_{e<d} θ_e[k] · A_{e,d} · F_Δ(t_d − t_e)
    T_norm     = (t_d − t_min) / (t_max − t_min)   ← keeps compensator in [0,1]

Gradient convention (all params):
    grad = d(total_loss)/d(param)
    update: param -= lr * grad    (gradient DESCENT on total_loss)
"""

import numpy as np
import logging
from .attention import DocumentAttention, compute_context_vector, citation_loss
from .kernel import WeibullKernel

log = logging.getLogger(__name__)


def softplus(x):
    return np.log1p(np.exp(np.clip(x, -30, 30)))


def softplus_grad(x):
    """sigmoid — gradient of softplus."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / (e.sum() + 1e-10)


class HawkesTopicModel:

    def __init__(self, K, beta, theta, times,
                 citation_weight=1.0,
                 mu_init=0.1,
                 weibull_k=1.5,
                 weibull_lam=2.0,
                 attn_init_std=0.01,
                 random_state=42):

        self.K = K
        self.D = theta.shape[0]
        self.V = beta.shape[1]

        self.beta  = beta.copy()    # [K, V]  frozen
        self.theta = theta.copy()   # [D, K]  frozen
        self.times = times.copy()   # [D]

        self.citation_weight = citation_weight

        # Time-span normalisation constant (computed once)
        self._t_min   = float(times.min())
        self._t_range = float(max(times.max() - times.min(), 1.0))

        # ── Learnable parameters ──
        rng = np.random.RandomState(random_state)
        self.mu_raw   = np.full(K, np.log(np.exp(mu_init) - 1))  # inverse softplus
        self.d_mu_raw = np.zeros(K)

        self.attention = DocumentAttention(K=K, init_std=attn_init_std,
                                           random_state=random_state)
        self.kernel    = WeibullKernel(k_init=weibull_k, lam_init=weibull_lam)

        log.info(f"HawkesTopicModel initialized: K={K}, D={self.D}, V={self.V}")
        log.info(f"  Citation weight: {citation_weight}")
        log.info(f"  Weibull: k={weibull_k}, lam={weibull_lam} years")

    @property
    def mu(self):
        return softplus(self.mu_raw)   # [K]  always positive

    # ─────────────────────────────────────────────
    # FORWARD
    # ─────────────────────────────────────────────

    def compute_intensity(self, t_query, theta_query, history_indices,
                          return_components=False):
        """λ_k(t_query) for all k."""
        lambda_k = self.mu.copy()   # [K]

        if len(history_indices) == 0:
            if return_components:
                return lambda_k, {}
            return lambda_k

        theta_hist = self.theta[history_indices]   # [N_prev, K]
        t_hist     = self.times[history_indices]   # [N_prev]
        dt         = t_query - t_hist              # [N_prev] all > 0

        attn_weights, scores = self.attention.forward(theta_query, theta_hist)
        f_dt                 = self.kernel.forward(dt)

        combined   = attn_weights * f_dt           # [N_prev]
        excitation = theta_hist.T @ combined        # [K]
        lambda_k  += excitation

        if return_components:
            return lambda_k, {
                "mu":            self.mu.copy(),
                "excitation":    excitation.copy(),
                "attn_weights":  attn_weights.copy(),
                "scores":        scores.copy(),
                "f_dt":          f_dt.copy(),
                "combined":      combined.copy(),
                "theta_hist":    theta_hist.copy(),
                "dt":            dt.copy(),
                "history_indices": history_indices,
            }
        return lambda_k

    def _compute_compensator(self, t_d, history_indices, comp):
        """
        Λ_k(t_d) = μ_k * T_norm + Σ_e θ_e[k] · A_{e,d} · F_Δ(t_d − t_e)

        T_norm = (t_d − t_min) / t_range   keeps base-rate term in [0, 1]
        """
        T_norm       = (t_d - self._t_min) / self._t_range   # scalar in [0,1]
        compensator  = self.mu * T_norm                       # [K]

        if len(history_indices) > 0:
            F_dt     = self.kernel.cdf(comp["dt"])            # [N_prev]
            combined = comp["attn_weights"] * F_dt            # [N_prev]
            compensator += comp["theta_hist"].T @ combined    # [K]

        return compensator, T_norm   # return T_norm for backward

    # ─────────────────────────────────────────────
    # LOSS + BACKWARD (single function, batch)
    # ─────────────────────────────────────────────

    def hawkes_log_likelihood(self, doc_indices, citation_matrix):
        """
        Compute total_loss = -(hawkes_ll − γ·cit_loss) / n_docs
        and accumulate gradients into self.d_mu_raw, self.attention.dW_*, self.kernel.d_*.

        All accumulated gradients = d(total_loss)/d(param)   → minimise with param -= lr·grad

        Returns
        -------
        total_loss     : float  (positive, minimise)
        hawkes_ll_mean : float  (negative of useful signal, for logging)
        cit_loss_mean  : float
        """
        n_docs         = len(doc_indices)
        hawkes_ll      = 0.0
        cit_loss_total = 0.0

        batch_d_mu_raw = np.zeros(self.K)

        for d in doc_indices:
            t_d     = self.times[d]
            theta_d = self.theta[d]

            history_mask    = self.times < t_d
            history_indices = np.where(history_mask)[0]
            if len(history_indices) == 0:
                continue

            # ── Forward ───────────────────────────────────────────
            lambda_k, comp = self.compute_intensity(
                t_d, theta_d, history_indices, return_components=True
            )
            lambda_k_safe  = np.clip(lambda_k, 1e-10, None)
            comp_val, T_norm = self._compute_compensator(t_d, history_indices, comp)

            ll_d        = np.sum(np.log(lambda_k_safe)) - np.sum(comp_val)
            hawkes_ll  += ll_d

            # ── Citation loss ──────────────────────────────────────
            if self.citation_weight > 0:
                true_cit  = np.zeros(len(history_indices))
                cited_set = citation_matrix.get(d, set())
                for i, e in enumerate(history_indices):
                    if e in cited_set:
                        true_cit[i] = 1.0
                cit_loss_d, d_attn_cit = citation_loss(comp["attn_weights"], true_cit)
                cit_loss_total += cit_loss_d
            else:
                d_attn_cit = np.zeros(len(history_indices))

            # ── Backward ──────────────────────────────────────────
            # Convention: accumulate d(total_loss)/d(param) — all use gradient DESCENT
            # total_loss_d = -ll_d + γ·cit_loss_d
            #
            # d(total_loss)/d(x) = -d(hawkes_ll)/d(x)  [+ γ·d(cit)/d(x) for attn]

            inv_lam = 1.0 / lambda_k_safe   # [K]  = d(sum log λ)/d(λ_k)

            # 1. μ gradient
            # d(hawkes_ll)/d(μ_k) = 1/λ_k − T_norm
            # d(total_loss)/d(μ_raw_k) = (−1/λ_k + T_norm) · sigmoid(μ_raw_k)
            d_mu = (-inv_lam + T_norm) * softplus_grad(self.mu_raw)   # [K]
            batch_d_mu_raw += d_mu / n_docs

            # 2. d(−sum log λ)/d(excitation_k) = 1/λ_k
            d_excitation = inv_lam   # [K]

            # d(excitation)/d(combined[e]) backprop:  combined → excitation via theta_hist.T @
            d_combined_log = comp["theta_hist"] @ d_excitation   # [N_prev]
            #   = Σ_k theta_hist[e,k] · (1/λ_k)

            # 3. F_dt needed for compensator → attn gradient
            F_dt = self.kernel.cdf(comp["dt"])   # [N_prev]

            # 4. Attention gradient of total_loss
            #
            # d(hawkes_ll)/d(attn_e)
            #   from log λ  :  +d_combined_log[e] · f_dt[e]
            #   from −comp  :  −F_dt[e]   (since comp has attn·F_dt with coeff theta summing to 1)
            #
            # d(total_loss)/d(attn_e) = −d(hawkes_ll)/d(attn_e) + γ·d(cit)/d(attn_e)
            #   = −d_combined_log[e]·f_dt[e] + F_dt[e]  +  γ·d_attn_cit[e]
            d_attn_hawkes = -d_combined_log * comp["f_dt"] + F_dt   # [N_prev]
            d_attn_total  = (d_attn_hawkes + self.citation_weight * d_attn_cit) / n_docs
            self.attention.backward(d_attn_total)

            # 5. Kernel PDF gradient (from −sum log λ, via excitation → combined → f_dt)
            # d(total_loss)/d(f_dt[e]) = −d_combined_log[e] · attn_e
            d_f_dt = -d_combined_log * comp["attn_weights"] / n_docs   # [N_prev]
            self.kernel.backward(d_f_dt)

            # 6. Kernel CDF gradient (from compensator → F_dt)
            # d(total_loss)/d(F_dt[e]) = attn_e   (comp adds θ·attn·F, summed over k)
            d_F_dt = comp["attn_weights"] / n_docs   # [N_prev]
            self.kernel.backward_cdf(comp["dt"], d_F_dt)

        # Accumulate μ gradient for this batch
        self.d_mu_raw += batch_d_mu_raw

        total_loss = -(hawkes_ll - self.citation_weight * cit_loss_total) / n_docs
        return total_loss, hawkes_ll / n_docs, cit_loss_total / n_docs

    # ─────────────────────────────────────────────
    # PARAMETER UPDATE
    # ─────────────────────────────────────────────

    def update_params(self, lr, grad_clip=1.0):
        """
        Gradient DESCENT on total_loss for all parameters:
            param -= lr * d(total_loss)/d(param)
        """
        # μ_raw  (norm-clip, then descent)
        norm = np.linalg.norm(self.d_mu_raw)
        if norm > grad_clip:
            self.d_mu_raw = self.d_mu_raw * grad_clip / norm
        self.mu_raw   -= lr * self.d_mu_raw    # ← DESCENT (was += in buggy version)
        self.d_mu_raw[:] = 0.0

        # W_Q, W_K  (attention.update already does W -= lr * dW)
        self.attention.update(lr, grad_clip)

        # log_k, log_lam  (kernel.update already does log_x -= lr * d_log_x)
        self.kernel.update(lr, grad_clip)

    # ─────────────────────────────────────────────
    # PREDICTION
    # ─────────────────────────────────────────────

    def predict_topic_intensity(self, T_star, context_window=2.0):
        history_indices = np.where(self.times < T_star)[0]
        c = compute_context_vector(self.times, self.theta, T_star, window=context_window)
        lambda_k = self.compute_intensity(T_star, c, history_indices)
        pi_k     = softmax(lambda_k)
        return lambda_k, pi_k

    def predict_words(self, T_star, top_n=50, context_window=2.0):
        _, pi_k      = self.predict_topic_intensity(T_star, context_window)
        word_probs   = pi_k @ self.beta
        word_probs  /= (word_probs.sum() + 1e-10)
        top_indices  = word_probs.argsort()[::-1][:top_n]
        return top_indices, word_probs, pi_k

    def get_topic_words(self, vocab, top_n=10):
        print("\n=== Topic-Word Distributions (from LDA) ===")
        for k in range(self.K):
            top_ids   = self.beta[k].argsort()[-top_n:][::-1]
            top_words = [vocab[i] for i in top_ids]
            print(f"  Topic {k:2d}: {', '.join(top_words)}")

    def save(self, path):
        import pickle
        params = {
            "mu_raw":  self.mu_raw,
            "W_Q":     self.attention.W_Q,
            "W_K":     self.attention.W_K,
            "log_k":   self.kernel.log_k,
            "log_lam": self.kernel.log_lam,
            "K":       self.K,
        }
        with open(path, "wb") as f:
            pickle.dump(params, f)
        log.info(f"Model saved to {path}")

    def load(self, path):
        import pickle
        with open(path, "rb") as f:
            params = pickle.load(f)
        self.mu_raw          = params["mu_raw"]
        self.attention.W_Q   = params["W_Q"]
        self.attention.W_K   = params["W_K"]
        self.kernel.log_k    = params["log_k"]
        self.kernel.log_lam  = params["log_lam"]
        log.info(f"Model loaded from {path}")