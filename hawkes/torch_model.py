"""
torch_model.py
--------------
GPU-capable Hawkes Topic Model using PyTorch autograd.
"""

import math
import logging
import numpy as np
import torch

log = logging.getLogger(__name__)

LOG_K_MIN = -3.0
LOG_K_MAX = 3.0
LOG_LAM_MIN = -4.0
LOG_LAM_MAX = 4.0
MU_RAW_MIN = -10.0
MU_RAW_MAX = 10.0


def _inv_softplus(x: float) -> float:
    return math.log(math.expm1(x)) if x > 0 else -20.0


class HawkesTopicModelTorch(torch.nn.Module):
    def __init__(self, K, beta, theta, times,
                 citation_weight=1.0,
                 mu_init=0.1,
                 weibull_k=1.5,
                 weibull_lam=2.0,
                 attn_init_std=0.01,
                 random_state=42,
                 device="cuda"):
        super().__init__()

        self.K = int(K)
        self.D = int(theta.shape[0])
        self.V = int(beta.shape[1])
        self.citation_weight = float(citation_weight)

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)

        rng = np.random.RandomState(random_state)

        self.beta = torch.as_tensor(beta, dtype=torch.float32, device=self.device)
        self.theta = torch.as_tensor(theta, dtype=torch.float32, device=self.device)
        self.times = torch.as_tensor(times, dtype=torch.float32, device=self.device)

        t_min = float(np.min(times))
        t_range = float(max(np.max(times) - np.min(times), 1.0))
        self._t_min = t_min
        self._t_range = t_range

        mu_raw_init = _inv_softplus(mu_init)
        self.mu_raw = torch.nn.Parameter(
            torch.full((self.K,), mu_raw_init, dtype=torch.float32, device=self.device)
        )

        wq_init = np.eye(self.K) + attn_init_std * rng.randn(self.K, self.K)
        wk_init = np.eye(self.K) + attn_init_std * rng.randn(self.K, self.K)
        self.W_Q = torch.nn.Parameter(
            torch.as_tensor(wq_init, dtype=torch.float32, device=self.device)
        )
        self.W_K = torch.nn.Parameter(
            torch.as_tensor(wk_init, dtype=torch.float32, device=self.device)
        )

        self.log_k = torch.nn.Parameter(
            torch.tensor(math.log(weibull_k), dtype=torch.float32, device=self.device)
        )
        self.log_lam = torch.nn.Parameter(
            torch.tensor(math.log(weibull_lam), dtype=torch.float32, device=self.device)
        )

        log.info(
            f"HawkesTopicModelTorch initialized: K={self.K}, D={self.D}, V={self.V}"
        )
        log.info(f"  Citation weight: {citation_weight}")
        log.info(f"  Device: {self.device}")

    @property
    def mu(self):
        return torch.nn.functional.softplus(self.mu_raw)

    @property
    def kernel_k(self):
        return float(torch.exp(self.log_k).detach().cpu().item())

    @property
    def kernel_lam(self):
        return float(torch.exp(self.log_lam).detach().cpu().item())

    @property
    def mu_mean(self):
        return float(self.mu.mean().detach().cpu().item())

    def _attention_forward(self, theta_d, theta_e):
        q = theta_d @ self.W_Q
        k = theta_e @ self.W_K
        scores = (k @ q) / math.sqrt(self.K)
        weights = torch.softmax(scores, dim=0)
        return weights, scores

    def _kernel_pdf(self, dt):
        dt = torch.clamp(dt, min=1e-8)
        k = torch.exp(self.log_k)
        lam = torch.exp(self.log_lam)
        dt_over_lam = torch.clamp(dt / lam, min=1e-8, max=1e6)
        return (k / lam) * (dt_over_lam ** (k - 1)) * torch.exp(-(dt_over_lam ** k))

    def _kernel_cdf(self, dt):
        dt = torch.clamp(dt, min=1e-8)
        k = torch.exp(self.log_k)
        lam = torch.exp(self.log_lam)
        dt_over_lam = torch.clamp(dt / lam, min=1e-8, max=1e6)
        return 1.0 - torch.exp(-(dt_over_lam ** k))

    def clamp_parameters(self):
        with torch.no_grad():
            self.log_k.clamp_(LOG_K_MIN, LOG_K_MAX)
            self.log_lam.clamp_(LOG_LAM_MIN, LOG_LAM_MAX)
            self.mu_raw.clamp_(MU_RAW_MIN, MU_RAW_MAX)

    def compute_intensity(self, t_query, theta_query, history_indices, return_components=False):
        lambda_k = self.mu

        if history_indices.numel() == 0:
            if return_components:
                return lambda_k, {}
            return lambda_k

        theta_hist = self.theta[history_indices]
        t_hist = self.times[history_indices]
        dt = t_query - t_hist

        attn_weights, scores = self._attention_forward(theta_query, theta_hist)
        f_dt = self._kernel_pdf(dt)

        combined = attn_weights * f_dt
        excitation = theta_hist.t() @ combined
        lambda_k = lambda_k + excitation

        if return_components:
            return lambda_k, {
                "attn_weights": attn_weights,
                "scores": scores,
                "f_dt": f_dt,
                "combined": combined,
                "theta_hist": theta_hist,
                "dt": dt,
                "history_indices": history_indices,
            }
        return lambda_k

    def _compute_compensator(self, t_d, history_indices, comp):
        t_norm = (t_d - self._t_min) / self._t_range
        compensator = self.mu * t_norm

        if history_indices.numel() > 0:
            f_dt = self._kernel_cdf(comp["dt"])
            combined = comp["attn_weights"] * f_dt
            compensator = compensator + comp["theta_hist"].t() @ combined

        return compensator, t_norm

    def hawkes_log_likelihood(self, doc_indices, citation_matrix):
        n_docs = len(doc_indices)
        total_loss = torch.zeros((), device=self.device)
        hawkes_ll = torch.zeros((), device=self.device)
        cit_loss_total = torch.zeros((), device=self.device)

        for d in doc_indices:
            d = int(d)
            t_d = self.times[d]
            theta_d = self.theta[d]

            history_indices = torch.where(self.times < t_d)[0]
            if history_indices.numel() == 0:
                continue

            lambda_k, comp = self.compute_intensity(
                t_d, theta_d, history_indices, return_components=True
            )
            lambda_k_safe = torch.clamp(lambda_k, min=1e-10)
            comp_val, _ = self._compute_compensator(t_d, history_indices, comp)

            ll_d = torch.sum(torch.log(lambda_k_safe)) - torch.sum(comp_val)
            hawkes_ll = hawkes_ll + ll_d

            cit_loss_d = torch.zeros((), device=self.device)
            if self.citation_weight > 0:
                cited_set = citation_matrix.get(d, set())
                if cited_set:
                    hist_list = history_indices.tolist()
                    true_cit = torch.zeros(len(hist_list), device=self.device)
                    for i, e in enumerate(hist_list):
                        if e in cited_set:
                            true_cit[i] = 1.0
                    if torch.sum(true_cit) > 0:
                        true_dist = true_cit / torch.sum(true_cit)
                        cit_loss_d = -torch.sum(
                            true_dist * torch.log(comp["attn_weights"] + 1e-10)
                        )

            cit_loss_total = cit_loss_total + cit_loss_d
            total_loss = total_loss + (-ll_d + self.citation_weight * cit_loss_d)

        if n_docs == 0:
            return total_loss, 0.0, 0.0

        total_loss = total_loss / n_docs
        hawkes_ll_mean = (hawkes_ll / n_docs).detach().cpu().item()
        cit_loss_mean = (cit_loss_total / n_docs).detach().cpu().item()
        return total_loss, hawkes_ll_mean, cit_loss_mean

    def _compute_context_vector(self, t_star, window=2.0):
        mask = (self.times >= t_star - window) & (self.times < t_star)
        if torch.any(mask):
            c = self.theta[mask].mean(dim=0)
        else:
            c = self.theta.mean(dim=0)
        return c / (c.sum() + 1e-10)

    def predict_topic_intensity(self, T_star, context_window=2.0):
        t_star = torch.tensor(T_star, dtype=torch.float32, device=self.device)
        history_indices = torch.where(self.times < t_star)[0]
        c = self._compute_context_vector(t_star, window=context_window)
        lambda_k = self.compute_intensity(t_star, c, history_indices)
        pi_k = torch.softmax(lambda_k, dim=0)
        return lambda_k.detach().cpu().numpy(), pi_k.detach().cpu().numpy()

    def predict_words(self, T_star, top_n=50, context_window=2.0):
        _, pi_k = self.predict_topic_intensity(T_star, context_window)
        word_probs = pi_k @ self.beta.detach().cpu().numpy()
        word_probs = word_probs / (word_probs.sum() + 1e-10)
        top_indices = word_probs.argsort()[::-1][:top_n]
        return top_indices, word_probs, pi_k

    def attention_weights(self, theta_query, theta_hist):
        theta_query_t = torch.as_tensor(theta_query, dtype=torch.float32, device=self.device)
        theta_hist_t = torch.as_tensor(theta_hist, dtype=torch.float32, device=self.device)
        weights, _ = self._attention_forward(theta_query_t, theta_hist_t)
        return weights.detach().cpu().numpy()

    def get_topic_words(self, vocab, top_n=10):
        beta = self.beta.detach().cpu().numpy()
        print("\n=== Topic-Word Distributions (from LDA) ===")
        for k in range(self.K):
            top_ids = beta[k].argsort()[-top_n:][::-1]
            top_words = [vocab[i] for i in top_ids]
            print(f"  Topic {k:2d}: {', '.join(top_words)}")

    def save(self, path):
        payload = {
            "state_dict": self.state_dict(),
            "K": self.K,
            "citation_weight": self.citation_weight,
        }
        torch.save(payload, path)
