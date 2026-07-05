"""
attention.py
------------
Document-level attention using W_Q and W_K projections.

Given:
    theta_d  : [K]        topic proportion of query document d
    theta_e  : [N_prev, K] topic proportions of previous documents

Computes:
    A_{e,d}  : [N_prev]   attention weights (distribution over prev docs)
               = softmax( (theta_e @ W_K) @ (theta_d @ W_Q)^T / sqrt(K) )

During training : theta_d = actual LDA theta of document d
During predict  : theta_d = context vector c(T*) = mean theta of recent papers
"""

import math
import numpy as np


# ─────────────────────────────────────────────
# NUMPY-ONLY IMPLEMENTATION
# (no torch dependency for now - easy to port later)
# ─────────────────────────────────────────────

class DocumentAttention:
    """
    Asymmetric document-level attention using two projection matrices.

    Parameters:
        K        : topic dimension
        init_std : std of random initialization (small = near-identity start)
    """

    def __init__(self, K, init_std=0.01, random_state=42):
        self.K = K
        rng = np.random.RandomState(random_state)

        # Initialize W_Q and W_K near identity matrix
        # Near-identity init: attention starts as cosine similarity
        # and learns asymmetric structure during training
        self.W_Q = np.eye(K) + init_std * rng.randn(K, K)  # [K, K]
        self.W_K = np.eye(K) + init_std * rng.randn(K, K)  # [K, K]

        # Gradients (accumulated during backprop)
        self.dW_Q = np.zeros_like(self.W_Q)
        self.dW_K = np.zeros_like(self.W_K)

        # Cache for backward pass
        self._cache = {}

    def forward(self, theta_d, theta_e, return_cache=True):
        """
        Compute attention weights of query document d over previous docs e.

        Args:
            theta_d : [K]         query document topic proportions
            theta_e : [N_prev, K] previous documents topic proportions

        Returns:
            weights : [N_prev]    attention distribution (sums to 1)
            scores  : [N_prev]    raw scores before softmax
        """
        N_prev, K = theta_e.shape
        assert K == self.K, f"Expected K={self.K}, got {K}"

        # Project query and keys
        q = theta_d @ self.W_Q          # [K]   "what d is looking for"
        k = theta_e @ self.W_K          # [N_prev, K] "what each e offers"

        # Scaled dot-product scores
        scores = (k @ q) / math.sqrt(K)  # [N_prev]

        # Softmax → probability distribution over previous docs
        weights = self._softmax(scores)  # [N_prev]

        if return_cache:
            self._cache = {
                "theta_d": theta_d,
                "theta_e": theta_e,
                "q": q,
                "k": k,
                "scores": scores,
                "weights": weights,
            }

        return weights, scores

    def forward_batch(self, theta_batch, theta_history):
        """
        Compute attention for a batch of query documents at once.

        Args:
            theta_batch   : [B, K]    batch of query docs
            theta_history : [N_hist, K] all history docs

        Returns:
            weights_batch : [B, N_hist]  attention weights per query
        """
        B, K = theta_batch.shape
        N_hist = theta_history.shape[0]

        # Project all queries and keys
        Q = theta_batch   @ self.W_Q    # [B, K]
        K_mat = theta_history @ self.W_K  # [N_hist, K]

        # Scores: [B, N_hist]
        scores = (Q @ K_mat.T) / math.sqrt(K)

        # Softmax over history dimension
        weights = np.array([self._softmax(scores[b]) for b in range(B)])
        return weights  # [B, N_hist]

    def backward(self, d_weights):
        """
        Backpropagate gradient through attention.

        d_weights : [N_prev]  gradient w.r.t. attention weights

        Returns:
            d_theta_d : [K]        gradient w.r.t. query document theta
            d_theta_e : [N_prev,K] gradient w.r.t. previous docs theta
        """
        cache = self._cache
        theta_d = cache["theta_d"]   # [K]
        theta_e = cache["theta_e"]   # [N_prev, K]
        q       = cache["q"]          # [K]
        k       = cache["k"]          # [N_prev, K]
        weights = cache["weights"]    # [N_prev]

        N_prev, K = theta_e.shape

        # Backprop through softmax
        # d_scores[i] = weights[i] * (d_weights[i] - sum_j(weights[j]*d_weights[j]))
        dot = np.dot(weights, d_weights)
        d_scores = weights * (d_weights - dot)   # [N_prev]

        # Scale by 1/sqrt(K)
        d_scores = d_scores / math.sqrt(K)

        # d_scores w.r.t. q: d_q = K^T @ d_scores  where K is [N_prev, K]
        d_q = k.T @ d_scores           # [K]

        # d_scores w.r.t. k: d_k = outer(d_scores, q)
        d_k = np.outer(d_scores, q)    # [N_prev, K]

        # Backprop through projections
        # q = theta_d @ W_Q  →  d_W_Q += outer(theta_d, d_q)
        #                        d_theta_d = W_Q @ d_q
        self.dW_Q += np.outer(theta_d, d_q)    # [K, K]
        d_theta_d = self.W_Q @ d_q              # [K]

        # k = theta_e @ W_K  →  d_W_K += theta_e.T @ d_k
        #                        d_theta_e = d_k @ W_K.T
        self.dW_K += theta_e.T @ d_k            # [K, K]
        d_theta_e = d_k @ self.W_K.T            # [N_prev, K]

        return d_theta_d, d_theta_e

    def update(self, lr, grad_clip=1.0):
        """
        SGD update step. Clips gradients to prevent explosion.
        """
        # Clip
        norm_Q = np.linalg.norm(self.dW_Q)
        norm_K = np.linalg.norm(self.dW_K)

        if norm_Q > grad_clip:
            self.dW_Q = self.dW_Q * grad_clip / norm_Q
        if norm_K > grad_clip:
            self.dW_K = self.dW_K * grad_clip / norm_K

        self.W_Q -= lr * self.dW_Q
        self.W_K -= lr * self.dW_K

        # Reset gradients
        self.dW_Q[:] = 0
        self.dW_K[:] = 0

    def get_params(self):
        return {"W_Q": self.W_Q.copy(), "W_K": self.W_K.copy()}

    def set_params(self, params):
        self.W_Q = params["W_Q"].copy()
        self.W_K = params["W_K"].copy()

    @staticmethod
    def _softmax(x):
        """Numerically stable softmax."""
        x = x - x.max()
        e = np.exp(x)
        return e / (e.sum() + 1e-10)


# ─────────────────────────────────────────────
# CONTEXT VECTOR (for prediction time)
# ─────────────────────────────────────────────

def compute_context_vector(times, theta, T_star, window=2.0):
    """
    Compute context vector c(T*) = mean theta of papers
    published in window [T* - window, T*].

    Args:
        times   : np.ndarray [D]    publication times of all papers
        theta   : np.ndarray [D, K] document-topic proportions
        T_star  : float             future time point
        window  : float             how many years to look back

    Returns:
        c : np.ndarray [K]  context vector
    """
    mask = (times >= T_star - window) & (times < T_star)
    recent_indices = np.where(mask)[0]

    if len(recent_indices) == 0:
        # Fallback: use global mean theta
        return theta.mean(axis=0)

    c = theta[recent_indices].mean(axis=0)

    # Normalize to sum to 1 (it should already, but ensure)
    c = c / (c.sum() + 1e-10)

    return c  # [K]


# ─────────────────────────────────────────────
# CITATION REGULARIZATION LOSS
# ─────────────────────────────────────────────

def citation_loss(weights, true_citations, eps=1e-10):
    """
    KL divergence loss to push attention weights toward true citation distribution.

    Args:
        weights       : np.ndarray [N_prev]  predicted attention distribution
        true_citations: np.ndarray [N_prev]  binary (1 if cited, 0 if not)

    Returns:
        loss   : float   scalar loss
        d_loss : [N_prev] gradient w.r.t. weights
    """
    # Convert binary citations to probability distribution
    citation_sum = true_citations.sum()

    if citation_sum == 0:
        # No citations for this document → no supervision signal
        return 0.0, np.zeros_like(weights)

    true_dist = true_citations / citation_sum   # normalize to sum=1

    # KL divergence: KL(true || predicted)
    # = sum_i true[i] * log(true[i] / weights[i])
    # = sum_i true[i] * log(true[i]) - true[i] * log(weights[i])
    # gradient w.r.t. weights: -true[i] / weights[i]

    loss = -np.sum(true_dist * np.log(weights + eps))

    # Gradient of cross-entropy w.r.t. weights
    d_loss = -true_dist / (weights + eps)   # [N_prev]

    return loss, d_loss


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(42)
    K = 5
    N_prev = 10

    # Fake topic proportions
    theta_d = np.random.dirichlet(np.ones(K))       # [K]
    theta_e = np.random.dirichlet(np.ones(K), N_prev)  # [N_prev, K]

    attn = DocumentAttention(K=K)
    weights, scores = attn.forward(theta_d, theta_e)

    print("Query (theta_d):", theta_d.round(3))
    print("Attention weights:", weights.round(3))
    print("Sum of weights:", weights.sum())

    # Test citation loss
    true_cit = np.zeros(N_prev)
    true_cit[[2, 5]] = 1   # paper cites doc 2 and doc 5
    loss, grad = citation_loss(weights, true_cit)
    print(f"\nCitation loss: {loss:.4f}")
    print("Gradient norm:", np.linalg.norm(grad))

    # Test backward
    d_theta_d, d_theta_e = attn.backward(grad)
    print(f"\nGradient d_theta_d: {d_theta_d.round(4)}")
    print(f"Gradient d_theta_e shape: {d_theta_e.shape}")

    # Test context vector
    times = np.random.uniform(2015, 2023, 100)
    theta_all = np.random.dirichlet(np.ones(K), 100)
    c = compute_context_vector(times, theta_all, T_star=2022.5, window=2.0)
    print(f"\nContext vector c(2022.5): {c.round(3)}")
    print(f"Sum: {c.sum():.4f}")
