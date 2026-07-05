"""
train.py
--------
Training loop for the Hawkes Topic Model.

Stage 1 : LDA          (run once, cached)
Stage 2 : Hawkes train (papers published in [year_min, train_cutoff])
Stage 3 : Evaluation   (papers published in [train_cutoff+1, test_year_max])

Evaluation metrics
------------------
Topic prediction (per test paper):
    - JSD   : Jensen-Shannon Divergence between predicted π_k and actual θ_d
    - Cosine: cosine similarity between predicted π_k and θ_d

Citation ranking (per test paper with ≥1 citation):
    - Recall@K  : fraction of true citations in top-K ranked history papers
    - MRR       : mean reciprocal rank of first true citation
    - AUC-ROC   : ranking quality over the whole history

Continuous time is used throughout; "year" is only for the data split boundary.
"""

import os
import sys
import logging
import numpy as np
import pickle
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
from gensim.models.coherencemodel import CoherenceModel
from scipy.spatial.distance import jensenshannon
from scipy.special import softmax as scipy_softmax

sys.path.append(os.path.dirname(__file__))
from data.scievo_loader      import load_scievo
from topic_model.lda_trainer import run_lda_pipeline, load_lda_outputs, TextPreprocessor
from hawkes.model            import HawkesTopicModel
from visualize               import visualize_lda

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

CONFIG = {
    # Data
    "year_min":         2010,
    "year_max":         2020,   # loads all years (train + test)
    "train_cutoff":     2017,   # papers up to end of 2017 → training
    "test_year_max":    2020,   # papers in 2018–2020 → evaluation
    "min_abstract_len": 50,
    # arXiv category tags to keep — empty list means no tag filtering (all fields).
    # Examples: ["cs.LG", "cs.AI", "cs.CL"]  for ML/AI papers
    #           ["cs.LG", "cs.AI", "cs.CL", "cs.CV", "cs.IR", "stat.ML"]  broader CS+ML
    #           []  for the full corpus
    "subject_tags":     ["cs.LG", "cs.AI", "cs.CL", "cs.CV", "cs.IR", "stat.ML"],

    # LDA
    "K":                30,
    "lda_passes":       25,
    "no_below":         20,
    "no_above":         0.6,
    "keep_n":           8000,
    "use_bigrams":      True,
    "bigram_min_count": 20,
    "bigram_threshold": 10.0,

    # Hawkes
    "citation_weight":  1.0,
    "weibull_k":        1.5,
    "weibull_lam":      2.0,

    # Training
    "epochs":           30,
    "batch_size":       64,
    "lr":               0.01,
    "grad_clip":        1.0,
    "min_history":      3,

    # Evaluation
    "recall_at_k":      [5, 10, 20],   # Recall@K values to report
    "context_window":   1.0,           # years to look back for context vector

    # Predicted vs actual word distribution (Option B)
    "prediction_year":  2020,
    "prediction_topn":  30,
    "prediction_bin_width": 1.0,

    # Torch (GPU) Hawkes
    "use_torch":        True,
    "torch_device":     "cuda",

    # Hawkes coherence (time-bin based)
    "hawkes_coherence_enabled": True,
    "hawkes_coherence_metric": "c_npmi",
    "hawkes_coherence_topn": 20,
    "hawkes_coherence_sample_per_bin": 10000,
    "hawkes_coherence_year_start": None,   # defaults to train_cutoff + 1
    "hawkes_coherence_year_end": None,     # defaults to test_year_max
    "hawkes_coherence_bin_width": 1.0,

    # Paths
    "lda_save_dir":     str(OUTPUT_DIR / "lda_2010_2020_tuned"),
    "model_save_path":  str(OUTPUT_DIR / "hawkes_model_2010_2020_tuned.pkl"),
    "data_save_path":   str(OUTPUT_DIR / "processed_data_2010_2020_tuned.pkl"),
    "vis_out_dir":      str(OUTPUT_DIR / "visualizations_2010_2020_tuned"),
}


# ─────────────────────────────────────────────
# DATA PREPARATION
# ─────────────────────────────────────────────

def prepare_data(config):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if Path(config["data_save_path"]).exists():
        log.info("Loading cached processed data …")
        with open(config["data_save_path"], "rb") as f:
            data = pickle.load(f)

        if "lda_dictionary" not in data:
            try:
                _, _, vocab, lda_model = load_lda_outputs(config["lda_save_dir"])
                data["vocab"] = vocab
                data["lda_dictionary"] = lda_model.id2word
            except Exception as exc:
                log.warning(f"Failed to load LDA dictionary: {exc}")

        cached_k = data.get("beta", np.empty((0,))).shape[0]
        if cached_k and cached_k != config["K"]:
            log.warning(
                f"Cached LDA K={cached_k} does not match config K={config['K']}. "
                "Rebuilding LDA outputs."
            )
            papers = data["papers"]
            beta, theta, vocab, lda_model = run_lda_pipeline(
                papers,
                K=config["K"],
                passes=config["lda_passes"],
                no_below=config["no_below"],
                no_above=config["no_above"],
                keep_n=config["keep_n"],
                save_dir=config["lda_save_dir"],
                load_if_exists=False,
            )

            data["beta"] = beta
            data["theta"] = theta
            data["vocab"] = vocab
            data["lda_dictionary"] = lda_model.id2word

            with open(config["data_save_path"], "wb") as f:
                pickle.dump(data, f)
            log.info(f"Processed data cache updated → {config['data_save_path']}")

        return data

    papers, id_to_idx, citation_dict, citation_matrix = load_scievo(
        year_min=config["year_min"],
        year_max=config["year_max"],
        min_abstract_len=config["min_abstract_len"],
        subject_tags=config.get("subject_tags", []),
    )

    beta, theta, vocab, lda_model = run_lda_pipeline(
        papers,
        K=config["K"],
        passes=config["lda_passes"],
        no_below=config["no_below"],
        no_above=config["no_above"],
        keep_n=config["keep_n"],
        use_bigrams=config.get("use_bigrams", True),
        bigram_min_count=config.get("bigram_min_count", 20),
        bigram_threshold=config.get("bigram_threshold", 10.0),
        save_dir=config["lda_save_dir"],
        load_if_exists=True,
    )

    times = papers["time"].values.astype(np.float64)

    cit_matrix_int = {
        int(idx): {int(j) for j in cited_set}
        for idx, cited_set in citation_matrix.items()
        if cited_set
    }

    data = {
        "papers":          papers,
        "id_to_idx":       id_to_idx,
        "citation_dict":   citation_dict,
        "citation_matrix": cit_matrix_int,
        "beta":            beta,
        "theta":           theta,
        "vocab":           vocab,
        "lda_dictionary":  lda_model.id2word,
        "times":           times,
    }

    with open(config["data_save_path"], "wb") as f:
        pickle.dump(data, f)
    log.info(f"Processed data cached → {config['data_save_path']}")
    return data


# ─────────────────────────────────────────────
# TEMPORAL TRAIN / TEST SPLIT
# ─────────────────────────────────────────────

def make_split(times, train_cutoff, test_year_max):
    """
    Returns (train_indices, test_indices) as integer arrays.

    train : time < (train_cutoff + 1.0)   i.e. up to end of train_cutoff year
    test  : (train_cutoff + 1.0) <= time < (test_year_max + 1.0)
    """
    train_end  = float(train_cutoff + 1)
    test_end   = float(test_year_max + 1)

    train_idx = np.where(times <  train_end)[0]
    test_idx  = np.where((times >= train_end) & (times < test_end))[0]

    log.info(f"Train/test split at {train_cutoff}/{train_cutoff+1}:")
    log.info(f"  Train papers : {len(train_idx):,}  "
             f"(time < {train_end:.1f})")
    log.info(f"  Test  papers : {len(test_idx):,}  "
             f"({train_end:.1f} ≤ time < {test_end:.1f})")
    return train_idx, test_idx


def compute_hawkes_coherence_time_bins(model, data, config):
    if not config.get("hawkes_coherence_enabled", True):
        return {}

    metric = config.get("hawkes_coherence_metric", "c_npmi")
    topn = int(config.get("hawkes_coherence_topn", 10))
    sample_per_bin = int(config.get("hawkes_coherence_sample_per_bin", 5000))
    bin_width = float(config.get("hawkes_coherence_bin_width", 1.0))

    year_start = config.get("hawkes_coherence_year_start")
    if year_start is None:
        year_start = config["train_cutoff"] + 1
    year_end = config.get("hawkes_coherence_year_end")
    if year_end is None:
        year_end = config["test_year_max"]

    if year_end < year_start:
        log.warning("Hawkes coherence skipped: invalid year range")
        return {}

    papers = data["papers"]
    times = data["times"]
    beta = data["beta"]
    vocab = data["vocab"]
    dictionary = data.get("lda_dictionary")

    if dictionary is None:
        log.warning("Hawkes coherence skipped: missing LDA dictionary")
        return {}

    preprocessor = TextPreprocessor()
    rng = np.random.RandomState(42)

    bin_scores = {}
    bin_starts = np.arange(year_start, year_end + 1e-9, bin_width)

    for start in bin_starts:
        end = start + bin_width
        idx = np.where((times >= start) & (times < end))[0]
        if len(idx) == 0:
            continue

        if sample_per_bin > 0 and len(idx) > sample_per_bin:
            idx = rng.choice(idx, size=sample_per_bin, replace=False)

        texts = papers.iloc[idx]["text"].fillna("").tolist()
        tokenized = [preprocessor.preprocess(t) for t in texts]
        tokenized = [t for t in tokenized if t]
        if not tokenized:
            continue

        t_star = float(start + 0.5 * bin_width)
        _, pi_k = model.predict_topic_intensity(
            t_star, context_window=config["context_window"]
        )
        word_probs = pi_k @ beta
        top_ids = word_probs.argsort()[::-1][:topn]
        topic_words = [vocab[i] for i in top_ids]

        cm = CoherenceModel(
            topics=[topic_words],
            texts=tokenized,
            dictionary=dictionary,
            coherence=metric,
        )
        score = cm.get_coherence()
        bin_key = f"{start:.0f}-{end:.0f}"
        bin_scores[bin_key] = float(score)
        log.info(
            f"Hawkes coherence {metric} {bin_key}: {score:.4f} "
            f"(docs={len(idx):,})"
        )

    if not bin_scores:
        log.warning("Hawkes coherence skipped: no valid bins")
        return {}

    scores = np.array(list(bin_scores.values()), dtype=float)
    return {
        "hawkes_coherence_metric": metric,
        "hawkes_coherence_mean": float(scores.mean()),
        "hawkes_coherence_std": float(scores.std()),
        "hawkes_coherence_by_bin": bin_scores,
    }


def compare_predicted_vs_actual_words(model, data, config):
    target_year = config.get("prediction_year")
    if target_year is None:
        return {}

    topn = int(config.get("prediction_topn", 30))
    bin_width = float(config.get("prediction_bin_width", 1.0))

    times = data["times"]
    theta = data["theta"]
    beta = data["beta"]
    vocab = data["vocab"]

    t_start = float(target_year)
    t_end = float(target_year + bin_width)
    idx = np.where((times >= t_start) & (times < t_end))[0]
    if len(idx) == 0:
        log.warning(f"No documents found for prediction year {target_year}.")
        return {}

    theta_mean = theta[idx].mean(axis=0)
    actual_word_probs = theta_mean @ beta
    actual_word_probs = actual_word_probs / (actual_word_probs.sum() + 1e-10)

    t_star = float(target_year + 0.5 * bin_width)
    _, pi_k = model.predict_topic_intensity(
        t_star, context_window=config["context_window"]
    )
    pred_word_probs = pi_k @ beta
    pred_word_probs = pred_word_probs / (pred_word_probs.sum() + 1e-10)

    pred_top = pred_word_probs.argsort()[::-1][:topn]
    actual_top = actual_word_probs.argsort()[::-1][:topn]
    overlap = len(set(pred_top) & set(actual_top)) / max(topn, 1)

    pred_words = ", ".join(vocab[i] for i in pred_top[:15])
    actual_words = ", ".join(vocab[i] for i in actual_top[:15])
    log.info(f"PREDICTED VS ACTUAL {target_year}")
    log.info(f"  Top-{topn} overlap : {overlap:.4f}")
    log.info(f"  Predicted words   : {pred_words}")
    log.info(f"  Actual words      : {actual_words}")

    return {
        "pred_actual_year": int(target_year),
        "pred_actual_topn": int(topn),
        "pred_actual_jsd": _jsd(pred_word_probs, actual_word_probs),
        "pred_actual_cosine": _cosine(pred_word_probs, actual_word_probs),
        "pred_actual_topn_overlap": float(overlap),
    }


# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────

def train(config=None):
    if config is None:
        config = CONFIG

    # ── Stage 1: data + LDA ──────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("STAGE 1: Loading data and pre-training LDA")
    log.info("=" * 60)

    data = prepare_data(config)

    beta    = data["beta"]
    theta   = data["theta"]
    times   = data["times"]
    vocab   = data["vocab"]
    cit_mat = data["citation_matrix"]

    D = theta.shape[0]
    K = config["K"]
    log.info(f"\nDataset: D={D:,} papers, K={K} topics, V={len(vocab):,}")

    # ── Visualise LDA outputs ─────────────────────────────────
    log.info("\nGenerating LDA visualisations …")
    visualize_lda(
        beta, theta, times, vocab,
        top_n_words=12,
        n_time_bins=40,
        out_dir=config["vis_out_dir"],
    )

    # ── Stage 2: Hawkes training ─────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("STAGE 2: Training Hawkes Topic Model")
    log.info("=" * 60)

    train_idx, test_idx = make_split(
        times,
        config["train_cutoff"],
        config["test_year_max"],
    )

    # Only train on papers with sufficient history
    sorted_order = np.argsort(times)
    train_indices = []
    for d in sorted_order:
        if d not in set(train_idx):
            continue
        n_prev = int(np.sum(times < times[d]))
        if n_prev >= config["min_history"]:
            train_indices.append(d)

    log.info(f"\nTrainable documents (≥{config['min_history']} prev papers): "
             f"{len(train_indices):,}")

    use_torch = bool(config.get("use_torch", False))
    if use_torch:
        import torch
        from hawkes.torch_model import HawkesTopicModelTorch

        device = config.get("torch_device", "cuda")
        if device == "cuda" and not torch.cuda.is_available():
            log.warning("CUDA not available; falling back to CPU for torch model")
            device = "cpu"

        model = HawkesTopicModelTorch(
            K=K,
            beta=beta,
            theta=theta,
            times=times,
            citation_weight=config["citation_weight"],
            weibull_k=config["weibull_k"],
            weibull_lam=config["weibull_lam"],
            device=device,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    else:
        model = HawkesTopicModel(
            K=K,
            beta=beta,
            theta=theta,
            times=times,
            citation_weight=config["citation_weight"],
            weibull_k=config["weibull_k"],
            weibull_lam=config["weibull_lam"],
        )
    model.get_topic_words(vocab, top_n=8)

    best_loss    = float("inf")
    loss_history = []

    epoch_bar = tqdm(range(1, config["epochs"] + 1),
                     desc="Epochs", unit="ep")

    for epoch in epoch_bar:
        np.random.shuffle(train_indices)
        epoch_loss  = epoch_hawkes = epoch_cit = 0.0
        n_batches = 0
        bs = config["batch_size"]

        batch_bar = tqdm(
            range(0, len(train_indices), bs),
            desc=f"  E{epoch:02d} batches", leave=False, unit="batch"
        )
        for start in batch_bar:
            batch = train_indices[start: start + bs]
            if use_torch:
                optimizer.zero_grad(set_to_none=True)
                loss, hawkes_ll, cit_loss = model.hawkes_log_likelihood(
                    batch, cit_mat
                )
                if not torch.isfinite(loss):
                    log.error("Non-finite loss detected; aborting training.")
                    raise ValueError("Non-finite loss detected in torch model")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=config["grad_clip"],
                )
                optimizer.step()
                if hasattr(model, "clamp_parameters"):
                    model.clamp_parameters()
                loss_value = float(loss.detach().cpu().item())
            else:
                loss, hawkes_ll, cit_loss = model.hawkes_log_likelihood(
                    batch, cit_mat
                )
                model.update_params(
                    lr=config["lr"],
                    grad_clip=config["grad_clip"],
                )
                loss_value = float(loss)

            epoch_loss   += loss_value
            epoch_hawkes += hawkes_ll
            epoch_cit    += cit_loss
            n_batches    += 1
            batch_bar.set_postfix(loss=f"{loss_value:.1f}")

        avg_loss   = epoch_loss   / max(n_batches, 1)
        avg_hawkes = epoch_hawkes / max(n_batches, 1)
        avg_cit    = epoch_cit    / max(n_batches, 1)
        loss_history.append(avg_loss)

        if use_torch:
            k_val = model.kernel_k
            lam_val = model.kernel_lam
            mu_mean = model.mu_mean
        else:
            k_val = model.kernel.k
            lam_val = model.kernel.lam
            mu_mean = model.mu.mean()

        epoch_bar.set_postfix(
            loss=f"{avg_loss:.2f}",
            k=f"{k_val:.3f}",
            lam=f"{lam_val:.3f}",
        )
        log.info(
            f"Epoch {epoch:3d}/{config['epochs']} | "
            f"Loss {avg_loss:8.2f} | "
            f"Hawkes {avg_hawkes:8.2f} | "
            f"Cit {avg_cit:.4f} | "
            f"k={k_val:.3f} lam={lam_val:.3f} "
            f"μ_mean={mu_mean:.4f}"
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            model.save(config["model_save_path"])

    log.info(f"\nTraining complete. Best loss: {best_loss:.2f}")
    np.save(OUTPUT_DIR / "loss_history.npy", np.array(loss_history))

    return model, data, train_idx, test_idx


# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────

def _jsd(p, q, eps=1e-10):
    """Jensen-Shannon Divergence (0 = identical, 1 = maximally different)."""
    p = np.asarray(p, dtype=float) + eps
    q = np.asarray(q, dtype=float) + eps
    p /= p.sum();  q /= q.sum()
    return float(jensenshannon(p, q))


def _cosine(a, b, eps=1e-10):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


def evaluate(model, data, test_idx, config):
    """
    Evaluate the trained model on test papers.

    For each test paper d:
      1. Use context vector (mean θ of recent train papers) as the query.
      2. Compute predicted topic intensities λ_k and proportions π_k.
      3. Compare π_k with actual θ_d via JSD and Cosine.
      4. For papers with citations: rank history by attention weight and
         compute Recall@K and MRR.

    Returns a dict of averaged metrics.
    """
    log.info("\n" + "=" * 60)
    log.info("STAGE 3: Evaluation on test papers")
    log.info("=" * 60)

    theta   = data["theta"]
    times   = data["times"]
    cit_mat = data["citation_matrix"]
    K_vals  = config["recall_at_k"]

    jsd_scores    = []
    cosine_scores = []
    recall_scores = {k: [] for k in K_vals}
    mrr_scores    = []
    auc_scores    = []

    n_no_cite = 0

    for d in tqdm(test_idx, desc="  evaluating", unit="paper"):
        t_d     = times[d]
        theta_d = theta[d]   # ground-truth topic proportion

        # All papers strictly before this test paper (entire history)
        hist_mask = times < t_d
        hist_idx  = np.where(hist_mask)[0]

        if len(hist_idx) == 0:
            continue

        # ── Predicted topic proportions ───────────────────────
        # Use context vector (mean of recent papers) as query
        lambda_k, pi_k = model.predict_topic_intensity(
            t_d, context_window=config["context_window"]
        )

        # Topic metrics
        jsd_scores.append(_jsd(pi_k, theta_d))
        cosine_scores.append(_cosine(pi_k, theta_d))

        # ── Citation ranking ───────────────────────────────────
        cited_set = cit_mat.get(d, set())
        if not cited_set:
            n_no_cite += 1
            continue

        # Get attention weights over entire history
        from hawkes.attention import compute_context_vector
        c = compute_context_vector(
            times, theta, t_d, window=config["context_window"]
        )
        theta_hist = theta[hist_idx]

        if hasattr(model, "attention_weights"):
            attn_weights = model.attention_weights(c, theta_hist)
        else:
            attn_weights, _ = model.attention.forward(
                c, theta_hist, return_cache=False
            )
        # attn_weights: [N_hist]

        # Map cited set (doc_idx) to positions in hist_idx
        cited_positions = set()
        for pos, h in enumerate(hist_idx):
            if h in cited_set:
                cited_positions.add(pos)

        if not cited_positions:
            n_no_cite += 1
            continue

        # Binary relevance vector aligned with hist_idx
        relevance = np.zeros(len(hist_idx))
        for pos in cited_positions:
            relevance[pos] = 1.0

        # Rank by descending attention weight
        ranked = np.argsort(attn_weights)[::-1]

        # Recall@K
        for k in K_vals:
            top_k_positions = set(ranked[:k])
            hits = len(cited_positions & top_k_positions)
            recall_scores[k].append(hits / len(cited_positions))

        # MRR: rank of the first hit
        for rank, pos in enumerate(ranked, start=1):
            if pos in cited_positions:
                mrr_scores.append(1.0 / rank)
                break

        # AUC-ROC (only if both classes present)
        if relevance.sum() > 0 and relevance.sum() < len(relevance):
            try:
                auc = roc_auc_score(relevance, attn_weights)
                auc_scores.append(auc)
            except ValueError:
                pass

    # ── Aggregate ───────────────────────────────────────────────
    n_topic  = len(jsd_scores)
    n_cite   = len(mrr_scores)

    metrics = {}

    if n_topic > 0:
        metrics["topic_JSD_mean"]    = float(np.mean(jsd_scores))
        metrics["topic_JSD_std"]     = float(np.std(jsd_scores))
        metrics["topic_Cosine_mean"] = float(np.mean(cosine_scores))
        metrics["topic_Cosine_std"]  = float(np.std(cosine_scores))

    if n_cite > 0:
        for k in K_vals:
            metrics[f"Recall@{k}"] = float(np.mean(recall_scores[k]))
        metrics["MRR"]            = float(np.mean(mrr_scores))
        if auc_scores:
            metrics["AUC-ROC"]    = float(np.mean(auc_scores))

    hawkes_coherence = compute_hawkes_coherence_time_bins(model, data, config)
    metrics.update(hawkes_coherence)

    pred_vs_actual = compare_predicted_vs_actual_words(model, data, config)
    metrics.update(pred_vs_actual)

    # ── Print ────────────────────────────────────────────────────
    log.info(f"\n{'─'*50}")
    log.info(f"Evaluation on {len(test_idx):,} test papers")
    log.info(f"  Papers with citations evaluated : {n_cite:,}")
    log.info(f"  Papers without citations        : {n_no_cite:,}")
    log.info(f"{'─'*50}")
    log.info("TOPIC PREDICTION")
    log.info(f"  JSD   (↓ better) : {metrics.get('topic_JSD_mean', float('nan')):.4f} "
             f"± {metrics.get('topic_JSD_std', float('nan')):.4f}")
    log.info(f"  Cosine(↑ better) : {metrics.get('topic_Cosine_mean', float('nan')):.4f} "
             f"± {metrics.get('topic_Cosine_std', float('nan')):.4f}")
    log.info("CITATION RANKING")
    for k in K_vals:
        log.info(f"  Recall@{k:<3d}(↑)   : {metrics.get(f'Recall@{k}', float('nan')):.4f}")
    log.info(f"  MRR     (↑)      : {metrics.get('MRR', float('nan')):.4f}")
    log.info(f"  AUC-ROC (↑)      : {metrics.get('AUC-ROC', float('nan')):.4f}")
    if "hawkes_coherence_mean" in metrics:
        log.info("HAWKES COHERENCE")
        log.info(f"  Metric          : {metrics.get('hawkes_coherence_metric')}")
        log.info(f"  Mean            : {metrics.get('hawkes_coherence_mean'):.4f}")
        log.info(f"  Std             : {metrics.get('hawkes_coherence_std'):.4f}")
    if "pred_actual_jsd" in metrics:
        log.info("PREDICTED VS ACTUAL WORDS")
        log.info(f"  Year            : {metrics.get('pred_actual_year')}")
        log.info(f"  Top-N           : {metrics.get('pred_actual_topn')}")
        log.info(f"  JSD             : {metrics.get('pred_actual_jsd'):.4f}")
        log.info(f"  Cosine          : {metrics.get('pred_actual_cosine'):.4f}")
        log.info(f"  Top-N overlap   : {metrics.get('pred_actual_topn_overlap'):.4f}")
    log.info(f"{'─'*50}\n")

    # Save metrics
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    import json
    metrics_path = OUTPUT_DIR / "eval_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"Metrics saved → {metrics_path}")

    return metrics


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    model, data, train_idx, test_idx = train()

    metrics = evaluate(model, data, test_idx, CONFIG)

    # ── Quick prediction demo ─────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("PREDICTION DEMO")
    log.info("=" * 60)

    T_star = float(CONFIG.get("prediction_year", data["times"].max())) + 0.5
    top_indices, word_probs, pi_k = model.predict_words(T_star, top_n=30)

    vocab = data["vocab"]
    print(f"\nPredicted top words at T*={T_star:.2f}:")
    print("  " + ", ".join(vocab[i] for i in top_indices))

    print(f"\nPredicted topic proportions:")
    for k, p in enumerate(pi_k):
        print(f"  Topic {k:2d}: {p:.4f}")