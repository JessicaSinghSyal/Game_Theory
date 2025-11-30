import numpy as np

def compute_social_welfare(returns):
    """Sum of all agent returns."""
    return np.sum(returns)

def compute_variance(returns):
    """Variance of returns."""
    return np.var(returns)

def compute_gini(returns):
    """
    Gini coefficient: measure of inequality.
    0 = perfect equality, 1 = perfect inequality
    """
    sorted_returns = np.sort(returns)
    n = len(returns)
    cumsum = np.cumsum(sorted_returns)
    return (2 * np.sum((np.arange(1, n+1)) * sorted_returns)) / (n * np.sum(sorted_returns)) - (n + 1) / n

def compute_min_max_gap(returns):
    """Gap between worst and best agent."""
    return np.max(returns) - np.min(returns)

def compute_fairness_metrics(returns):
    """Compute all fairness metrics."""
    return {
        'social_welfare': compute_social_welfare(returns),
        'variance': compute_variance(returns),
        'gini': compute_gini(returns),
        'min_max_gap': compute_min_max_gap(returns),
        'min_return': np.min(returns),
        'max_return': np.max(returns)
    }

def compute_transfer_metrics(transfers):
    """
    Compute transfer-related metrics.
    transfers: array of transfer amounts per episode
    """
    return {
        'mean_transfer_magnitude': np.mean(np.abs(transfers)),
        'total_transfer_volume': np.sum(np.abs(transfers)),
        'transfer_frequency': np.count_nonzero(transfers) / len(transfers),
        'budget_balance': np.sum(transfers)  # Should be close to 0
    }