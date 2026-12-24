import torch

def subsample_keep_probs(counts: torch.Tensor,
                         t: float = 1e-5) -> torch.Tensor:
    """
    Returns the float64 keep probability for every vocabulary word.
    """
    f = counts / torch.sum(counts)
    prob = torch.ones_like(counts)
    return prob.minimum(torch.sqrt(t/f)) 