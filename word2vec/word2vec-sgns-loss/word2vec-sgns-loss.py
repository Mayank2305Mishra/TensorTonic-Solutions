import torch
import torch.nn.functional as F

def _stable_dot(left, right):
    score = torch.dot(left, right)
    if torch.isfinite(score):
        return score

    # Products may overflow before terms of opposite sign cancel.
    from fractions import Fraction
    exact = sum(Fraction(x) * Fraction(y) for x, y in zip(left.tolist(), right.tolist()))
    try:
        return left.new_tensor(float(exact))
    except OverflowError:
        return left.new_tensor(float("inf") if exact > 0 else -float("inf"))


def sgns_loss(center_vec: torch.Tensor, pos_vec: torch.Tensor,
              neg_vecs: torch.Tensor) -> torch.Tensor:
    positive_score = _stable_dot(center_vec, pos_vec)
    negative_scores = torch.stack([_stable_dot(center_vec, row) for row in neg_vecs])
    return F.softplus(-positive_score) + F.softplus(negative_scores).sum()