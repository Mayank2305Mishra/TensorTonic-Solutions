import torch

def skipgram_pairs(token_ids: torch.Tensor, window: int) -> torch.Tensor:
    """
    Returns the ordered center-context pairs as an int64 tensor.
    """
    out = []
    for p , t in enumerate(token_ids.tolist()):
        start = max(0 , p - window)
        end = min(len(token_ids) , p + window + 1)
        for idx in range(start , end):
            if idx != p:
                out.append([t , int(token_ids[idx])])
    return torch.tensor(out , dtype = torch.int64).reshape(-1 ,2)
                