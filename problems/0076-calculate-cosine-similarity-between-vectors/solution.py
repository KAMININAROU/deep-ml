import torch
import torch.nn.functional as F

def cosine_similarity(v1: torch.Tensor, v2: torch.Tensor) -> float:
    """
    Calculate the cosine similarity of two vectors using PyTorch.
    Args:
        v1 (torch.Tensor): 1D tensor representing the first vector.
        v2 (torch.Tensor): 1D tensor representing the second vector.
    Returns:
        float: The cosine similarity of the two vectors.
    """
    vector1 = torch.as_tensor(v1,dtype=torch.float64)
    vector2 = torch.as_tensor(v2,dtype=torch.float64)

    if vector1.ndim != 1 or vector2.ndim != 1 or vector1.shape != vector2.shape:
        raise ValueError("!")
    if vector1.numel() == 0:
        raise ValueError("!")
    if torch.all( vector1 == 0) or torch.all(vector2 == 0):
        raise ValueError("1")

    return F.cosine_similarity(vector1, vector2, dim=0).item()

    # Implement your code here
    pass