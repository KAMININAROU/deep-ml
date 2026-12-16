import torch

def matrix_dot_vector(a, b) -> torch.Tensor:
    """
    Compute the product of matrix `a` and vector `b` using PyTorch.
    Inputs can be Python lists, NumPy arrays, or torch Tensors.
    Returns a 1-D tensor of length m, or tensor(-1) if dimensions mismatch.
    """
    # Your implementation here
    a = torch.as_tensor(a,dtype=torch.float64)
    b = torch.as_tensor(b,dtype=torch.float64)

    if a.ndim != 2 or b.ndim != 1 or a.shape[1] != b.shape[0]:
        return torch.tensor(-1)
    return torch.mv(a,b)
