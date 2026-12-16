import torch

def compute_norm(arr: torch.Tensor, norm_type: str) -> float:
    """
    Compute the specified norm of the input tensor.

    'l1', 'l2' and 'linf' are entrywise norms and accept a 1D or 2D tensor.
    'frobenius' is a matrix norm and must raise a ValueError if arr is not 2D.
    

    Returns:
        The computed norm as a float
    """
    arr = arr.double()


    if norm_type == "frobenius":
        if arr.ndim != 2:
            raise ValueError("ValueError")
        return torch.sqrt((arr * arr).sum()).item()     
    elif norm_type == "l1":
        return torch.sum(torch.abs(arr)).item()
    elif norm_type == "l2":
        return torch.sqrt(torch.sum(arr ** 2)).item()
    elif norm_type == "linf":
        return torch.max(torch.abs(arr)).item()
    else:
        raise ValueError("ValueError")    



    # Your code here
    pass
