import torch

def poly_term_derivative(c: float, x: float, n: float) -> torch.Tensor:
    """
    Compute the derivative of a polynomial term c * x^n at point x.
    
    Args:
        c: coefficient of the term
        x: point at which to evaluate the derivative
        n: exponent of the term
    
    Returns:
        The value of the derivative at point x as a tensor
    """
    c = torch.as_tensor(c)
    x = torch.as_tensor(x)
    n = torch.as_tensor(n)
    co = torch.mul(c,n)
    result = torch.mul(co, x**(n-1))
    return result
    pass