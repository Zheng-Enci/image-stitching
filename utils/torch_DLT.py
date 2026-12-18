import os

import torch

def tensor_DLT(
        src_p: torch.Tensor, dst_p: torch.Tensor
) -> torch.Tensor:
    bs, _, _ = src_p.shape

    ones = torch.ones(bs, 4, 1)
    if os.environ["DEVICE"] == "cuda":
        ones = ones.cuda()
    xy1 = torch.cat((src_p, ones), 2)
    zeros = torch.zeros_like(xy1)
    if torch.cuda.is_available():
        zeros = zeros.cuda()

    xyu, xyd = torch.cat((xy1, zeros), 2), torch.cat((zeros, xy1), 2)
    m1 = torch.cat((xyu, xyd), 2).reshape(bs, -1, 6)
    m2 = torch.matmul(
        dst_p.reshape(-1, 2, 1),
        src_p.reshape(-1, 1, 2),
    ).reshape(bs, -1, 2)

    a = torch.cat((m1, -m2), 2)
    b = dst_p.reshape(bs, -1, 1)

    h8 = torch.matmul(torch.inverse(a), b).reshape(bs, 8)
    
    return torch.cat((h8, ones[:, 0, :]), 1).reshape(bs, 3, 3)