import torch
import torch.nn as nn
import torch.nn.functional as F


def sparse_sum(values, indices0, indices1, n):
    if indices0 is None:
        assert (len(indices1.shape) == 1 and values.shape[0] == indices1.shape[0])
    else:
        assert (len(indices0.shape) == 1 and len(indices1.shape) == 1)
        assert (indices0.shape[0] == indices1.shape[0])
    return torch.zeros([n]+list(values.shape)[1:], device=values.device, dtype=values.dtype).index_add(0, indices1, values if indices0 is None else values[indices0])


class LiSA(nn.Module):
    def __init__(self, dataset, alpha, beta):
        super(LiSA, self).__init__()
        self.dataset = dataset
        self.alpha, self.beta = alpha, beta

    def forward(self, x, u, i):
        n, m = self.dataset.num_users, self.dataset.num_items
        xu, xi = torch.split(x, [n, m], dim=0)

        xu_n = F.normalize(xu, dim=1)
        xi_n = F.normalize(xi, dim=1)
        score = (xu_n[u] * xi_n[i]).sum(dim=1, keepdim=True)
        score = torch.sigmoid(score * self.alpha)

        msg_u = self.beta * (xi[i] * score) + (1 - self.beta) * xi[i]
        msg_i = self.beta * (xu[u] * score) + (1 - self.beta) * xu[u]
        du = sparse_sum(torch.ones_like(u), None, u, n).clamp(1).unsqueeze(1)
        di = sparse_sum(torch.ones_like(i), None, i, m).clamp(1).unsqueeze(1)
        div = torch.sqrt(du[u] * di[i]) + 1e-8
        zu = sparse_sum(msg_u / div, None, u, n)
        zi = sparse_sum(msg_i / div, None, i, m)
        return torch.cat([zu, zi], dim=0)
