from itertools import combinations

import torch
import torch.nn.functional as F

from sleep2world.distributed import is_torch_distributed_ready

OBJECTIVES = ("local", "observation", "alignment", "state", "future")


class SlotDiagnostics:
    def __init__(self, num_slots, slot_dim, device):
        self.scatter = torch.zeros(num_slots, slot_dim, slot_dim, dtype=torch.float64, device=device)
        self.cosine = self.scatter.new_zeros(num_slots, num_slots)
        self.count = self.scatter.new_zeros(())

    @torch.no_grad()
    def update(self, hidden, length):
        for night, n in zip(hidden, length.tolist(), strict=True):
            slots = night[:n].reshape(n, *self.scatter.shape[:2]).double()
            unit = F.normalize(slots, dim=-1).transpose(0, 1).flatten(1)
            self.cosine.addmm_(unit, unit.T)
            # Center each night before pooling so between-night offsets cannot hide temporal collapse.
            centered = (slots - slots.mean(0)).transpose(0, 1)
            self.scatter.baddbmm_(centered.transpose(1, 2), centered)
            self.count += n

    def metrics(self):
        if is_torch_distributed_ready():
            for value in (self.count, self.scatter, self.cosine):
                torch.distributed.all_reduce(value)
        cosine = self.cosine / self.count
        eigenvalues = torch.linalg.eigvalsh(self.scatter / self.count).clamp_min(0)
        energy = eigenvalues.sum(-1)
        proportions = eigenvalues / energy[:, None].clamp_min(torch.finfo(eigenvalues.dtype).tiny)
        rank = torch.special.entr(proportions).sum(-1).exp().masked_fill(energy == 0, 0)
        metrics = {}
        for i in range(len(cosine)):
            metrics[f"val_slot_{i + 1}_variance"] = eigenvalues[i].mean()
            metrics[f"val_slot_{i + 1}_effective_rank"] = rank[i]
            for j in range(i, len(cosine)):
                metrics[f"val_slot_cosine_{i + 1}_{j + 1}"] = cosine[i, j]
        return metrics


def gradient_metrics(losses, parameters):
    params = tuple(p for p in parameters if p.requires_grad)
    gradients, norms, metrics = {}, {}, {}

    def dot(left, right):
        # The branches need not use all the same parameters. Missing coordinates contribute zero.
        products = [torch.dot(left[p], right[p]) for p in left if p in right]
        return torch.stack(products).sum() if products else params[0].new_zeros(())

    for name in OBJECTIVES:
        loss = losses[name]
        gradients[name] = {}
        if loss.requires_grad:
            values = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
            gradients[name] = {i: g.flatten().float() for i, g in enumerate(values) if g is not None}
        norms[name] = dot(gradients[name], gradients[name]).sqrt()
        metrics[f"train_grad_norm_{name}"] = norms[name]
    for a, b in combinations(OBJECTIVES, 2):
        metrics[f"train_grad_cosine_{a}_{b}"] = dot(gradients[a], gradients[b]) / (norms[a] * norms[b])
    return metrics
