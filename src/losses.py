import torch
import torch.nn.functional as F
from .utils import (
    NORMAL_GLOBAL_IDX, GLOBAL_CLASSES,
    KERMANY_GLOBAL_INDICES, OCTC8_GLOBAL_INDICES,
    DOMAIN_KERMANY, DOMAIN_OCTC8,
)

def _global_to_local(labels, valid_global_indices):
    """
    Convert global class IDs to local dataset IDs without indexed assignment.
    This implementation is robust on Apple MPS as well as CUDA/CPU.
    """
    valid = torch.as_tensor(
        valid_global_indices, dtype=labels.dtype, device=labels.device
    )
    matches = labels.unsqueeze(1).eq(valid.unsqueeze(0))
    ok = matches.any(dim=1)

    if not bool(ok.all().item()):
        invalid = labels[~ok].detach().cpu().tolist()
        raise ValueError(
            f"Targets {invalid} are outside valid global IDs "
            f"{list(valid_global_indices)}."
        )

    return matches.to(torch.long).argmax(dim=1)

def heterogeneous_cross_entropy(logits, labels, domains, label_smoothing=0.0):
    """
    Domain-aware CE. This is critical because OCT2017 has only four valid labels
    while the global tensor has eight columns. Label smoothing is applied only
    inside each dataset's valid class space, never to masked -1e4 logits.
    """
    loss_sum = logits.new_tensor(0.0)
    count = 0
    specs = [
        (domains == DOMAIN_KERMANY, KERMANY_GLOBAL_INDICES),
        (domains == DOMAIN_OCTC8, OCTC8_GLOBAL_INDICES),
    ]
    for mask, valid in specs:
        if mask.any():
            local_logits = logits[mask][:, valid]
            local_targets = _global_to_local(labels[mask], valid)
            loss_sum = loss_sum + F.cross_entropy(
                local_logits,
                local_targets,
                label_smoothing=label_smoothing,
                reduction="sum",
            )
            count += int(mask.sum().item())
    if count == 0:
        raise ValueError("Empty batch passed to heterogeneous_cross_entropy")
    return loss_sum / count

def sinkhorn_ot_loss(a, b, epsilon=0.05, iterations=20):
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    cost = 1.0 - a @ b.t()
    n, m = cost.shape
    K = torch.exp(-cost / epsilon).clamp_min(1e-8)
    r = torch.full((n,), 1.0 / n, device=cost.device)
    c = torch.full((m,), 1.0 / m, device=cost.device)
    u = torch.ones_like(r)
    v = torch.ones_like(c)
    for _ in range(iterations):
        u = r / (K @ v + 1e-8)
        v = c / (K.t() @ u + 1e-8)
    transport = u[:, None] * K * v[None, :]
    return (transport * cost).sum()

def js_divergence_from_logits(p_logits, q_logits):
    p = F.softmax(p_logits, dim=-1)
    q = F.softmax(q_logits, dim=-1)
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p + 1e-8) - torch.log(m + 1e-8))).sum(dim=-1)
    kl_qm = (q * (torch.log(q + 1e-8) - torch.log(m + 1e-8))).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm).mean()

def supervised_contrastive_loss(z, labels, temperature=0.10):
    z = F.normalize(z, dim=-1)
    sim = z @ z.t() / temperature
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    B = labels.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=z.device)
    pos = labels[:, None].eq(labels[None, :]) & (~eye)
    exp_sim = torch.exp(sim).masked_fill(eye, 0.0)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
    positives_per_row = pos.sum(dim=1)
    valid = positives_per_row > 0
    if not valid.any():
        return z.new_tensor(0.0)
    mean_log_prob_pos = (log_prob * pos).sum(dim=1) / positives_per_row.clamp_min(1)
    return -mean_log_prob_pos[valid].mean()

def diversity_loss(prototypes):
    p = F.normalize(prototypes, dim=-1)
    sim = p @ p.t()
    eye = torch.eye(sim.shape[0], device=sim.device, dtype=torch.bool)
    return (sim.masked_select(~eye) ** 2).mean()

def normal_relative_residual_loss(outputs, labels):
    normal_mask = labels == NORMAL_GLOBAL_IDX
    if not normal_mask.any() or outputs.get("normal_reference") is None:
        return labels.new_tensor(0.0, dtype=torch.float32)
    r = outputs["residual_map"][normal_mask].flatten(2).transpose(1, 2)
    ref = outputs["normal_reference"][normal_mask]
    original = r + ref
    # Scale-invariant residual energy. Detaching denominator avoids a trivial
    # solution where the model only inflates the feature magnitude.
    ratio = r.norm(dim=-1) / (original.detach().norm(dim=-1) + 1e-6)
    return ratio.clamp(max=5.0).mean()

def compute_losses(model, outputs, labels, domains, cfg, aux_scale=1.0):
    lcfg = cfg["loss"]
    label_smoothing = cfg["train"].get("label_smoothing", 0.0)

    cls = heterogeneous_cross_entropy(
        outputs["logits"], labels, domains, label_smoothing=label_smoothing
    )
    total = lcfg["cls"] * cls
    parts = {"cls": cls}

    if cfg["model"].get("enable_prototype_transport", True):
        kp, cp = model.bridge.shared_prototypes()
        pt = sinkhorn_ot_loss(
            kp, cp,
            epsilon=lcfg["sinkhorn_epsilon"],
            iterations=lcfg["sinkhorn_iterations"],
        )
    else:
        pt = cls.new_tensor(0.0)
    total = total + aux_scale * lcfg["prototype_transport"] * pt
    parts["prototype_transport"] = pt

    if outputs["cf_logits"] is not None:
        # Global tensors are safe here because both views use the same domain mask.
        cf = js_divergence_from_logits(outputs["logits"], outputs["cf_logits"])
    else:
        cf = cls.new_tensor(0.0)
    total = total + aux_scale * lcfg["counterfactual"] * cf
    parts["counterfactual"] = cf

    con = supervised_contrastive_loss(
        outputs["embedding"], labels, lcfg["contrastive_temperature"]
    )
    total = total + aux_scale * lcfg["contrastive"] * con
    parts["contrastive"] = con

    if cfg["model"].get("enable_nar", True):
        nar = normal_relative_residual_loss(outputs, labels).to(cls.dtype)
    else:
        nar = cls.new_tensor(0.0)
    total = total + aux_scale * lcfg["normal_residual"] * nar
    parts["normal_residual"] = nar

    div = (
        diversity_loss(model.bridge.kermany_prototypes)
        + diversity_loss(model.bridge.octc8_prototypes)
    )
    if cfg["model"].get("enable_nar", True):
        div = div + diversity_loss(model.nar.prototypes)
    total = total + aux_scale * lcfg["prototype_diversity"] * div
    parts["prototype_diversity"] = div

    parts["aux_scale"] = cls.new_tensor(float(aux_scale))
    parts["total"] = total
    return total, parts
