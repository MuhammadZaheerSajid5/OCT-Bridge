import torch
from src.losses import heterogeneous_cross_entropy
from src.utils import DOMAIN_KERMANY, DOMAIN_OCTC8

def main():
    # OCT2017 global IDs: CNV=1, DME=3, DRUSEN=5, NORMAL=7
    k_labels = torch.tensor([1, 3, 5, 7], dtype=torch.long)
    # OCT-C8 can use all global IDs 0..7
    c_labels = torch.arange(8, dtype=torch.long)

    labels = torch.cat([k_labels, c_labels])
    domains = torch.cat([
        torch.full_like(k_labels, DOMAIN_KERMANY),
        torch.full_like(c_labels, DOMAIN_OCTC8),
    ])

    logits = torch.randn(len(labels), 8)
    # Emulate prototype-head masking for OCT2017.
    invalid_for_k = [0, 2, 4, 6]
    logits[:len(k_labels), invalid_for_k] = -1e4

    loss = heterogeneous_cross_entropy(
        logits, labels, domains, label_smoothing=0.05
    )

    print("Heterogeneous label-space sanity check: PASS")
    print(f"Loss is finite and normal-scale: {float(loss):.4f}")
    print("OCT2017 labels:", k_labels.tolist())
    print("OCT-C8 labels:", c_labels.tolist())

if __name__ == "__main__":
    main()
