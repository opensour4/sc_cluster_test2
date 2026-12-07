"""Probability-weighted cross entropy for masked count tokens."""
from __future__ import annotations

import torch
from torch.nn import functional as F
from .interfaces import LossResult
from .codec import COUNT_SIZE, COUNT_START


class ResponseCrossEntropy:
    """Weight each masked count by the inverse of its corruption probability.

    Args:
        layout: Explicit response layout, including the configured cell-set size.
    """

    loss_metric_names = ("gene_loss", "total_loss", "nt_loss", "response_loss")

    def __init__(self, layout):
        self.layout = layout

    def _patch_losses(self, ctx, output, *, reduce_rows=False):
        from .ops.masked_ce import masked
        layout = self.layout
        if (output.metadata.get("response_contract_sha256") != layout.sha256
                or ctx.token_ids.shape != (len(output.logits), layout.block_size)
                or output.metadata["gene_perm"].shape != (layout.genes,)):
            raise ValueError("Patch-order logits and labels require the same count layout")
        return masked(output.logits, ctx.mask_indices, ctx.token_ids, ctx.p_mask, output.metadata["gene_perm"],
                      layout.prefix, COUNT_START, 64, 4, reduce_rows)

    def training_loss(self, ctx, output):
        """Scalar-only BF16 training readout, normalized over all cells and genes."""
        if "gene_perm" in output.metadata:
            values = self._patch_losses(ctx, output, reduce_rows=True)
        else:
            positions = output.metadata.get("mask_positions", ctx.mask_indices)
            labels = ctx.token_ids[positions] - COUNT_START
            values = F.cross_entropy(output.logits.float(), labels, reduction="none") / ctx.p_mask[positions]
        return values.sum() / (len(ctx.token_ids) * (self.layout.genes + 1))

    def compute(self, ctx, output):
        """Average weighted masked CE over all cells, including zero-mask cells."""
        if "gene_perm" in output.metadata:
            normalized = self._patch_losses(ctx, output).sum(dim=1) / (self.layout.genes + 1)
            return self._metrics(ctx, normalized)
        logits, mask = output.logits.float(), ctx.mask_indices
        expected = self.layout.sha256
        if (output.metadata.get("response_contract_sha256") != expected
                or logits.shape[-1] != COUNT_SIZE or ctx.token_ids.shape[1] != self.layout.block_size
                or torch.any(mask[:, :self.layout.prefix]) or torch.any(mask[:, self.layout.seq_length:])):
            raise ValueError("Loss input does not match the new count/layout contract")
        labels = ctx.token_ids[mask] - COUNT_START
        if torch.any((labels < 0) | (labels >= COUNT_SIZE)):
            raise ValueError("Only Y count positions may be supervised")
        selected = logits if output.metadata.get("is_logits_masked_only") else logits[mask]
        if selected.shape != (int(mask.sum()), COUNT_SIZE):
            raise ValueError("Masked logits and labels are misaligned")
        per_cell = torch.zeros(len(mask), dtype=torch.float32, device=logits.device)
        if len(labels):
            probabilities = ctx.p_mask[mask].float()
            if torch.any(probabilities <= 0):
                raise ValueError("Masked positions require positive mask probability")
            weighted = F.cross_entropy(selected, labels, reduction="none") / probabilities
            per_cell.scatter_add_(0, mask.nonzero(as_tuple=True)[0], weighted)
        else:
            per_cell = per_cell + logits.sum() * 0
        normalized = per_cell / (self.layout.genes + 1)
        return self._metrics(ctx, normalized)

    def _metrics(self, ctx, normalized):
        mask = ctx.mask_indices
        value = normalized.mean()
        nt = ctx.token_ids[:, 2] == self.layout.nt_token
        metrics = {"loss": float(value.detach()), "gene_loss": float(value.detach()),
            "total_loss": float(value.detach()), "mask_rate": float(mask.float().mean()),
            "eligible_mask_rate": float(mask[:, self.layout.prefix:self.layout.seq_length].float().mean()),
            "eligible_genes": float(self.layout.genes), "nt_fraction": float(nt.float().mean())}
        weights = {}
        for name, flag in (("nt_loss", nt), ("response_loss", ~nt)):
            count = int(flag.sum())
            if count:
                metrics[name] = float(normalized.detach()[flag].mean())
                weights[name] = count
        return LossResult(value, metrics, metadata={"loss_metric_weights": weights})
