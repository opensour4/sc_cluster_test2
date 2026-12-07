"""Profile-driven BF16 transformer core operating on the model's native parameters."""
import torch
from torch.nn import functional as F

from ..codec import COUNT_SIZE, COUNT_START
from .attention import AttentionDispatcher
from .gemm_ppu import CachedProjection, CachedWeight
from .swiglu import packed_swiglu


class _QkvAttention(torch.autograd.Function):
    """Own the packed QKV allocation until the inverse rotary transform in backward."""

    @staticmethod
    def forward(ctx, x, master, projection, dispatcher, axis, heads, rope, accumulate):
        from .rms_rope import rotate_fresh
        batch, length, width = x.shape
        qkv = projection.product(x).view(batch, length, heads, 3, width // heads)
        rotate_fresh(qkv, rope, projection.profile.rope_warps)
        fwd, ctx.bwd = dispatcher.routes.for_axis(axis)
        ctx.scale = qkv.size(-1) ** -0.5
        ctx.deterministic = torch.are_deterministic_algorithms_enabled()
        out, lse = dispatcher.forward(fwd, *qkv.unbind(3), ctx.scale)
        ctx.projection, ctx.dispatcher, ctx.rope = projection, dispatcher, rope
        ctx.accumulate = accumulate
        ctx.save_for_backward(x, qkv, out, lse, projection.value)
        return out.reshape(batch, length, width)

    @staticmethod
    def backward(ctx, dy):
        from .rms_rope import rotate_fresh
        x, qkv, out, lse, _ = ctx.saved_tensors
        packed = ctx.dispatcher.backward(ctx.bwd, dy.reshape_as(out), qkv, out, lse,
                                         ctx.scale, ctx.deterministic)
        rotate_fresh(packed, ctx.rope, ctx.projection.profile.rope_warps, inverse=True)
        dx, dw = ctx.projection.gradients(packed.flatten(-3), x, ctx.accumulate)
        return dx, dw, None, None, None, None, None, None


class FusedTransformer:
    def __init__(self, model):
        if not model.lm_head.weight.is_cuda:
            raise RuntimeError(f"Profile {model.opt_profile.name} requires a CUDA-compatible BF16 accelerator")
        self.profile = model.opt_profile
        self.attention = AttentionDispatcher(self.profile, model.fa_wheel_dir)
        try:
            from .rms_rope import add_norm
        except ImportError as exc:
            raise RuntimeError(f"Profile {self.profile.name} requires Triton") from exc
        self.add_norm = add_norm
        self.blocks = []
        self.caches = []
        self.fallback_count = 0
        for axis, block in zip(model.config.attention_axes, model.transformer.h):
            attn, mlp = block.attn, block.mlp
            qkv = CachedProjection("qkv", self.profile, attn.qkv.weight)
            proj = CachedProjection("proj", self.profile, attn.proj.weight)
            gate = CachedProjection("w12", self.profile, mlp.w12.weight)
            down = CachedProjection("w3", self.profile, mlp.down_proj.weight)
            self.caches.extend((qkv, proj, gate, down))
            self.blocks.append((axis, block.norm_1, block.norm_2, qkv, proj, gate, down))
        transposed = [p for p in self.caches if p.transposed is not None]
        self.patch_weight = CachedWeight(model.patch_proj.weight)
        self.depatch_weight = CachedWeight(model.depatch_expand.weight)
        self.head_weight = CachedWeight(model.lm_head.weight)
        self.caches.extend((self.patch_weight, self.depatch_weight, self.head_weight))
        self.values = [p.value for p in self.caches]
        self.masters = [p.weight for p in self.caches]
        self.transposed = [p.transposed for p in transposed]
        self.transpose_sources = [p.value.T for p in transposed]
        masters = set(self.masters)
        self.other_params = [p for p in model.parameters() if p not in masters]

    @torch.no_grad()
    def refresh_step_caches(self):
        torch._foreach_copy_(self.values, self.masters)
        if self.transposed:
            torch._foreach_copy_(self.transposed, self.transpose_sources)

    def clear_step_grads(self):
        # Micro zero overwrites the projection gradients. Preserve all DDP bucket views.
        grads = [p.grad for p in self.other_params if p.grad is not None]
        if grads:
            torch._foreach_zero_(grads)

    def __call__(self, states, groups, heads, rope, final_norm, accumulate):
        previous, update = "L", None
        x = states.to(torch.bfloat16).contiguous()
        for axis, norm1, norm2, qkv, proj, gate, down in self.blocks:
            x, z = self.add_norm(x, update, norm1.weight, groups, axis != previous, self.profile)
            if self.attention.routes.for_axis(axis) == ("sdpa", "sdpa"):
                from ..layers import rotate
                packed = qkv(z, accumulate).view(*z.shape[:2], heads, 3, z.size(-1) // heads)
                if axis == "L":
                    q, k, v = packed.unbind(3)
                    packed = torch.stack((rotate(q, rope), rotate(k, rope), v), dim=3)
                attention = self.attention(packed, axis).reshape_as(z)
            else:
                attention = _QkvAttention.apply(z, qkv.weight, qkv, self.attention, axis, heads,
                                                rope if axis == "L" else None, accumulate)
            x, z = self.add_norm(x, proj(attention, accumulate), norm2.weight, groups, False, self.profile)
            if self.profile.gate_pipeline is None:
                update = down(packed_swiglu(gate(z, accumulate), self.profile.swiglu), accumulate)
            else:
                from .gate_pipeline import pipelined_mlp
                update = pipelined_mlp(z, gate, down, accumulate)
            previous = axis
        _, result = self.add_norm(x, update, final_norm.weight, groups, previous != "L", self.profile)
        return result


def run_13layer_blocks(model, states, *, accumulate=None):
    """Timeable core from embedded [cells, patch tokens, width] through the final norm."""
    return model.run_13layer_blocks(states, accumulate=accumulate)


def _patch_projection(model, codes, embeddings, weight):
    layout = model.layout
    slots, width = layout.patch_size, model.config.n_embd
    weights = weight.reshape(-1, slots, width).transpose(0, 1)
    table = (weights @ embeddings.T).transpose(1, 2).contiguous()
    if model.opt_profile.patch_lookup:
        from .patch_lookup import lookup_patch
        return lookup_patch(codes, table, 16, 64)
    # Fill BF16 selectors directly to avoid a full-size int64 one-hot intermediate.
    selector = table.new_zeros((*codes.shape, table.size(1)))
    selector.scatter_(-1, codes.unsqueeze(-1), 1.)
    return selector.flatten(-2) @ table.flatten(0, 1)


def embed_patches(model, ids, metadata, patch_weight=None):
    layout, embed = model.layout, model.transformer.wte
    body = ids[:, layout.prefix:layout.seq_length]
    controls = metadata["control_token_ids"]
    if model.opt_profile.patch_lookup:
        from .patch_lookup import patch_codes
        control, response = patch_codes(controls, body, model.gene_perm, model.num_patches,
                                        layout.patch_size, layout.mask_token)
    else:
        def dense_codes(tokens):
            tokens = tokens.index_select(1, model.gene_perm)
            codes = torch.where(tokens == layout.mask_token, COUNT_SIZE + 1, tokens - COUNT_START)
            return F.pad(codes, (0, model.gene_pad), value=COUNT_SIZE).view(len(ids), model.num_patches, -1)
        control, response = dense_codes(controls), dense_codes(body)

    # One embedding backward for all used rows, including the small count table.
    boundary = ids[:, :layout.prefix]
    tail = ids[:, layout.seq_length + model.gene_pad:]
    if tail.size(1):
        boundary = torch.cat((boundary, tail), dim=1)
    table, special = embed(torch.cat((model.patch_token_ids, boundary.reshape(-1)))).split(
        (COUNT_SIZE + 2, boundary.numel()))
    special = special.view(*boundary.shape, -1).to(torch.bfloat16)
    weight = model.patch_proj.weight if patch_weight is None else patch_weight
    cw, rw = weight.split(model.config.n_embd // 2)
    patches = torch.cat((_patch_projection(model, control, table, cw),
                         _patch_projection(model, response, table, rw)), dim=-1)
    return torch.cat((special[:, :1], torch.zeros_like(special[:, 1:2]), special[:, 2:layout.prefix],
                      patches, special[:, layout.prefix:]), dim=1)


def readout(model, states, mask, patch_order, *, mask_positions=None, depatch_weight=None, head_weight=None):
    """Compose the count head with each depatch slot before applying it to all cells."""
    layout, width = model.layout, model.config.n_embd
    weight = model.depatch_expand.weight if depatch_weight is None else depatch_weight
    head = model.lm_head.weight if head_weight is None else head_weight
    expand = weight.view(layout.patch_size, width, width)
    heads = (head @ expand).reshape(-1, width)
    end = layout.prefix + model.num_patches
    logits = F.linear(states[:, layout.prefix:end], heads).reshape(len(states), -1, COUNT_SIZE)
    if patch_order:
        return logits
    if mask is not None:
        cell, pos = mask.nonzero(as_tuple=True) if mask_positions is None else mask_positions
        return logits[cell, model.gene_inv_perm[pos - layout.prefix]]
    ordered = logits[:, :layout.genes].index_select(1, model.gene_inv_perm)
    return torch.cat((F.linear(states[:, :layout.prefix], head), ordered, logits[:, layout.genes:],
                      F.linear(states[:, end:], head)), dim=1)
