"""Model geometry shared by the fixture, training and inference."""

GENES = 18533
CELLS = 128
SUPPORTED_MICRO_GROUPS = (1, 2)
DEFAULT_MICRO_GROUPS = 1
PARAMETER_COUNT = 123_543_040


def default_accumulation(micro_groups):
    """Keep 16 complete groups per rank and optimizer update by default."""
    if micro_groups not in SUPPORTED_MICRO_GROUPS:
        raise ValueError(f"Unsupported microbatch group count: {micro_groups}")
    return 16 // micro_groups


def settings():
    return dict(genes=GENES, cell_set_size=CELLS, n_layer=13, n_embd=640, n_head=10,
                intermediate_size=2560, attention_axes=["L", "N"] * 6 + ["L"], attn_module="SDPA")


def dense_model_flops_per_update(global_cells, cfg=None):
    """Dense training work at the reference packing of two complete sets per forward.

    Each projection counts forward, activation-gradient and weight-gradient GEMMs.
    The input selector is constant, so its projection only has two GEMMs. The
    two small per-slot weight products are amortized over the reference batch.
    """
    from collections.abc import Mapping
    from operator import index

    cells = index(global_cells)
    if cells < 0:
        raise ValueError("global_cells must be nonnegative")
    config = settings() if cfg is None else (cfg if isinstance(cfg, Mapping) else vars(cfg))
    d, hidden = config["n_embd"], config["intermediate_size"]
    group, genes = config["cell_set_size"], config["genes"]
    slots, counts, prefix = 32, 48, 5
    patches = (genes + slots - 1) // slots
    length = prefix + patches + int(genes % slots == 0)
    axes = config["attention_axes"]
    if len(axes) != config["n_layer"] or set(axes) - {"L", "N"}:
        raise ValueError("Expected one L or N axis per layer")
    projection = 6 * length * (4 * d * d + 3 * d * hidden)
    blocks = sum(projection + 12 * length * d * (length if axis == "L" else group)
                 for axis in axes)
    categories = counts + 2  # Count tokens, EOS padding and MASK.
    tokens = slots * patches
    patch_input = 4 * tokens * categories * d
    count_output = 6 * tokens * counts * d
    weight_products = 6 * slots * d * d * (categories + counts)
    reference_cells = 2 * group
    return cells * (blocks + patch_input + count_output + weight_products / reference_cells)
