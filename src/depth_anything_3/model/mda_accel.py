"""Near-lossless inference acceleration for MDA (DA3-Giant backbone + DualDPTMogSky head).

``enable(net)`` patches one model instance in place, for inference only (it is called by
src/testing/utils/model_choice.py when MDA_ACCEL=1; see "Faster inference" in README.md). Every patched code path runs only
when autograd is off (``torch.no_grad`` / ``torch.inference_mode``) and falls back to the
original code otherwise. Parameter values do not change, but the backbone's linear weights
are stored in BF16, so do not train a network after enabling it.

What it does. Checked against the native path on the released checkpoint: the backbone
is bitwise equal; the head is bitwise equal for chunks of 2-4 images (378x504 and 504x504)
but not for a chunk of a single image, where cuDNN picks a different TF32 algorithm
(confidence differs by up to ~1%, the size of the native TF32-vs-FP32 difference); the
decode is not bitwise equal to LBFGS (see mog_inference.find_gmm_mode_fast).
  decode    MoG mode decode: one NLL evaluation at the LBFGS decode's own starting
            candidates instead of LBFGS.
  backbone  - no activation checkpoint wrapper at inference
            - cached bicubic resize of the absolute position embedding
            - fused 2D RoPE from Accelerate-Anything, no host sync per call
            - fused LayerScale residual add from Accelerate-Anything
            - linear weights stored in BF16 (autocast casts them on every forward)
  head      - channels-last convolutions, no NCHW<->NHWC conversions
            - the K expert heads + sky head share one 3x3 conv, the experts one grouped 1x1
            - cached UV positional embeddings
            - no activation checkpoint wrapper at inference
Rejected: moving the fusion blocks' 1x1 conv before the bilinear upsample (exact in real
arithmetic, but +3% speed for TF32-level output changes).

The Accelerate-Anything kernels are imported from an installed ``accelerate_anything``
package or from ``$AA_ROOT`` (default: ../Accelerate-Anything next to this repo), tested at
commit ed024b204b20cda0857135a48b4f511a44e2a852. Without them those two ops fall back to
the native code and the fallback is counted in ``STATS``.
"""
import os
import sys
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

STATS = Counter()  # dispatch counts: accelerated calls and fallbacks, per op

_ROPE_TABLE_LEN = 4096  # positions are patch coordinates; 4096 patches = 57k pixels
_INT32_MAX = 2**31 - 1


def _aa_kernels():
    try:
        from accelerate_anything.attention.rope2d import rope2d
        from accelerate_anything.fusion.layerscale_add import layerscale_add
    except ImportError:
        # this file: <repo>/src/depth_anything_3/model/mda_accel.py
        repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        default_root = os.path.join(os.path.dirname(repo), "Accelerate-Anything")
        root = os.environ.get("AA_ROOT", default_root)
        if not os.path.isdir(os.path.join(root, "accelerate_anything")):
            print(f"[mda_accel] Accelerate-Anything not found at {root}; set AA_ROOT", flush=True)
            return None, None
        sys.path.append(root)
        try:
            from accelerate_anything.attention.rope2d import rope2d
            from accelerate_anything.fusion.layerscale_add import layerscale_add
        except ImportError as err:
            print(f"[mda_accel] cannot import Accelerate-Anything kernels: {err}", flush=True)
            return None, None
    return rope2d, layerscale_add


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------
def _patch_backbone(vit, rope2d, layerscale_add, precast_bf16=False):
    native_ckpt = vit.process_attention_checkpoint

    def process_attention_checkpoint(x, block, attn_type="global", pos=None, attn_mask=None):
        if torch.is_grad_enabled():
            return native_ckpt(x, block, attn_type, pos, attn_mask)
        return vit.process_attention(x, block, attn_type, pos, attn_mask)

    vit.process_attention_checkpoint = process_attention_checkpoint

    # The bicubic resize of the absolute position embedding gives the same result for
    # every forward at a given image size; keep a few sizes.
    native_interp = vit.interpolate_pos_encoding
    pe_cache = {}

    def interpolate_pos_encoding(x, w, h):
        if torch.is_grad_enabled():
            return native_interp(x, w, h)
        p = vit.pos_embed
        key = (x.shape[1], w, h, x.dtype, x.device, p.data_ptr(), p._version)
        if key not in pe_cache:
            if len(pe_cache) >= 8:
                pe_cache.pop(next(iter(pe_cache)))
            pe_cache[key] = native_interp(x, w, h)
        return pe_cache[key]

    vit.interpolate_pos_encoding = interpolate_pos_encoding

    rope = vit.rope
    if rope is not None:
        native_rope = rope.forward
        tables = {}

        def rope_forward(tokens, positions):
            d = tokens.shape[-1]
            if (rope2d is None or torch.is_grad_enabled() or not tokens.is_cuda
                    or tokens.dtype not in (torch.float32, torch.bfloat16)
                    or d not in (32, 64, 128)
                    or tokens.shape[0] * tokens.shape[1] > 65535 or tokens.numel() > _INT32_MAX):
                STATS["rope_fallback"] += 1
                return native_rope(tokens, positions)
            key = (tokens.device, tokens.dtype, d)
            if key not in tables:
                # The native tables, built by the native code. Row p only depends on p.
                cos, sin = rope._compute_frequency_components(
                    d // 2, _ROPE_TABLE_LEN, tokens.device, tokens.dtype
                )
                tables[key] = (cos.contiguous(), sin.contiguous())
            STATS["rope"] += 1
            return rope2d(tokens, positions, *tables[key])

        rope.forward = rope_forward

    if precast_bf16:
        # The backbone always runs under BF16 autocast, which casts every linear weight
        # and bias on each forward; cast once instead (same rounding, so same values).
        for m in vit.blocks.modules():
            if isinstance(m, nn.Linear) and m.weight.dtype == torch.float32:
                m.weight.data = m.weight.data.to(torch.bfloat16)
                if m.bias is not None:
                    m.bias.data = m.bias.data.to(torch.bfloat16)
                STATS["precast_linear"] += 1

    for blk in vit.blocks:
        gamma1, gamma2 = getattr(blk.ls1, "gamma", None), getattr(blk.ls2, "gamma", None)
        if layerscale_add is None or gamma1 is None or gamma2 is None:
            continue
        blk.forward = _fused_block_forward(blk, blk.forward, layerscale_add)


def _fused_block_forward(blk, native_forward, layerscale_add):
    def forward(x, pos=None, attn_mask=None):
        if (torch.is_grad_enabled() or blk.training or not x.is_cuda or x.dtype != torch.float32
                or not x.is_contiguous() or x.numel() > _INT32_MAX):
            STATS["layerscale_fallback"] += 1
            return native_forward(x, pos=pos, attn_mask=attn_mask)
        # x + ls(branch) with an FP32 residual: same two roundings as eager, one pass.
        branch = blk.attn(blk.norm1(x), pos=pos, attn_mask=attn_mask)
        x = layerscale_add(x, branch.contiguous(), blk.ls1.gamma)
        x = layerscale_add(x, blk.mlp(blk.norm2(x)).contiguous(), blk.ls2.gamma)
        STATS["layerscale"] += 2
        return x

    return forward


# ---------------------------------------------------------------------------
# MoG head (DualDPTMogSky)
# ---------------------------------------------------------------------------
def _fuse_expert_heads(head):
    """The K expert heads and the sky head share their input: one 3x3 conv for all of them,
    then one grouped 1x1 conv for the experts. The sky's 1x1 conv stays the native module."""
    experts = list(head.scratch.output_conv2_list)
    first = [e[0] for e in experts] + [head.scratch.output_conv2_sky[0]]
    last = [e[2] for e in experts]
    k, cin, mid = len(experts), first[0].in_channels, first[0].out_channels
    cout = last[0].out_channels
    assert all(c.out_channels == cout for c in last)
    ref = first[0].weight
    conv3 = nn.Conv2d(cin, (k + 1) * mid, 3, 1, 1).to(device=ref.device, dtype=ref.dtype)
    conv1 = nn.Conv2d(k * mid, k * cout, 1, 1, 0, groups=k).to(device=ref.device, dtype=ref.dtype)
    with torch.no_grad():
        conv3.weight.copy_(torch.cat([c.weight for c in first], 0))
        conv3.bias.copy_(torch.cat([c.bias for c in first], 0))
        conv1.weight.copy_(torch.cat([c.weight for c in last], 0))
        conv1.bias.copy_(torch.cat([c.bias for c in last], 0))
    conv3 = conv3.to(memory_format=torch.channels_last).requires_grad_(False)
    conv1 = conv1.to(memory_format=torch.channels_last).requires_grad_(False)
    return conv3, conv1, mid, cout


def _patch_head(head):
    from depth_anything_3.model.utils.head_utils import (
        create_uv_grid,
        custom_interpolate,
        position_grid_to_embed,
    )

    head.to(memory_format=torch.channels_last)
    # Kept out of the module tree so state_dict() and .parameters() are unchanged.
    head.__dict__["_accel_heads"] = _fuse_expert_heads(head)
    pe_cache = {}

    def add_pos_embed(x, W, H, ratio=0.1):
        key = (x.shape[1], x.shape[-2], x.shape[-1], W, H, ratio, x.dtype, x.device)
        if key not in pe_cache:
            pw, ph = x.shape[-1], x.shape[-2]
            pe = create_uv_grid(pw, ph, aspect_ratio=W / H, dtype=x.dtype, device=x.device)
            pe = position_grid_to_embed(pe, x.shape[1]) * ratio
            pe_cache[key] = pe.permute(2, 0, 1)[None].contiguous(memory_format=torch.channels_last)
        return x + pe_cache[key]

    native_forward_impl = head._forward_impl
    native_add_pos_embed = head._add_pos_embed

    def forward_impl(feats, H, W, patch_start_idx):
        if torch.is_grad_enabled():
            return native_forward_impl(feats, H, W, patch_start_idx)
        STATS["head"] += 1
        B, _, C = feats[0].shape
        ph, pw = H // head.patch_size, W // head.patch_size
        resized_feats = []
        for stage_idx, take_idx in enumerate(head.intermediate_layer_idx):
            x = head.norm(feats[take_idx][:, patch_start_idx:])
            x = x.reshape(B, ph, pw, C).permute(0, 3, 1, 2)  # channels-last view, no copy
            x = head.projects[stage_idx](x)
            if head.pos_embed:
                x = add_pos_embed(x, W, H)
            resized_feats.append(head.resize_layers[stage_idx](x))

        fused_main, _ = head._fuse(resized_feats)
        h_out = int(ph * head.patch_size / head.down_ratio)
        w_out = int(pw * head.patch_size / head.down_ratio)
        fused_main = custom_interpolate(
            fused_main, (h_out, w_out), mode="bilinear", align_corners=True
        )
        if head.pos_embed:
            fused_main = add_pos_embed(fused_main, W, H)

        k = head.num_experts
        conv3, conv1, mid, cout = head.__dict__["_accel_heads"]
        hidden = F.relu(conv3(fused_main))
        logits = conv1(hidden[:, :k * mid]).permute(0, 2, 3, 1)  # B x h x w x (k*cout)
        sky_conv = head.scratch.output_conv2_sky[2]
        sky_logit = sky_conv(hidden[:, k * mid:]).permute(0, 2, 3, 1)[..., -1]
        main_pred_list, main_conf_list, main_mog_list = [], [], []
        assert not head.ordered_head
        act = head._apply_activation_single
        for i in range(k):
            fmap = logits[..., i * cout:(i + 1) * cout]
            main_pred_list.append(act(fmap[..., :-2], head.activation).squeeze(-1))
            main_mog_list.append(act(fmap[..., -2], "linear"))
            main_conf_list.append(act(fmap[..., -1], head.conf_activation))
        main_mog_list.append(sky_logit)

        main_mog_list = torch.stack(main_mog_list, dim=-1)
        return {
            head.head_main: main_pred_list,
            f"{head.head_main}_conf": main_conf_list,
            "mog_weight": torch.log_softmax(main_mog_list[..., :-1], dim=-1),
            "mog_weight_full": torch.log_softmax(main_mog_list, dim=-1),
            "sky_mask": (main_mog_list.argmax(dim=-1) == main_mog_list.shape[-1] - 1).float(),
        }

    def add_pos_embed_dispatch(x, W, H, ratio=0.1):
        if torch.is_grad_enabled():
            return native_add_pos_embed(x, W, H, ratio)
        return add_pos_embed(x, W, H, ratio)

    head._forward_impl = forward_impl
    head._add_pos_embed = add_pos_embed_dispatch

    native_forward = head.forward

    def forward(feats, H, W, patch_start_idx, chunk_size=8, use_checkpoint=False):
        # Checkpointing only saves memory for a backward pass that inference never runs.
        return native_forward(feats, H, W, patch_start_idx, chunk_size=chunk_size,
                              use_checkpoint=use_checkpoint and torch.is_grad_enabled())

    head.forward = forward


# ---------------------------------------------------------------------------
def enable(net, decode=True, backbone=True, head=True, precast_bf16=True, verbose=True):
    """Patch an MDA network in place for inference only. Returns the list of enabled parts.

    precast_bf16 stores the backbone's linear weights in BF16 (the dtype autocast already
    computes them in), so do not train a network after enabling this.
    """
    if getattr(net, "_mda_accel", None) is not None:
        return net._mda_accel
    enabled = []
    if decode:
        from . import mog_inference

        mog_inference.set_fast_decode(True)
        # The repo imports this module both as src.depth_anything_3... and depth_anything_3...
        for name, module in list(sys.modules.items()):
            if name.endswith("depth_anything_3.model.mog_inference") and module is not None:
                module.set_fast_decode(True)
        enabled.append("decode")
    vit = getattr(getattr(net, "backbone", None), "pretrained", None)
    if backbone and vit is not None and hasattr(vit, "process_attention_checkpoint"):
        rope2d, layerscale_add = _aa_kernels()
        _patch_backbone(vit, rope2d, layerscale_add, precast_bf16=precast_bf16)
        missing = "" if rope2d is not None else " (no Accelerate-Anything kernels)"
        enabled.append("backbone" + missing)
    head_mog = getattr(net, "head_mog", None)
    if head and type(head_mog).__name__ == "DualDPTMogSky":
        _patch_head(head_mog)
        enabled.append("head")
    net._mda_accel = enabled
    if verbose:
        print(f"[mda_accel] enabled: {', '.join(enabled) or 'nothing'}", flush=True)
    return enabled
