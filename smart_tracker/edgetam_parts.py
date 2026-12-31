"""EdgeTAM's four networks (smart_tracker/edgetam.py PARTS) in the form Core ML converts well, with the model's own
weights, and an example input for each to trace and check them with. Only for building the Core ML files
(smart_tracker/coreml_build.py). S = the frame size, F = S / 16, N = F * F, K as in edgetam.py:

  encoder           picture [1,3,S,S] -> fpn0 [1,32,S/4,S/4], fpn1 [1,64,S/8,S/8], fpn2 [1,256,F,F]
  memory_attention  curr [1,N,256], memory [1,K,64], curr_pos [1,N,256], memory_pos [1,K,64], bias [1,1,K] -> [1,N,256]
  mask_decoder      the tracking step: emb, pe, sparse [1,2,256], dense, fpn0, fpn1 -> masks, ious, tokens, score
  memory_encoder    pix [1,256,F,F], mask [1,1,S,S] (already scaled) -> latents [1,512,64] (with the spatial perceiver)"""
from __future__ import annotations

import math

import torch

from edgetam import GLOBAL, K, NMEM, NPTR, PER


class Encoder(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        return tuple(self.p.forward_image(x)["backbone_fpn"])


def _reordered(lin, order):
    """The same projection with its output channels in another order."""
    q = torch.nn.Linear(lin.in_features, lin.out_features)
    with torch.no_grad():
        q.weight.copy_(lin.weight[order])
        q.bias.copy_(lin.bias[order])
    return q


class MemoryAttention(torch.nn.Module):
    """EdgeTAM's memory attention for one fixed memory shape, its rotary position encoding written without complex
    numbers (Core ML has none) and without slicing (Core ML leaves strided slices on the processor on an Intel Mac).
    rope(x) = P(x) * [c|c] + Q(x) * [-s|s], P the projection with its output channels in [even | odd] order, Q in
    [odd | even]; query and key get the same order, so their product is unchanged."""

    def __init__(self, p, size: int):
        super().__init__()
        from sam2.modeling.position_encoding import compute_axial_cis
        self.ma = p.memory_attention
        even, odd = torch.arange(0, 256, 2), torch.arange(1, 256, 2)
        self.proj = torch.nn.ModuleList()
        for layer in self.ma.layers:
            a, c = layer.self_attn, layer.cross_attn_image
            self.proj.append(torch.nn.ModuleList(
                [_reordered(x, order) for x in (a.q_proj, a.k_proj, c.q_proj, c.k_proj)
                 for order in (torch.cat([even, odd]), torch.cat([odd, even]))]))
        q = compute_axial_cis(dim=256, end_x=size // 16, end_y=size // 16)
        m = compute_axial_cis(dim=256, end_x=16, end_y=16)
        kc, ks = torch.ones(K, 128), torch.zeros(K, 128)  # only each picture's 16 x 16 grid has positions
        for i in range(NMEM):
            kc[i * PER + GLOBAL:(i + 1) * PER], ks[i * PER + GLOBAL:(i + 1) * PER] = m.real.float(), m.imag.float()
        for name, c, s in (("q", q.real.float(), q.imag.float()), ("k", kc, ks)):
            self.register_buffer("c" + name, torch.cat([c, c], -1)[None])
            self.register_buffer("s" + name, torch.cat([-s, s], -1)[None])

    def forward(self, curr, memory, curr_pos, memory_pos, bias):
        out = curr + 0.1 * curr_pos
        for layer, (sq, sq2, sk, sk2, cq, cq2, ck, ck2) in zip(self.ma.layers, self.proj):
            t = layer.norm1(out)
            q, k = sq(t) * self.cq + sq2(t) * self.sq, sk(t) * self.cq + sk2(t) * self.sq
            a = layer.self_attn
            out = out + a.out_proj(torch.softmax(q @ k.transpose(1, 2) / math.sqrt(256), -1) @ a.v_proj(t))
            t, m = layer.norm2(out), memory + memory_pos
            q, k = cq(t) * self.cq + cq2(t) * self.sq, ck(m) * self.ck + ck2(m) * self.sk
            a = layer.cross_attn_image
            out = out + a.out_proj(torch.softmax(q @ k.transpose(1, 2) / math.sqrt(256) + bias, -1) @ a.v_proj(memory))
            t = layer.norm3(out)
            out = out + layer.linear2(torch.relu(layer.linear1(t)))
        return self.ma.norm(out)


class MaskDecoder(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.d = p.sam_mask_decoder

    def forward(self, emb, pe, sparse, dense, fpn0, fpn1):
        return self.d(image_embeddings=emb, image_pe=pe, sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                      multimask_output=True, repeat_image=False, high_res_features=[fpn0, fpn1])


class MemoryEncoder(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.m, self.s = p.memory_encoder, p.spatial_perceiver

    def forward(self, pix, mask):
        o = self.m(pix, mask, skip_mask_sigmoid=True)
        return self.s(o["vision_features"], o["vision_pos_enc"][0])[0]


def _picture(size: int) -> torch.Tensor:
    """A smooth made-up scene with one object, as the model gets a picture (the range of a real one)."""
    g = torch.Generator().manual_seed(0)
    x = torch.nn.functional.interpolate(torch.randn(1, 3, 12, 12, generator=g), (size, size), mode="bicubic")
    x[..., size // 3:size // 2, size // 2:size // 2 + size // 10] = torch.tensor([2.0, -1.5, -1.5])[None, :, None, None]
    return x


@torch.no_grad()
def networks(p, size: int) -> dict:
    """The predictor (on the CPU) -> {name: (network, {input name: example})}."""
    f = size // 16
    x = _picture(size)
    img = p.forward_image(x)
    fpn, pos = img["backbone_fpn"], img["vision_pos_enc"][-1]
    sparse, dense = p.sam_prompt_encoder(points=(torch.zeros(1, 1, 2), -torch.ones(1, 1, dtype=torch.int32)),
                                         boxes=None, masks=None)
    mask = torch.full((1, 1, size, size), -10.0)
    mask[..., size // 3:size // 2, size // 2:size // 2 + size // 10] = 10.0
    o = p.memory_encoder(fpn[2], mask, skip_mask_sigmoid=True)
    lat, lat_pos = p.spatial_perceiver(o["vision_features"], o["vision_pos_enc"][0])
    # a full memory: the same picture 7 times, made-up object pointers
    ptr = 0.5 * torch.randn(NPTR, 64, generator=torch.Generator().manual_seed(1))
    memory = torch.cat([lat[0]] * NMEM + [ptr])[None]
    memory_pos = torch.cat([lat_pos[0] + p.maskmem_tpos_enc[NMEM - 1 - i].reshape(1, 64) for i in range(NMEM)]
                           + [torch.zeros(NPTR, 64)])[None]

    def tokens(t):
        return t.flatten(2).permute(0, 2, 1).contiguous()
    attention = MemoryAttention(p, size)
    ins = {"curr": tokens(fpn[2]), "memory": memory, "curr_pos": tokens(pos), "memory_pos": memory_pos,
           "bias": torch.zeros(1, 1, K)}
    assert ins["curr"].shape[1] == f * f
    return {"encoder": (Encoder(p), {"image": x}),
            "memory_attention": (attention, ins),
            "mask_decoder": (MaskDecoder(p), {"emb": fpn[2], "pe": p.sam_prompt_encoder.get_dense_pe(), "sparse": sparse,
                                              "dense": dense, "fpn0": fpn[0], "fpn1": fpn[1]}),
            "memory_encoder": (MemoryEncoder(p), {"pix": fpn[2], "mask": mask})}
