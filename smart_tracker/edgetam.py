"""The light lock: EdgeTAM (Meta; Apache-2.0, github.com/facebookresearch/EdgeTAM, its checkpoints/edgetam.pt), run by
the lock's worker (smart_tracker/dam_worker.py) in place of DAM4SAM when settings.json lockModel is "light"
(smart_tracker/lockmodel.py). Its own SAM 2 video predictor and memory, streamed one picture at a time; no DAM4SAM
distractor memory. Same interface as DAM4SAMTracker for the worker: initialize(image, None, bbox=[x, y, w, h]) and
track(image), each -> {"pred_mask": HxW uint8}.

EdgeTAM has four big networks, each run once a check: the picture encoder, the memory attention, the mask decoder and
the memory encoder. They run from Core ML files built on this Mac (smart_tracker/coreml_build.py, the networks as they
are converted: smart_tracker/edgetam_parts.py), the small bookkeeping between them on the CPU in PyTorch. Without the
files all of it runs in PyTorch.

Environment (set by the app from settings.json): EDGETAM_DIR the EdgeTAM checkout (else third_party/edgetam),
EDGETAM_IMG the frame size (768 or 512; it was trained at 1024). Plain module: imported under DAM4SAM's Python."""
from __future__ import annotations

import os
import sys
from collections import OrderedDict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join("checkpoints", "edgetam.pt")
# the memory attention's one fixed shape: 7 remembered pictures of 512 tokens each (256 global, 256 in a 16 x 16 grid),
# then up to 64 object pointer tokens; unused places are masked out
NMEM, PER, GLOBAL, NPTR = 7, 512, 256, 64
K = NMEM * PER + NPTR
OFF = -1e4  # added to a masked place's attention score
# file name -> the names of its outputs (its inputs' names are read from the file)
PARTS = {"encoder": ["fpn0", "fpn1", "fpn2"], "memory_attention": ["out"],
         "mask_decoder": ["masks", "ious", "tokens", "score"], "memory_encoder": ["latents"]}


def edgetam_dir() -> str:
    return os.environ.get("EDGETAM_DIR") or os.path.join(ROOT, "third_party", "edgetam")


def build(size: int, device: str):
    """EdgeTAM's own video predictor at this frame size, its checkpoint loaded."""
    root = edgetam_dir()
    if root not in sys.path:
        sys.path.insert(0, root)
    import sam2
    if not os.path.abspath(sam2.__file__).startswith(os.path.abspath(root) + os.sep):  # DAM4SAM has a sam2 of its own
        raise ImportError(f"sam2 imported from {sam2.__file__}, not EdgeTAM's {root}")
    import sam2.modeling.backbones.timm as backbone
    from sam2.build_sam import build_sam2_video_predictor
    create = backbone.create_model

    def bare(*a, **k):  # no ImageNet weights from the internet: EdgeTAM's checkpoint sets every weight
        return create(*a, **{**k, "pretrained": False})
    backbone.create_model = bare
    try:
        # the cross-attention's position grid is the only fixed size in its configuration
        return build_sam2_video_predictor("configs/edgetam.yaml", os.path.join(root, CKPT), device=device,
                                          hydra_overrides_extra=[
            f"++model.image_size={size}",
            f"++model.memory_attention.layer.cross_attention.q_sizes=[{size // 16},{size // 16}]"])
    finally:
        backbone.create_model = create


class _Net:
    """One Core ML file: tensors in, CPU tensors out."""

    def __init__(self, folder: str, name: str, unit: str):
        import coremltools as ct
        self.ml = ct.models.MLModel(os.path.join(folder, f"{name}.mlpackage"), compute_units=getattr(ct.ComputeUnit, unit))
        self.ins = [i.name for i in self.ml.get_spec().description.input]
        self.outs = PARTS[name]

    def __call__(self, *xs):
        # contiguous copies: Core ML ignores a NumPy view's strides and would read the wrong numbers
        o = self.ml.predict({n: np.ascontiguousarray(x.detach().float().cpu().numpy()) for n, x in zip(self.ins, xs)})
        return [torch.from_numpy(np.asarray(o[n], dtype=np.float32)) for n in self.outs]


class _MemoryAttention(torch.nn.Module):
    def __init__(self, net: _Net):
        super().__init__()
        self.net = net

    def forward(self, curr, memory, curr_pos=None, memory_pos=None, num_obj_ptr_tokens=0, num_spatial_mem=-1):
        if isinstance(curr, list):
            curr, curr_pos = curr[0], curr_pos[0]
        n, ptr = num_spatial_mem * PER, int(num_obj_ptr_tokens)
        if n + ptr != memory.shape[0] or num_spatial_mem > NMEM or ptr > NPTR:
            raise ValueError(f"a memory of {num_spatial_mem} pictures and {ptr} pointer tokens in {tuple(memory.shape)}")
        mem, pos, bias = torch.zeros(1, K, 64), torch.zeros(1, K, 64), torch.full((1, 1, K), OFF)
        p0 = NMEM * PER
        for to, frm in ((slice(0, n), slice(0, n)), (slice(p0, p0 + ptr), slice(n, n + ptr))):
            mem[0, to], pos[0, to], bias[0, 0, to] = memory[frm, 0], memory_pos[frm, 0], 0.0
        out, = self.net(curr[:, 0][None], mem, curr_pos[:, 0][None], pos, bias)
        return out[0][:, None]


class _MaskDecoder(torch.nn.Module):
    """The tracking step by Core ML; the pick (a box prompt: another shape) by the model's own decoder, whose other
    attributes are passed through."""

    def __init__(self, net: _Net, own):
        super().__init__()
        self.net, self.own = net, own

    def __getattr__(self, k):
        try:
            return super().__getattr__(k)
        except AttributeError:
            return getattr(super().__getattr__("own"), k)

    def forward(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings, multimask_output,
                repeat_image, high_res_features=None):
        if tuple(sparse_prompt_embeddings.shape) == (1, 2, 256) and multimask_output:
            return tuple(self.net(image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings,
                                  *high_res_features))
        return self.own(image_embeddings=image_embeddings, image_pe=image_pe,
                        sparse_prompt_embeddings=sparse_prompt_embeddings,
                        dense_prompt_embeddings=dense_prompt_embeddings, multimask_output=multimask_output,
                        repeat_image=repeat_image, high_res_features=high_res_features)


class _MemoryEncoder(torch.nn.Module):
    """The memory encoder and the spatial perceiver after it, in one file; _Pass then stands in for the perceiver."""

    def __init__(self, net: _Net, pos: torch.Tensor):
        super().__init__()
        self.net, self.pos = net, pos

    def forward(self, pix_feat, masks, skip_mask_sigmoid=False):
        if not skip_mask_sigmoid:
            raise ValueError("the file takes masks that are already scaled")
        lat, = self.net(pix_feat, masks)
        return {"vision_features": lat, "vision_pos_enc": [self.pos.clone()]}


class _Pass(torch.nn.Module):
    def forward(self, x, pos=None):
        return x, pos


class StreamEdgeTAM:
    def __init__(self, size: int, device: str, coreml: str | None = None, unit: str = "CPU_AND_NE"):
        """coreml: the folder of this size's Core ML files, run on `unit` (a coremltools ComputeUnit's name); the rest
        is then on the CPU. None: everything in PyTorch on `device`."""
        self.S, self.dev = size, "cpu" if coreml else device
        nets = {n: _Net(coreml, n, unit) for n in PARTS} if coreml else {}
        self.p = build(size, self.dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev)[:, None, None]
        self.st, self.fi = None, 0
        if nets:
            self._use(nets)

    @torch.inference_mode()
    def _use(self, nets: dict) -> None:
        """The four networks from their files. What does not depend on the picture (the position encodings) is computed
        once by the model's own code."""
        p, s = self.p, self.S
        encoder = nets["encoder"]
        pos = [t.clone() for t in p.forward_image(torch.zeros(1, 3, s, s))["vision_pos_enc"]]
        o = p.memory_encoder(torch.zeros(1, 256, s // 16, s // 16), torch.zeros(1, 1, s, s), skip_mask_sigmoid=True)
        _, mem_pos = p.spatial_perceiver(o["vision_features"], o["vision_pos_enc"][0])

        def forward_image(img):
            fpn = encoder(img)
            return {"vision_features": fpn[-1], "vision_pos_enc": [t.clone() for t in pos], "backbone_fpn": fpn}
        p.forward_image = forward_image
        p.image_encoder = None  # its PyTorch weights are not kept
        p.memory_attention = _MemoryAttention(nets["memory_attention"])
        p.sam_mask_decoder = _MaskDecoder(nets["mask_decoder"], p.sam_mask_decoder)
        p.memory_encoder, p.spatial_perceiver = _MemoryEncoder(nets["memory_encoder"], mem_pos.clone()), _Pass()

    def _prep(self, image):
        t = torch.from_numpy(np.array(image)).to(self.dev).permute(2, 0, 1).float() / 255.0
        t = torch.nn.functional.interpolate(t[None], (self.S, self.S), mode="bilinear", align_corners=False)[0]
        return (t - self.mean) / self.std

    def _state(self, h, w):
        d = torch.device(self.dev)
        return {"images": {}, "num_frames": 0, "offload_video_to_cpu": False, "offload_state_to_cpu": False,
                "video_height": h, "video_width": w, "device": d, "storage_device": d, "point_inputs_per_obj": {},
                "mask_inputs_per_obj": {}, "cached_features": {}, "constants": {}, "obj_id_to_idx": OrderedDict(),
                "obj_idx_to_id": OrderedDict(), "obj_ids": [],
                "output_dict": {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}, "output_dict_per_obj": {},
                "temp_output_dict_per_obj": {}, "consolidated_frame_inds": {"cond_frame_outputs": set(),
                                                                            "non_cond_frame_outputs": set()},
                "tracking_has_started": False, "frames_already_tracked": {}, "frames_tracked_per_obj": {}}

    @torch.inference_mode()
    def initialize(self, image, init_mask=None, bbox=None):
        w, h = image.size
        self.st, self.fi = self._state(h, w), 0
        self.st["images"][0] = self._prep(image)
        self.st["num_frames"] = 1
        x, y, bw, bh = bbox
        _, _, logits = self.p.add_new_points_or_box(self.st, frame_idx=0, obj_id=0,
                                                    box=np.array([x, y, x + bw, y + bh], np.float32))
        return {"pred_mask": (logits[0, 0] > 0).cpu().numpy().astype(np.uint8)}

    @torch.inference_mode()
    def track(self, image, init=False):
        self.fi += 1
        self.st["images"][self.fi] = self._prep(image)
        self.st["num_frames"] = self.fi + 1
        m = None
        for _, _, masks in self.p.propagate_in_video(self.st, start_frame_idx=self.fi, max_frame_num_to_track=0):
            m = (masks[0, 0] > 0).cpu().numpy().astype(np.uint8)
        self.st["images"].pop(self.fi, None)
        for d in (self.st["output_dict"]["non_cond_frame_outputs"],
                  *[v["non_cond_frame_outputs"] for v in self.st["output_dict_per_obj"].values()]):
            for k in [k for k in d if k < self.fi - 40]:  # memory uses the last 7 frames and 16 object pointers
                d.pop(k)
        return {"pred_mask": m}
