"""Intel Mac on its GPU (MPS) with PyTorch 2.2.2, the last for Intel Macs: three Ultralytics steps the app runs there
use operations that GPU gets wrong; each is replaced by the same arithmetic in a form it gets right. Applied by
apply() only when an Intel Mac uses the GPU (smart_tracker/dam_paths.py torch_device()); Apple silicon never calls it.
Found and checked by comparing every GPU operation with the CPU on recorded venue frames (DAM4SAM's own: in
install/dam4sam-intel.patch)."""
from __future__ import annotations

_done = False


def apply() -> None:
    global _done
    if _done:
        return
    import torch
    from ultralytics.models.sam.modules import encoders
    from ultralytics.utils import ops

    # 1. clip_boxes: clamp_ on a column view writes wrong values; Ultralytics' own out-of-place path for this MPS bug
    #    (its PR 21878, switched on for macOS 14 only) is the same clamp
    ops.NOT_MACOS14 = False

    # 2. scale_boxes: its in-place -= on the column views of the detections came back wrong (one detection, a view of
    #    the NMS output): the same steps on a CPU copy of the boxes (a few numbers), the result back on the GPU
    scale = ops.scale_boxes

    def scale_boxes(img1_shape, boxes, img0_shape, *a, **k):
        if isinstance(boxes, torch.Tensor) and boxes.device.type == "mps":
            return scale(img1_shape, boxes.detach().cpu(), img0_shape, *a, **k).to(boxes.device)
        return scale(img1_shape, boxes, img0_shape, *a, **k)
    ops.scale_boxes = scale_boxes

    # 3. the outline's (MobileSAM's) point prompt: reads and writes through a boolean mask come back wrong; the same
    #    sums with torch.where (label -1: the not-a-point embedding; label i: + point_embeddings[i])
    embed = encoders.PromptEncoder._embed_points

    def _embed_points(self, points, labels, pad):
        if points.device.type != "mps":
            return embed(self, points, labels, pad)
        points = points + 0.5
        if pad:
            padding_point = torch.zeros((points.shape[0], 1, 2), dtype=points.dtype, device=points.device)
            padding_label = -torch.ones((labels.shape[0], 1), dtype=labels.dtype, device=labels.device)
            points = torch.cat([points, padding_point], dim=1)
            labels = torch.cat([labels, padding_label], dim=1)
        pe = self.pe_layer.forward_with_coords(points, self.input_image_size)
        lab = labels.unsqueeze(-1)
        pe = torch.where(lab == -1, self.not_a_point_embed.weight.expand_as(pe), pe)
        for i, e in enumerate(self.point_embeddings):
            pe = pe + (lab == i).to(pe.dtype) * e.weight
        return pe
    encoders.PromptEncoder._embed_points = _embed_points
    _done = True
