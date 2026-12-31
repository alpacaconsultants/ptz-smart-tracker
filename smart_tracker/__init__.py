import os as _os

from .dam_paths import intel as _intel

# An Intel Mac's PyTorch 2.2.2 lacks a few operators on its GPU (MPS) that YOLO-World uses (torchvision's nms):
# PyTorch's own fallback runs just those on the CPU. Read when torch is imported, so set here. Apple silicon: unchanged.
# NumPy there is built on OpenBLAS, whose idle thread spun about one core while a lock ran (an i7-9750H: the app 171 %
# -> 97 % of the CPU with one thread); OpenBLAS reads OPENBLAS_NUM_THREADS when NumPy is first imported, so also here.
if _intel():
    _os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    _os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
