# Third-party notices

Smart Tracker's own code is licensed under the GNU Affero General Public License v3.0 (`LICENSE`). It uses the work of
others, listed here. "Checked" means a licence file or the package's own metadata was read; "not verified" means no
such proof was found, so check it yourself before you rely on it. This is a list, not legal advice.

## In this repository

| Part | From | Licence | Licence text |
| --- | --- | --- | --- |
| `models/face_detection_yunet_2023mar.onnx`: the face detector YuNet | OpenCV Zoo, Shiqi Yu | MIT, checked | `models/face_detection_yunet_2023mar.LICENSE` |
| `models/vittrack_2023sep.onnx`: the ViT tracker | OpenCV Zoo | Apache-2.0 according to the project; not verified (no licence file came with the model) | `LICENSES/Apache-2.0.txt` |
| `smart_tracker/cand_tracker.yaml`: based on Ultralytics' `botsort.yaml`, changed (its first lines say how) | Ultralytics | AGPL-3.0, checked | `LICENSE` |
| `install/dam4sam-mps-512.patch`, `install/dam4sam-intel.patch`: our changes to DAM4SAM, applied to the downloaded copy | DAM4SAM, which contains Meta's SAM 2 | Apache-2.0, checked | `LICENSES/Apache-2.0.txt` |
| `smart_tracker/web/fonts/Inter-var.woff2`: the Inter font | The Inter Project Authors | SIL Open Font License 1.1, checked | `smart_tracker/web/fonts/Inter-OFL.txt` |
| `smart_tracker/web/prompts/*.svg`: pictures of keys and buttons | Kenney, "Input Prompts" | CC0 (public domain), as stated by the source | `smart_tracker/web/prompts/SOURCE.txt` |

## Downloaded by the setup (not in this repository)

| Part | From | Licence |
| --- | --- | --- |
| Ultralytics (runs the detector) | PyPI | AGPL-3.0, checked |
| Ultralytics' CLIP package | github.com/ultralytics/CLIP | AGPL-3.0, checked |
| YOLO-World model `yolov8s-worldv2.pt` | Ultralytics' release files | not verified for the model file itself |
| MobileSAM model `mobile_sam.pt` | Ultralytics' release files | Apache-2.0 according to the project; not verified for the file |
| CLIP ViT-B/32 model | OpenAI | not verified for the model file itself |
| DAM4SAM (the heavy lock) | github.com/jovanavidenovic/DAM4SAM | Apache-2.0, checked; changed by the patch above |
| SAM 2.1 tiny model (used by DAM4SAM) | Meta | not verified for the model file itself |
| EdgeTAM, code and model (the light lock) | github.com/facebookresearch/EdgeTAM | Apache-2.0, checked |
| VOT toolkit (needed by DAM4SAM; runs in the lock's own process) | PyPI | GPL-3.0, checked |
| dominate (needed by the VOT toolkit's reports) | PyPI | LGPL-3.0 or later, checked |
| edelkrone SDK | PyPI | MIT, checked |
| PyTorch, torchvision, coremltools, NumPy, SciPy, aiortc, PyAV, uvicorn, httpx, segno, python-dotenv, protobuf | PyPI | BSD licences, checked |
| FastAPI, pydantic, bleak, jsonschema, cattrs | PyPI | MIT, checked |
| lap | PyPI | BSD-2-Clause, checked |
| OpenCV (`opencv-python`), OpenAI's Python client, timm | PyPI | Apache-2.0, checked |
| certifi, tqdm, bidict (needed by the above) | PyPI | MPL-2.0 (tqdm: with MIT), checked |
| uv, and a standalone Python 3.11 (only when the Mac has no Python 3.11) | Astral, github.com | not verified |

PyAV and OpenCV come with their own copies of FFmpeg and other libraries; their packages carry those licences. The
packages above bring further small packages; `install/constraints.txt` and `install/dam4sam-requirements.txt` name
every one with its version. The packages' licences were read from their metadata on Apple silicon; the older versions
an Intel Mac gets (`install/constraints-intel.txt`) were not read separately.

The Core ML files in `models/coreml/` are built on your Mac from the models above and stay under those models' licences.

ffmpeg (optional, for a capture device) is a program you install yourself. edelkrone, HeadONE, Panasonic, Xbox and
PlayStation are names of their owners; this project is not made or endorsed by them.
