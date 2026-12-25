# Model Integration (ml-service + ModelAdapter)

Two adapters exist: `mock` (default) and `longitudinal` (the trained research model, §4c). Both follow this contract.

## 1. Service boundary
- Container `ml-service` (FastAPI) runs on the internal Docker network only, with no published port.
- `POST /infer` (multipart): a `payload` JSON field matching `LesionSequenceInput`, plus image files named by `image_id`.
- `GET /health` → `{status, adapter, model_name, model_version, is_mock, device:"cuda"|"cpu"}`.
- Caller: `backend/app/workers/inference_worker.py`. It decrypts images to memory (never to disk)
  and sends **only de-identified fields**.
- Timeout: 60 s (NFR-01). Exceeding it raises `model_error`.
- Local dev: `scriptsdevstart_ml_service.ps1` (port 8100). Tests: `cd ml_service; ..ackend.venvScriptspython -m pytest -q tests`.
  The backend suite also mounts this service in-process (`backend/tests/test_analysis.py`), so contract drift fails CI.

## 2. Contract (`ml_service/app/contract.py`, keep identical in `backend/app/schemas/inference.py`; a backend test compares the files)

P3 additions (both backwards compatible): reason code `ambiguous_prediction` (Week 6 Algorithm 4), and optional
per-visit outputs `visits: list[VisitResult]` (Week 8: measured features per visit and an optional single-image
`melanoma_probability`). `change_score` and `uncertainty_score` are bounded to [0, 1]. The listing below is the
P0 draft; the code file is authoritative.
```python
from datetime import date
from typing import Literal, Optional
from pydantic import BaseModel, Field

Modality = Literal["dermoscopic", "clinical_photo", "3d_tbp"]
RiskCategory = Literal["routine_monitoring", "shortened_interval", "specialist_referral"]
ReasonCode = Literal["low_image_quality", "registration_uncertain", "model_disagreement",
                     "out_of_distribution", "model_error", "segmentation_low_confidence"]

class ImageInput(BaseModel):
    image_id: str
    modality: Modality
    sha256: str                          # plaintext hash; key for embedding cache
    # bytes arrive as multipart part named image_id; adapter receives a decoded np.ndarray (H,W,3 RGB uint8)

class VisitInput(BaseModel):
    visit_id: str
    visit_date: date
    days_since_baseline: int
    device_model: Optional[str] = None
    illumination: Optional[str] = None
    polarised: Optional[bool] = None
    images: list[ImageInput]

class ClinicalInput(BaseModel):
    age_band: Optional[str] = None
    sex: Optional[str] = None
    anatomical_site: Optional[str] = None
    fitzpatrick_type: Optional[int] = None
    history: dict = {}

class TreatmentInput(BaseModel):
    treatment_type: str
    treatment_date: date

class LesionSequenceInput(BaseModel):
    lesion_ref: str                      # pseudonymous, never the DB lesion id of a named patient
    visits: list[VisitInput]             # sorted ascending by visit_date
    clinical: ClinicalInput
    treatments: list[TreatmentInput] = []

class ImageResult(BaseModel):
    image_id: str
    mask_png_b64: Optional[str] = None
    mask_confidence: Optional[float] = None
    quality_score: Optional[float] = None
    quality_flags: list[str] = []
    registration_transform: Optional[list[list[float]]] = None   # 3x3
    registration_quality: Optional[float] = None

class PredictionOutput(BaseModel):
    model_name: str
    model_version: str
    is_mock: bool
    risk_score: Optional[float] = Field(None, ge=0, le=1)
    risk_category: Optional[RiskCategory] = None
    change_score: Optional[float] = None
    uncertainty_score: Optional[float] = None
    referral_flag: bool = False
    reason_codes: list[ReasonCode] = []
    attention_weights: dict[str, float] = {}      # visit_id -> weight (sum ~1)
    difference_map_png_b64: Optional[str] = None
    saliency_png_b64: Optional[str] = None
    saliency_passed_check: bool = True
    registration_warning: bool = False
    change_summary: list[str] = []                # template sentences, e.g. "Area increased by 18% since baseline"
    modality_mask: dict[str, bool] = {}           # {"dermoscopic":true,"clinical_photo":false,"3d":false,"metadata":true}
    treatment_response: Optional[Literal["favourable","persistent","progression","pending"]] = None
    images: list[ImageResult] = []
```

## 3. Adapter interface (`ml_service/app/adapters/base.py`)
```python
class ModelAdapter(Protocol):
    name: str
    version: str
    is_mock: bool
    def load(self, artifact_dir: Path) -> None: ...
    def predict(self, seq: LesionSequenceInput, images: dict[str, np.ndarray]) -> PredictionOutput: ...
    def health(self) -> dict: ...
```
Selected by env `MODEL_ADAPTER`: `trained` (alias `longitudinal`) or `mock`. `MODEL_VERSION` is `v2` (default) or `v0.1.0`.
Artifacts live in `MODELS_ROOT/<name>/<version>` (default `/models`); `MODEL_DIR` overrides the whole path. If the variable
is unset the code uses the mock; `.env.example`, Compose and the start scripts set `trained` + `v2`.
**Missing weights:** if any of `MODEL_FILES` is absent, the ml-service starts the mock, logs a warning and sets
`mock_reason="weights_not_found"` in `/health` and in every answer; `register_model sync` makes the mock the active model.
The backend refers every such analysis with reason `model_files_missing` and keeps no score, category, outline or map of the
mock. Banner, result card and clinician PDF show "MOCK MODEL — trained weights not found". `scripts/dev/download_models.ps1` fetches
v2 from `MODEL_RELEASE_URL` and checks SHA-256 (`model_checksums_v2.txt`). Restart both services afterwards.
The registry is in `adapters/__init__.py`: `ADAPTERS = {"mock": MockAdapter, ...}`.

## 4. MockAdapter behaviour (deterministic, for UI and demos; numpy + Pillow only)
- Works at 256 px. Segmentation: luminance → Otsu threshold ignoring the dark dermoscope ring (< 30) → largest
  component not touching the border → holes filled; confidence = solidity (area / convex hull).
- Quality: Laplacian variance (blur), bright-pixel ratio (glare).
- Registration: centroid + principal-axis rotation onto the baseline (3x3, original pixels); quality = IoU of the
  **size-normalised** shapes, so genuine growth is not mistaken for misalignment.
- Features per visit: area vs baseline, Lab colour variation, mirror asymmetry, border irregularity (perimeter²/4πA).
- Difference map: the same function as the trained models (`longitudinal/explain.py`, needs OpenCV): first and aligned
  latest photo side by side, changed areas outlined; none below the registration limit (`difference_map_missing`). Saliency: blurred pigment-darkness inside the latest mask (a stand-in for Grad-CAM++).
- risk_score = sigmoid(-2 + 5·growth per 90 days + 1.5·colour-variation change + 2·asymmetry change) ± 0.03 seeded by
  the image hashes (reproducible). ~0 %/yr growth → ~0.12, ~100 %/yr → ~0.3, ~200 %/yr → ~0.6. Category thresholds 0.35 / 0.65.
- Attention: softmax of visit-to-visit change magnitude.
- Referral: image quality < 0.4, registration < 0.5, segmentation confidence < 0.6, uncertainty > 0.35, a score within
  0.015 of a threshold (`ambiguous_prediction`), or no lesion found in a visit.
- `MOCK_FORCE_ERROR=1` raises an exception (used to test the safety wrapper).
- Always returns `is_mock=True`; its version is the last part of `MODEL_DIR`.

## 4b. Training (P6)
The model is now trained in-house on Google Colab: `training/README.md` (steps, Drive layout, rules) and
`training/notebooks/`. Artifacts arrive as ONNX files + JSON metadata in `MyDrive/melanotrack/models/
melanotrack-longitudinal/<version>/` (e.g. `segmentation.onnx`, `segmentation.json` with input size, mean/std, TTA,
`tau_seg`, metrics). The adapter runs them with ONNX Runtime (CPU) and OpenCV; no torch in the ml-service.
Step 2 adds `classifier.onnx` (inputs 300 px; outputs `logits` over 9 diagnoses, a 256-d `embedding` and the
`features` map), `classifier.json` (temperature, classes, thresholds), `classifier_ood.npz` (Mahalanobis mean,
precision, `tau_ood`) and `classifier_cam.npz` (weights for numpy Grad-CAM, formula in the JSON). Average logits and
embeddings over the 8 TTA views; `melanoma_probability = softmax(logits / T)[MEL]`. Model 0.1.0's OOD distance
alone misses flat-colour, stripe and noise images (0/39 flagged), so the adapter must also refer on low quality,
low segmentation confidence or no lesion found. The ISIC 2020-type melanomas get low probabilities, so do not use
the probability alone as a "routine" signal.
`tau_seg` is a TTA-agreement threshold: for non-mock models the backend uses max(setting, 0.85)
(`trained_model_min_mask_confidence`); the mock uses solidity with 0.6.

## 4c. LongitudinalAdapter (trained model, P6 steps 3-4)
- Files in `MODEL_DIR`: `segmentation.*`, `classifier.*`, `classifier_ood.npz`, `classifier_cam.npz`, `sequence.onnx`,
  `sequence.json` (temperatures, t1/t2, conformal `q_hat`, `tau_mi`, `image_checks`, metrics), `sequence_preprocess.npz`,
  `MODEL_CARD.md`. Every threshold comes from the JSON, so a retrained model needs no code change.
- Code: `ml_service/app/longitudinal/` (`vision`, `register`, `features`, `texture`, `tokens`, `decision`, `explain`). The
  training script imports the same code, so training and serving cannot drift apart. `texture.py` replaces scikit-image,
  whose DLL Smart App Control blocks; it matches scikit-image 0.24 to 6e-16.
- Versions: `0.1.0` uses one conformal quantile for both outcomes (`q_hat` 0.3554); `v2` (grouped split, built by
  `training/sequence/paper_v2/install_v2.py`) has one per outcome (`quantiles`: stable 0.2978, progressed 0.8088).
- Target: "progressed" = melanoma OR suspicious change. Category: risk < t1 (0.1.0: 0.22, v2: 0.1742) routine, < t2
  (0.1.0: 0.51, v2: 0.3928) shortened interval, else specialist referral. t1/t2 are chosen on validation; the UI reads them from `model.thresholds`.
- Referral reasons: blur or glare (`low_image_quality`); not dermoscopic or Mahalanobis distance > τ_OOD
  (`out_of_distribution`); no lesion outlined (`segmentation_low_confidence`); failed alignment
  (`registration_uncertain`); conformal set without exactly one outcome (`ambiguous_prediction`); ensemble mutual
  information > τ_MI (`model_disagreement`).
- Uses at most 6 visits (the first and the latest five) and one image per visit (dermoscopic preferred). Age, sex and
  site are not used: they carry no information about simulated progression.
- Retrain: `fetch_images.py`, `build_sequences.py` (about 1 h 45 min on 7 CPU processes), `train_sequence.py` (about 1 min)
  in `training/sequence/`.
- Switch: give both start scripts the same arguments (`-Model trained -Version v0.1.0`, or `-Model mock`);
  `start_backend.ps1` runs `register_model sync`. By hand (from `backend/`): `register <folder>`, then `activate <name>
  <version>`. A mismatch is stored as
  `model_error` referrals. `activate mock 0.1.0` switches back.

## 5. Integrating another model (checklist)
1. Receive from teammates: weights (TorchScript/ONNX preferred), preprocessing spec, sequence and time-gap
   encoding, segmentation weights + threshold, calibration temperature, category thresholds,
   uncertainty method + referral threshold, conformal quantile, Grad-CAM target layer, `requirements.txt`
   (exact torch/CUDA), 3-5 test sequences with expected outputs, model card + metrics.
2. Copy the files to `ml_service/models/<name>/<version>/` (gitignored; mounted as a volume).
3. Create `ml_service/app/adapters/<name>.py` implementing `ModelAdapter`, mapping their outputs onto `PredictionOutput`.
   Generate `change_summary` from the numeric features with templates (no free text, as in Week 4 M10).
4. Add it to the `ADAPTERS` registry; add torch deps to `ml_service/requirements.txt` (choose the CUDA or CPU wheel).
5. Put the test vectors in `ml_service/tests/vectors/`; `pytest ml_service/tests/test_<name>.py` must match the
   expected outputs within tolerance.
6. Set `MODEL_ADAPTER=<name>`, `MODEL_DIR=/models/<name>/<version>`, then run `docker compose up -d --build ml-service`.
7. `python -m app.scripts.register_model register <folder>` and `activate <name> <version>` (there is no API for this
   yet). With `is_mock=false` the mock watermark is replaced by the research-model one.
8. Update the SKILL.md status table (P6).

## 6. Backend safety wrapper (`backend/app/services/inference.py`), applied to every result
```text
if visits_with_valid_images < 2      -> is_baseline=True, risk_score=None, risk_category=None
on exception / timeout / unreachable / validation error -> referral_flag=True, reason_codes=['model_error'], category=None
if 'not_dermoscopy' in reason_codes (the v2 rejector refused an image) -> referral_flag=True, reason_codes=['not_dermoscopy'], rest of the answer discarded
if output.mock_reason is set (trained files missing) -> referral_flag=True, reason_codes=['model_files_missing'], answer discarded
if output model name/version/is_mock != the active model_versions row -> model_error (watermark must never lie)
if not baseline and no referral and (risk_score or risk_category missing) -> model_error
if any reason code is present        -> referral_flag=True (even if the model forgot the flag)
if any image mask_confidence < SEGMENTATION_CONFIDENCE_THRESHOLD and not mask_confirmed -> referral, add 'segmentation_low_confidence'
if referral_flag                     -> risk_category=None   (DB CHECK also enforces this)
store maps and masks as encrypted stored_files (a doctor-confirmed mask is never overwritten);
write audit 'prediction.create' with model version, outcome and any error
```
Queueing (`POST /lesions/{id}/analyze`): needs recorded consent, a non-excluded visit with scans and an active model;
one queued/running job per lesion (partial unique index). Visits used: non-excluded, with scans, up to the trigger visit.
The input is de-identified: pseudonym-based `lesion_ref`, age band, sex, site, skin type, **yes/no** history only
(free-text notes never leave). Predictions are never replaced: a re-run adds a new row and the newest is "latest".
Worker: `app/workers/inference_worker.py` (`FOR UPDATE SKIP LOCKED`), embedded in the API when `EMBEDDED_WORKER=true`;
a job stuck in `running` for 5 min is re-queued, and failed after 3 attempts.
Embedding cache (NFR-01): the ml-service may cache per-image embeddings keyed by `(image sha256, model_version)`
in `/models/cache/`. The backend sends the sha256 alongside each image so this is possible.
