"""The trained longitudinal model's inference code (Week 6 design), without PyTorch: ONNX Runtime + OpenCV on CPU.

vision.py    per image: outline, melanoma probability, embedding, Grad-CAM, quality checks
features.py  29 measurements per visit       (training/melanotrack_ml/src/features.py without scikit-image)
texture.py   the Lab, GLCM and LBP functions it needs
register.py  cross-visit alignment           (identical copy of training/melanotrack_ml/src/register.py)
tokens.py    per-visit input of the sequence model
decision.py  sequence model, uncertainty gate and category (Week 6, Algorithms 3 and 4)

The training scripts (training/sequence/) import these modules, so training and production compute the same inputs.
"""
