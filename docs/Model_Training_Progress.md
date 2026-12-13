# MelanoTrack · Model Training Progress

*Project: Longitudinal Multimodal AI for Early Prediction of Melanoma Progression and Treatment Response*
*Team: Aaditya Rajvinod, Sriram · Mentor: Dr. Satheesha T.Y. · Status as of 13 December 2026*

## 1. Summary

- The web platform (hospital, doctor, patient and admin portals) is complete. The trained models now **run inside
  it**, labelled "RESEARCH MODEL — NOT FOR CLINICAL USE". The stand-in (mock) model stays the default until we switch.
- All three models are trained, exported to ONNX and verified on a laptop CPU. Steps 1 and 2 were trained on Google
  Colab (free T4 GPU), step 3 on the laptop:
  - **Step 1, lesion segmentation (U-Net):** test Dice **0.907** (Week 5: 0.900).
  - **Step 2, melanoma classifier (EfficientNet-B3):** on the same 430 test images, AUROC **0.870** (best Week 9 model:
    0.802). On 3,673 images from patients never seen in training it reaches AUROC **0.934**, with a calibration error
    of 0.010.
  - **Step 3, sequence model (five GRU + attention networks):** AUROC **0.961** on **simulated** follow-up visits of
    the test lesions, against 0.684 for a single image.
- Still needed: **real repeat-visit data**. The step 3 result shows that the method works on simulated change. It does
  not show how well it works on patients.
- Open points: known gaps (section 7) and decisions where your guidance is needed (section 9).

## 2. The model pipeline (Week 6 design)

| Step | Module | What it does | Status |
|---|---|---|---|
| 1 | M3 segmentation | Draws the lesion outline; 8-view agreement gives a confidence score | ✅ Trained, version 0.1.0 |
| 2 | M5 per-visit encoder | Melanoma probability per image, a 256-number "fingerprint" (embedding) of the image, an "unfamiliar image" score, and a Grad-CAM heat-map | ✅ Trained, version 0.1.0 |
| 3 | M7/M8/M11 sequence model | Reads the fingerprints and measurements of all visits (GRU + attention) and predicts progression risk and uncertainty | ✅ Trained on simulated visits, version 0.1.0 |
| 4 | Packaging | Runs steps 1-3 inside the website's AI service (ONNX Runtime, CPU), with test cases and a model card | ✅ Done, checked on the website |

Registration between visits (M4) and the 29 ABCD/texture descriptors (M5) reuse the team's classical Week 5-7 code
and need no training.

## 3. How the training is done

- **Notebooks:** each step is one Google Colab notebook in the GitHub repository
  (`training/notebooks/01_segmentation_unet.ipynb`, `02_classifier_effnet.ipynb`). They reuse the team's Week 5-9 code
  in `training/melanotrack_ml/`, after checking it rather than trusting it blindly. For example, some extra-dataset
  download code from an earlier draft was found to do nothing and was removed.
- **Storage:** datasets, checkpoints and exported models are kept on Google Drive (`MyDrive/melanotrack/`) and never
  on GitHub.
- **Saving free GPU time:**
  - The 35 GB of images are downloaded and resized on a CPU session first (`PREPARE_ONLY` mode).
  - Only the training itself runs on the T4 GPU.
- **Surviving Colab disconnects:**
  - Each dataset is saved to Drive as soon as it is processed.
  - Training saves a checkpoint after every epoch, so a dropped session resumes where it stopped.
- **Testing before Colab:** every notebook is first run on the laptop CPU with small fake data that contains planted
  traps: copies of test images under new names, the same lesion filed twice, and a simulated disconnect. The
  notebook must catch every trap before it is used on real data.
- **Testing after Colab:** the exported ONNX files are re-run on the laptop and the reported metrics are recomputed
  from the per-image results.

## 4. Data and leakage control

All training data are **public research datasets (ISIC)**. No hospital or patient data is used.

| Split | Images | Melanomas | Source |
|---|---|---|---|
| Train | 49,972 | 4,362 | ISIC 2017 train + ISIC 2019 (HAM10000, BCN20000, MSK) + ISIC 2020 |
| Validation | 3,899 | 339 | used only to choose the best epoch, the calibration and the thresholds |
| Test: ISIC 2017 | 430 | 81 | the **same 430 images** used in Weeks 5-9, so the results compare directly |
| Test: internal | 3,673 | 311 | ISIC 2019/2020 lesions and patients never seen in training |

Safeguards so that the test scores are honest:
- ISIC 2019 re-uses some ISIC 2017 images. These are removed by image ID, and also by picture similarity (cosine
  > 0.97), which catches renamed copies.
- Near-identical pictures and all images of one lesion (ISIC 2019) or one patient (ISIC 2020) are kept in the
  **same split**.
- The ISIC 2020 published duplicate list is applied.
- The notebook stops with an error if the 430 test images change or if any lesion/patient appears in two splits.

## 5. Step 1 results: lesion segmentation (U-Net, ResNet-34 encoder, 512 px)

Trained on 1,946 images (ISIC 2017 train + ISIC 2018 images that are not ISIC 2017 copies) for 40 epochs.

| Metric (430 ISIC 2017 test images) | Week 5 | Now |
|---|---|---|
| Dice (mean) | 0.900 | **0.907** |
| Failed outlines (IoU < 0.65) | 9.3 % | **7.9 %** |
| Boundary error HD95 (median, px) | 7.0 | **6.3** |
| Confidence score finds bad outlines (AUROC) | 0.824 | **0.875** |

By diagnosis: melanoma 0.901, naevus 0.922, seborrhoeic keratosis 0.846.

On the laptop CPU, one image takes about 0.8 s with 8 views.

## 6. Step 2 results: melanoma classifier (EfficientNet-B3, 300 px, 9 diagnoses)

### Training setup

- Fine-tuned from ImageNet for 15 epochs, batch size 32.
- The best epoch is chosen on validation; that was epoch 4.
- At prediction time, 8 rotated/flipped views of each image are averaged.
- Probabilities are calibrated with temperature scaling (T = 1.19).

### Results on the same 430 ISIC 2017 test images

| Model | AUROC [95 % CI] | Sensitivity at 80 % specificity |
|---|---|---|
| Week 9 · EfficientNet-B0, frozen features | 0.802 [0.744-0.849] | 0.59 |
| Week 9 · EfficientNet-B3, frozen features | 0.775 [0.712-0.831] | 0.60 |
| Week 9 · EfficientNet-B0 + ABCD fusion | 0.790 [0.735-0.843] | 0.64 |
| **Now · EfficientNet-B3 fine-tuned, 8 views, calibrated** | **0.870 [0.824-0.910]** | **0.77** |

### Results on the internal test (3,673 unseen lesions/patients, 311 melanomas)

- AUROC **0.934** [0.920-0.947].
- Sensitivity 0.81 and specificity 0.90 at the threshold chosen on validation.
- Calibration error (ECE) is **0.010** after temperature scaling (0.019 before). The predicted probability matches
  the real melanoma rate.

![ROC on the 430 test images and calibration on the internal test](figures/classifier_0.1.0_roc_calibration.png)

### Subgroups (internal test)

- **Sex:** female 0.939, male 0.933.
- **Age:** <40 0.913; 40-59 0.933; 60+ 0.930.
- **Body site:** from 0.877 (head/neck) to 0.951 (lower limb).

Skin type (Fitzpatrick) is not recorded in ISIC, so it cannot be checked yet. The platform's fairness report will
measure it on hospital data.

### Speed and checks

- On the laptop CPU, one image takes 0.34 s with 8 views.
- The ONNX export matches PyTorch to within 0.00001.
- The Grad-CAM heat-map is computed without PyTorch and matches the original.

## 6b. Step 3 results: sequence model

### How it was trained

- No public repeat-visit dataset is available to us yet. As in Week 7, a real ISIC image is the latest visit and the
  earlier visits are **simulated**: each has its own camera position, lighting, blur and noise.
- Compared with Week 7, the visits are 2.5-9 months apart, and a quarter of the benign lesions that do not progress grow
  slowly and evenly, as ordinary moles do.
- "Progressed" means melanoma **or** suspicious change (uneven growth with colour change), as in Week 9.
- It uses 2,215 lesions that the step 2 classifier never trained on. 1,967 remained after dropping lesions without a
  reliable outline. The test lesions are again from the 430 ISIC 2017 images.

### Results on 415 test lesions (157 progressed)

| Model | AUROC [95 % CI] | Sensitivity at 90 % specificity |
|---|---|---|
| **Sequence model** | **0.961 [0.942-0.977]** | **0.87** |
| Change measurements only (logistic regression) | 0.905 [0.869-0.940] | 0.85 |
| Simple rule: area growth | 0.743 [0.685-0.800] | 0.57 |
| Single image: classifier on the latest visit | 0.684 [0.628-0.736] | 0.29 |

- More visits help: AUROC 0.910 with two visits, 0.986 with five.
- Calibration error (ECE) is 0.050.
- The single-image score is lower than the 0.870 in section 6 because the task is different: it also counts benign
  lesions with suspicious change, which a single image cannot show.

### What the website would do with these 415 lesions

| True situation | Routine | Shortened interval | Specialist referral | No category, referred to doctor |
|---|---|---|---|---|
| Melanoma, changing (61) | 0 | 0 | 45 | 16 |
| Melanoma, no visible change (17) | **6** | 2 | 2 | 7 |
| Benign, suspicious change (79) | 1 | 2 | 58 | 18 |
| Benign, slow even growth (57) | 37 | 3 | 2 | 15 |
| Benign, stable (201) | 140 | 4 | 7 | 50 |

The last column is the safety system: unclear photos, failed alignment or uncertain predictions give no category.
A weak outline is checked as well on the website, so slightly more lesions would be referred there.

## 7. Issues found and how we plan to fix them

1. **Subtle melanomas in screening photos are often missed.**
   - On ISIC 2020 (whole-body screening, about 2 % melanomas), the model ranks well (AUROC 0.875).
   - At the default threshold it catches only 15 of 41 melanomas.
   - Simply lowering the threshold catches 33 of 41, but produces about 12 false alarms per melanoma.
   - **Plan:** three outcomes instead of yes/no. *Routine*, *re-image in about 3 months* (borderline) and *specialist
     referral*. In this test set that cuts specialist referrals from 443 to 99, while 33 of 41 melanomas still get
     follow-up.
   - The step 3 model then checks the follow-up image for change.
   - Both thresholds will be chosen on validation data, not on the test set.
2. **The "unfamiliar image" (out-of-distribution) check is weak.**
   - The embedding-based score flagged 0 of 39 synthetic non-skin pictures (noise, flat colour, stripes).
   - Using deeper features did not fix it.
   - **Fixed in step 4:** an image is referred if *any* check fails: unfamiliar-image score, blur/glare quality,
     outline confidence, or no lesion found.
   - An automatic test requires all 39 synthetic pictures to end as referrals, and it passes.
3. **Over-training.**
   - The classifier peaked at epoch 4; epochs 5-15 used about 2 GPU hours for no gain.
   - The saved model is the epoch 4 one.
   - Future runs will use about 6 epochs.
4. **Melanomas that do not change are often missed (step 3).**
   - 6 of the 17 such test lesions end in routine monitoring. The single-image classifier scores most of them low too.
   - A better single-image model and real follow-up data are the main ways to improve this.
5. **The uncertainty range is slightly too narrow.** It contained the truth in 84.8 % of test lesions; the target is 90 %.

## 8. Pending work

| Task | What is needed |
|---|---|
| Real repeat-visit data | Access to the University of Queensland longitudinal dermoscopy dataset (*Scientific Data* 2025) |
| Optional improvements | Larger images (384-448 px), age/body-site inputs, comparing a mole with the same patient's other moles ("ugly duckling") |

## 9. Decisions requested from the mentor

1. Is **re-imaging in about 3 months** acceptable for borderline lesions, instead of immediate referral?
2. Outline confidence threshold:
   - The value tuned on validation (0.94) asks the doctor to confirm 22 % of outlines.
   - Week 5's 0.85 asks for 5 %, but misses more bad outlines.
   - We use 0.85 for now. Is that acceptable?
3. The website shows **"RESEARCH MODEL — NOT FOR CLINICAL USE"** while the trained model is active. Is this wording right?
4. Can you support our **access request** for the University of Queensland serial dermoscopy dataset?

## 10. Limitations

- The models are trained and tested only on public ISIC images, which are mostly dermoscopy from fair-skinned
  populations. The datasets are licensed for non-commercial research.
- The models are a **research prototype, not validated for clinical use**.
- Real performance on Indian hospital images, and on darker skin types, is unknown until it is measured on local
  data.
- Progression (change over time) has so far been developed only on **simulated** sequences, pending access to
  real repeat-visit data.
