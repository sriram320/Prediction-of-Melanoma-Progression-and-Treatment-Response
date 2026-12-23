# External datasets: counts, licences and overlap

Protocol: `training/datasets/PROTOCOL.md`. No model was trained or scored.

## MILK10k

- **images**: 10480
- **lesions**: 5240
- **metadata_rows**: 10480
- **diagnoses**: {"BCC": 2522, "NV": 746, "BKL": 544, "SCCKA": 473, "MEL": 450, "AKIEC": 303, "DF": 52, "INF": 50, "VASC": 47, "BEN_OTH": 44, "MAL_OTH": 9}
- **image_types**: {"clinical: close-up": 5240, "dermoscopic": 5240}
- **licences**: {"CC-BY-NC": 10480}
- **attribution**: {"MILK study team": 10480}
- **overlap_by_isic_id**: {"v3 serial images": 0, "ISIC 2019 training (image classifier)": 0, "ISIC 2020 training (image classifier)": 0, "SLICE-3D (WP3)": 0}
- **overlap_by_md5_with_v3_serial_images**: 0
- **overlap_with_v3_serial_patients**: 0
- **overlap_with_v3_serial_lesions**: 0

## PAD_UFES_20

- **images_in_metadata**: 2298
- **images_downloaded**: 2298
- **download_failures**: []
- **bytes**: 237648219
- **patients**: 1373
- **lesions**: 1891
- **diagnoses**: {"diagnosis_1": {"Malignant": 1089, "Indeterminate": 730, "Benign": 479}, "diagnosis_2": {"Malignant adnexal epithelial proliferations - Follicular": 845, "Indeterminate epidermal proliferations": 730, "Benign melanocytic proliferations": 244, "Benign epidermal proliferations": 235, "Malignant epidermal proliferations": 192, "Malignant melanocytic proliferations (Melanoma)": 52}, "diagnosis_3": {"Basal cell carcinoma": 845, "Solar or actinic keratosis": 730, "Nevus": 244, "Seborrheic keratosis": 235, "Squamous cell carcinoma, NOS": 192, "Melanoma, NOS": 52}}
- **image_types**: {"clinical: close-up": 2298, "dermoscopic": 0, "clinical: overview": 0, "TBP tile: overview": 0, "TBP tile: close-up": 0, "RCM: mosaic": 0, "RCM: macroscopic": 0, "RCM: tile": 0}
- **licences**: {"CC-BY": 2298, "CC-0": 0, "CC-BY-NC": 0}
- **attribution**: {"Federal University of Esp\u00edrito Santo (UFES)": 2298}
- **overlap_by_isic_id**: {"v3 serial images": 0, "ISIC 2019 training (image classifier)": 0, "ISIC 2020 training (image classifier)": 0, "SLICE-3D (WP3)": 0, "MILK10k": 0}
- **overlap_by_md5_with_v3_serial_images**: 0
- **overlap_by_md5_with_MILK10k**: 0
- **overlap_with_v3_serial_patients**: 0
- **overlap_with_v3_serial_lesions**: 0

## SCIN

Not run (see the overnight log).
