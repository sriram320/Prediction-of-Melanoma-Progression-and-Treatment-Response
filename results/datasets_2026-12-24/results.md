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

- **files_listed**: 10383
- **images_on_disk**: 10379
- **image_bytes**: 12581188234
- **download_failures**: []
- **cases**: 5033
- **label_rows**: 5033
- **condition_column**: "weighted_skin_condition_label"
- **conditions_top40**: {"Eczema": 1056, "Allergic Contact Dermatitis": 873, "Insect Bite": 403, "Urticaria": 332, "Psoriasis": 308, "Folliculitis": 268, "Irritant Contact Dermatitis": 249, "Tinea": 206, "Drug Rash": 148, "Herpes Zoster": 142, "Herpes Simplex": 141, "Acute dermatitis, NOS": 124, "Impetigo": 121, "Hypersensitivity": 113, "Leukocytoclastic Vasculitis": 99, "Acne": 98, "Pigmented purpuric eruption": 98, "Lichen planus/lichenoid eruption": 89, "Viral Exanthem": 82, "Pityriasis rosea": 80, "Lichen Simplex Chronicus": 78, "Stasis Dermatitis": 70, "CD - Contact dermatitis": 70, "Scabies": 63, "Molluscum Contagiosum": 63, "Keratosis pilaris": 61, "Granuloma annulare": 59, "Tinea Versicolor": 53, "Rosacea": 52, "O/E - ecchymoses present": 50, "Abrasion, scrape, or scab": 48, "Acute and chronic dermatitis": 47, "Seborrheic Dermatitis": 46, "Photodermatitis": 43, "Abscess": 41, "Verruca vulgaris": 40, "Cellulitis": 39, "SCC/SCCIS": 37, "Purpura": 36, "Miliaria": 36}
- **conditions_distinct**: 370
- **source**: "https://github.com/google-research-datasets/scin ; gs://dx-scin-public-data"
- **overlap_check**: {"images_hashed": 10379, "distinct_md5": 10379, "matches_v3_serial_images": 0, "matches_MILK10k": 0, "matches_PAD_UFES_20": 0, "note": "Exact byte matches only. SCIN has no ISIC IDs; a re-encoded copy of a photo would not be found."}

Licence file, as published in the repository:

```
SCIN Data Use License

By exercising the Licensed Rights (defined below), You accept and agree to be bound by the terms and conditions of this Skin Condition Image Network (“SCIN”) Data Use Public License ("SCIN License"). 

To the extent this SCIN License may be interpreted as a contract, You are granted the Licensed Rights in consideration of Your acceptance of these terms and conditions, and the Licensor grants You such rights in consideration of benefits the Licensor receives from making the Licensed Material available under these terms and conditions.

Section 1 -- Definitions.

  a. “Adapted Material” means material subject to Copyright and Similar Rights derived from or based upon the Licensed Material and in which the Licensed Material is translated, altered, arranged, transformed, or otherwise modified in a manner requiring permission under the Copyright and Similar Rights held by the Licensor. 

  b. “Adapter's License” means the license You apply to Your Copyright and Similar Rights in Your contributions to Adapted Material in accordance with the terms and conditions of this SCIN License.

  c. “Copyright and Similar Rights” means copyright and/or similar rights closely related to copyright including, without limitation, performance, broadcast, sound recording, and Sui Generis Database Rights, without regard to how the rights are labeled or categorized. For purposes of this SCIN License, the rights specified in Section 2(b)(1)-(2) are not Copyright and Similar Rights.

  d. “Effective Technological Measures” means those measures that, in the absence of proper authority, may not be circumvented under laws fulfilling obligations under Article 11 of the WIPO Copyright Treaty adopted on December 20, 1996, and/or similar international agreements.

  e. “Exceptions and Limitations” means fair use, fair dealing, and/or any other exception or limitation to Copyright and Similar Rights that applies to Your use of the Licensed Material.

  f. “Licensed Material” means the images, labeling and other data contained within the database, or other material to which the Licensor applied this SCIN License.

  g. “Licensed Rights” means the rights granted to You subject to the terms and conditions of this SCIN License, which are limited to all Copyright and Similar Rights that apply to Your use of the Licensed Material and that the Licensor has authority to license.

  h. “Licensor” means the individual(s) or entity(ies) granting rights under this SCIN License.

  i. “Share” means to provide material to any third party, by any means or process that requires permission under the Licensed Rights, such as reproduction, public display, public performance, distribution, dissemination, communication, or importation, and to make material available to any such third party including in ways that such third parties or members of the public may access the material from a place and at a time individually chosen by them.

  j. “Sui Generis Database Rights” means rights other than copyright resulting from Directive 96/9/EC of the European Parliament and of the Council of 11 March 1996 on the legal protection of databases, as amended and/or succeeded, as well as other essentially equivalent rights anywhere in the world.

  k. “You” means the individual or entity exercising the Licensed Rights under this SCIN License. “Your” has a corresponding possessive meaning.

Section 2 -- Scope.

  a. License grant.

       1. Subject to the terms and conditions of this SCIN License, the Licensor hereby grants You a worldwide, royalty-free, non-sublicensable (except as set forth herein), non-exclusive, irrevocable license to exercise the Licensed Rights in the Licensed Material to:

            a. reproduce and Share the Licensed Material, in whole or in part; and

            b. produce, reproduce, and Share Adapted Material.

       2. Exceptions and Limitations. For the avoidance of doubt, where Exceptions and Limitations apply to Your use, this SCIN License does not apply, and You do not need to comply with its terms and conditions.

       3. Term. The term of this SCIN License is specified in Section 6(a).

       4. Media and formats; technical modifications allowed. The Licensor authorizes You to exercise the Licensed Rights in all media and formats whether now known or hereafter created, and to make technical modifications necessary to do so. The Licensor waives and/or agrees not to assert any right or authority to forbid You from making technical modifications necessary to exercise the Licensed Rights, including technical modifications necessary to circumvent Effective Technological Measures. For purposes of this SCIN License, simply making modifications authorized by this Section 2(a) (4) never produces Adapted Material.

       5. Downstream recipients.

            a. Offer from the Licensor -- Licensed Material. Every recipient of the Licensed Material automatically receives an offer from the Licensor to exercise the Licensed Rights under the terms and conditions of this SCIN License.

            b. No downstream restrictions. You may not offer or impose any additional or different terms or conditions on, or apply any Effective Technological Measures to, the Licensed Material and/or any Adapted Materials if doing so restricts exercise of the Licensed Rights by any recipient of the Licensed Material and/or any Adapted Materials.

       6. No endorsement. Nothing in this SCIN License constitutes or may be construed as permission to assert or imply that You are, or that Your use of the Licensed Material is, connected with, or sponsored, endorsed, or granted official status by, the Licensor or others designated to receive attribution as provided in Section 3(a)(1)(A)(i).

  b. Other rights.

       1. Moral rights, such as the right of integrity, are not licensed under this SCIN License, nor are publicity, privacy, and/or other similar personality rights; however, to the extent possible, the Licensor waives a
```
