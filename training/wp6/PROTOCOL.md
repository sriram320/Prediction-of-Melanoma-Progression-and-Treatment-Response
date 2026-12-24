# WP6 protocol: response to anti-PD-1 treatment (objective O5)

Written 24 Dec 2026 on branch `wp6-response`, **before any model was fitted**. Seen before writing: the counts of patients,
responses and missing values per study, and the ranges of the inputs. No input was compared with response in any study.

## Data
cBioPortal (`https://www.cbioportal.org/api`), downloaded 24 Dec 2026, kept in `D:/datasets/cbioportal`, outside git.

| Role | Study | cBioPortal ID | Publication |
|---|---|---|---|
| Training | Liu 2019 | `mel_iatlas_liu_2019` (122 of the 144 patients of `mel_dfci_2019`) | Nature Medicine 2019, PMID 31792460 |
| Test | Riaz 2017 | `mel_iatlas_riaz_nivolumab_2017` | Cell 2017, PMID 29033130 |
| Test | Hugo 2016 | `mel_iatlas_hugo_ucla_2016` (27 of the 38 patients of `mel_ucla_2016`) | Cell 2016, PMID 26997480 |

- **Why the "iAtlas harmonized" versions:** Riaz is only available in that version, and there all three studies were
  reprocessed the same way, with the same mutation burden and gene-expression signatures.
- **Terms of use:** the cBioPortal data are under the Open Database License (ODbL) 1.0: free to use, share and modify, with
  attribution; adapted databases must stay open under the same licence. Attribution: cBioPortal (Cerami 2012, Gao 2013,
  de Bruijn 2023), CRI iAtlas and the three publications. No patient-level data are committed.
- **Earlier use in this project:** none. The treatment-response work under `vyshnavi/` used synthetic patients only.

## What counts as a response
Best response by RECIST, as recorded in the study: **response = complete or partial response; no response = stable or
progressive disease.** Patients without a recorded response are left out. Two Liu patients with a "mixed response" are
stable disease in the harmonized version, so no response. Hugo has no stable disease (it used irRECIST and included only
clear responders and progressors), so its test is easier than real practice.

## Who is included
One tumour sample per patient, **taken before anti-PD-1 treatment started**, with a recorded response and every input below.
- Samples marked "On" treatment (Riaz, Hugo) are excluded.
- One Liu patient is excluded: `mel_dfci_2019` gives the biopsy as "On-PD1". Biopsies before or during earlier ipilimumab are
  kept, because they precede anti-PD-1.
- Many patients had earlier ipilimumab. It is not recorded for Hugo, so it cannot be an input.

## Inputs
Pre-treatment information present in all three studies: mutation burden, neoantigen counts, gene expression (67 signatures),
sex (missing for 11 Riaz patients) and stage (nearly everyone is stage IV). Not in all three: age, LDH, ECOG status, metastatic
sites, earlier ipilimumab, tumour purity. Survival, progression and number of treatment cycles are measured after treatment
started and are not used.

**Five inputs, chosen now from published biology, not from these data's responses:**
1. tumour mutational burden, log2(TMB + 1);
2. CD8 T cells (`IglesiaVincent_CD8`);
3. interferon response (`Module3_IFN_Score`);
4. MHC class II (`MHC_Class_II`);
5. TGF-beta response (`TGFB_Score`).

Signatures derived from Hugo's own responders (`Hugo_*`, `Vincent_IPRES_*`) are not used: they would leak the test answers.

**Scaling:** each input is standardised within its study, over the included patients, because sequencing differed between
studies. This uses no responses. It also means a score only has meaning relative to a group of patients, so the model could
not be used for a single new patient as it is.

## Model (Liu only)
L2 logistic regression, balanced class weights. C from {0.001, 0.01, 0.1, 1, 10} by the mean AUROC of 20 × 5-fold stratified
cross-validation (seeds 0-19); within 0.005 of the best, the smaller C. Refitted on all included Liu patients. The
coefficients are frozen in `training/wp6/frozen_model.json`, committed before the test.

**Baseline:** mutation burden alone; a higher burden means response is more likely. Nothing is fitted.

## Test (once, nothing changed afterwards)
- AUROC of the model and of the baseline, and the paired difference: Riaz, Hugo, and both together (**primary**). 95 %
  intervals: 2,000 bootstrap resamples of patients, stratified by study and response, seed 0.
- **"Better than chance" is claimed only if the lower end of the primary interval is above 0.5.** "Better than mutation burden"
  only if the lower end of the interval of the difference is above zero. Otherwise the report says it was not shown.
- The script refuses to run if the results exist or the frozen file is not committed.

## Limits stated in advance
Small, retrospective studies; the intervals will be wide. The biopsies are of metastases. This predicts tumour response from
sequencing; it does not use skin images and is not connected to the website. Not for clinical use.
