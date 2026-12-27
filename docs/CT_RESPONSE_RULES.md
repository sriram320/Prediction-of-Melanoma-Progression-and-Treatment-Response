# Treatment response on CT: rules

Written on 25 Dec 2026 and committed before the page was built. Research prototype, not for clinical use.

## What it is
A calculation, not a model. It measures how tumours outlined by radiologists changed between a baseline and a follow-up CT.
It does not predict response, it does not know the treatment, and it is not skin imaging.

## What goes in
The files of one patient, as in the Longitudinal-CT dataset: every baseline outline (`<ID>_BL_mask_NN.nii.gz`), every follow-up outline
(`<ID>_FU_mask_NN.nii.gz`) and the lesion table (`<ID>.csv`). The CT scan itself is not needed.

## Volumes
- Volume of a lesion = number of its voxels x voxel size, from the outlines. The volumes in the table are not used.
- Total = sum over all images of a visit. New lesions count in the follow-up total. Merged lesions are in the outline once and count once.
- **Not assessable** lesions are left out of both totals and counted separately: a gone lesion whose expected place lies outside the follow-up scan,
  and a new lesion whose place lies outside the baseline scan. Otherwise an area that was not scanned would look like a tumour that went away.

## Lesions
- **Still there:** outlined at both visits.
- **Merged:** no outline of its own at follow-up, because it grew together with another lesion (from the table). Not counted as gone.
- **Gone:** outlined at baseline only, and not merged.
- **New:** outlined at follow-up only.

## Label, from ratio = total at follow-up / total at baseline
| Label | Rule |
|---|---|
| Shrinking | ratio 0.70 or less (at least 30% smaller) |
| Growing | ratio 1.30 or more (at least 30% larger) |
| Stable | anything between |
| No label | no assessable lesion at baseline |

- The ratio is compared before rounding.
- The limits are a judgement, not a clinical standard: smaller changes can come from outlining by hand. 0.70 is the limit already used in WP8.
  Common response criteria use diameters: 30% smaller is about 66% less volume, and 20% larger is about 73% more volume. These labels are therefore more sensitive and must not be read as those criteria.
- **New lesions:** the label does not change, but a warning is always shown with it, because new lesions can mean progression even if the total falls.
- **Nothing left:** if no outlined tumour remains at follow-up, the page says exactly that. It never says cured or complete response.

## No result, with the reason, if
- files of more than one patient are mixed, a visit has no outline, or the table is missing;
- the table names an image that was not uploaded, or its lesions do not match the outlines (a forgotten file would look like shrinking);
- a lesion is outlined in two images of the same visit (it would count twice);
- a file cannot be read or is larger than the limits.

## Known before these rules were written
From WP8: of all 300 patients, the total falls at all in 195 and by 30% or more in 176. How many would be "growing" at 1.30 was not looked at.

## Examples
Five patients drawn at random with seed 0 from the 293 that are not on the corrupted list, before any of their results is looked at. They are shown whatever the result is.

## Data
- **Source:** Longitudinal-CT, University of Tübingen, 300 melanoma patients, one hospital. Treatment type, age, sex and scan dates are not in the data.
- **Unofficial mirror:** huggingface.co/datasets/linghs007/Longitudinal-CT, revision `42d48bb26822777a87df777a2e5c94077314401d`, because the official server did not answer. To be rechecked against the official files.
- **Licence: CC BY-NC 4.0** (the university's DOI record; the mirror's label "CC BY 4.0" is not followed). No data goes into git.
- **Citation:** Küstner T, Peisen F, Gatidis S, et al. *Longitudinal-CT*. University of Tübingen, 2025. doi:10.57754/FDAT.75kj1-64747.
  Gatidis S, et al. *A longitudinal whole-body CT dataset with manually annotated tumor lesions*. Scientific Data 13, 1139 (2026). doi:10.1038/s41597-026-07466-y.

## Check after building (25 Dec 2026, no rule changed)
- All 293 patients give a result; none is refused. 170 shrinking, 34 stable, 89 growing. These counts describe this dataset, not how well any treatment works.
- The totals equal those of WP8 for 292 patients. In the other one a scan is 799 pixels wide and the WP8 code assumed 512, so WP8 left out 5 gone lesions too many. No outcome in WP8 changes.
