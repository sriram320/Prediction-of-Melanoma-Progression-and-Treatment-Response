"""WP8 step 2: volume and extent of every lesion, measured from the masks. Writes D:/datasets/longct_hf/{lesions,images}.csv.

  python training/wp8/volumes.py
"""
import gzip
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("D:/datasets/longct_hf")
TYPES = {2: "u1", 4: "<i2", 8: "<i4", 16: "<f4", 64: "<f8", 256: "i1", 512: "<u2", 768: "<u4"}


def read(path):
    raw = path.read_bytes()
    while raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    dim, spacing = struct.unpack("<8h", raw[40:56]), struct.unpack("<8f", raw[76:108])
    kind, offset = struct.unpack("<h", raw[70:72])[0], int(struct.unpack("<f", raw[108:112])[0])
    affine = np.array(struct.unpack("<12f", raw[280:328])).reshape(3, 4)
    voxels = np.frombuffer(raw, TYPES[kind], offset=offset, count=int(np.prod(dim[1:4]))).reshape(dim[1:4], order="F")
    return voxels, np.array(spacing[1:4], float), affine


def measure(path):
    pid, when, _, image = path.name.split(".")[0].split("_")
    voxels, spacing, affine = read(path)
    where = np.argwhere(voxels > 0)
    labels = voxels[tuple(where.T)].astype(int) if len(where) else np.array([], int)
    world = where @ affine[:, :3].T + affine[:, 3]
    ends = np.array([affine[2, :3] @ np.array([0, 0, z]) + affine[2, 3] for z in (0, voxels.shape[2] - 1)])
    img = dict(patient_id=pid, when=when, image=int(image), slices=voxels.shape[2], dx=spacing[0], dz=spacing[2], z_low=ends.min(), z_high=ends.max(),
               lesions=len(np.unique(labels)), determinant_ok=bool(np.isclose(abs(np.linalg.det(affine[:, :3])), spacing.prod(), rtol=1e-3)))
    rows = []
    for k in np.unique(labels):
        w, v = world[labels == k], where[labels == k]
        rows.append(dict(patient_id=pid, when=when, image=int(image), lesion_id=int(k), volume=len(w) * spacing.prod(),
                         x=w[:, 0].mean(), y=w[:, 1].mean(), z=w[:, 2].mean(), extent=float(np.linalg.norm(np.ptp(v, axis=0) * spacing + spacing)),
                         px=v[:, 0].mean(), py=v[:, 1].mean(), pz=v[:, 2].mean()))
    return img, rows


def main():
    with ProcessPoolExecutor(6) as pool:
        out = list(pool.map(measure, sorted((DATA / "masks").glob("*.nii.gz")), chunksize=4))
    pd.DataFrame([i for i, _ in out]).to_csv(DATA / "images.csv", index=False)
    pd.DataFrame([r for _, rows in out for r in rows]).to_csv(DATA / "lesions.csv", index=False)
    print(len(out), "masks,", sum(len(r) for _, r in out), "lesion measurements")


if __name__ == "__main__":
    main()
