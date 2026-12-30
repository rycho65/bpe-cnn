import os
import nibabel as nib
import numpy as np

ROOT = "/gs/gsfs0/shared-lab/duong-lab/seenalabspace-lab/yihui/VScodeProject/BPE/data/bilateral"

for patient in ["ISPY2-105286", "ISPY2-733962"]:
    folder = f"{ROOT}/{patient}"
    print(f"\n===== {patient} =====")
    print("temp:", sorted(os.listdir(f"{folder}/temp"))[:40] if os.path.isdir(f"{folder}/temp") else "none")
    for name in sorted(os.listdir(folder)):
        if name.endswith(".nii.gz"):
            print(f"{name:28s}", nib.load(f"{folder}/{name}").shape)
        elif name.endswith(".npy"):
            print(f"{name:28s}", np.load(f"{folder}/{name}", mmap_mode="r").shape)

    pre = nib.load(f"{folder}/pre_contrast.nii.gz").get_fdata(dtype=np.float32)
    post = nib.load(f"{folder}/post_contrast_1.nii.gz").get_fdata(dtype=np.float32)
    print("pre mean", pre.mean(), " post_contrast_1 mean", post.mean(), " identical:", np.array_equal(pre, post))

    image = nib.load(f"{folder}/image.nii.gz")
    if len(image.shape) == 4 and image.shape[:3] == pre.shape:
        for phase in range(image.shape[3]):
            data = np.asarray(image.dataobj[..., phase], dtype=np.float32)
            print(f"image phase {phase}: mean {data.mean():.2f}",
                  "= pre_contrast" if np.allclose(data, pre) else "",
                  "= post_contrast_1" if np.allclose(data, post) else "")