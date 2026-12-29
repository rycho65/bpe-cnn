#!/usr/bin/env python3
"""
FILE DESCRIPTION
================
Turns every raw Duke and I-SPY2 scan into one clean 3D file per patient.
Every model (1, 3, 5, 10, 15 slices and 3D) starts from these files, so they
all share the same pixel size, brightness scale, breast and crop.

    patient_list.csv  ->  build_3d_volumes.py  ->  <patient>_3d.npy

Step 1. Read patient_list.csv (866 Duke + 145 I-SPY2).
Step 2. MEASURE: load only the breast masks and find how big each breast is.
        The deepest breast sets the depth (Z) that every file is padded to.
        If any breast is wider than 275 mm, stop. Nothing is ever cut off.
Step 3. BUILD, for each patient:
          a. Resample pre, post and mask so 1 pixel = 1 mm in X, Y and Z.
          b. Rotate I-SPY2 by 90 degrees so it is oriented like Duke.
          c. Keep only the breast OPPOSITE the recorded tumor side.
          d. Crop a box around that whole breast, plus a small margin.
          e. Scale brightness to 0-1, using ONE min and ONE max taken from
             pre and post together, INSIDE THE BREAST ONLY. The rest of the
             box stays visible, but is capped to the 0-1 range.
          f. Pad with zeros to 275 x 275 x depth. No stretching.
          g. Save as (3, 275, 275, depth). Channels are pre, post, mask.
Step 4. Save a log. If any patient failed, exit with an error, so patients
        can never go missing silently.

OPTIONAL: --ispy_post_phase 2 uses the 2nd scan after contrast as "post" for
I-SPY2, instead of the 1st. By the trial's protocol, the 2nd scan is the
official "early" one (120-150 seconds after contrast). Use a new output folder.
--only_dataset ispy builds I-SPY2 only, because Duke does not change.

FUNCTION DICTIONARY
===================
resample_to_1mm(image, reference_image, interpolation_order)
    Purpose: put a scan on a grid where every voxel is 1 x 1 x 1 mm.
    Input:   two nibabel images; order 1 (blend) or 0 (nearest, for masks).
    Output:  3D float32 array.

load_later_phase(patient_folder, pre_image, first_post_image, phase)
    Purpose: get a later I-SPY2 scan out of image.nii.gz, which holds them all.
    Input:   patient folder; the pre and 1st post scans; phase number.
    Output:  nibabel image. Raises an error if the phases are not as expected.

find_breast_to_analyze(mask_volume, tumor_side)
    Purpose: keep only the breast opposite the tumor.
    Input:   3D True/False mask of both breasts; "L" or "R".
    Output:  3D True/False mask of one breast.

find_breast_box(breast_mask)
    Purpose: find the first and last voxel of the breast on each axis.
    Input:   3D True/False mask of one breast.
    Output:  BreastBox.

choose_crop_range(first, last, margin, axis_length)
    Purpose: add the margin to one side of the box without passing 275.
    Input:   four integers.
    Output:  (start, stop), used as volume[start:stop].

pad_to_center(volume, target_shape)
    Purpose: surround a volume with zeros until it has the target shape.
    Input:   3D array; three target sizes.
    Output:  3D array.

load_breast_mask(patient)
    Purpose: do steps a-c for the mask only.
    Input:   one Patient.
    Output:  3D True/False mask of the breast to analyze.
    Used by both MEASURE and BUILD, so they can never disagree.

measure_one_patient(patient)
    Output:  dictionary with the breast size, or an error message.

build_one_patient(patient, target_depth, output_folder, ispy_post_phase)
    Output:  dictionary for the log.
    Side effect: writes <patient>_3d.npy.

run_in_parallel(function, argument_list, worker_count, step_name)
    Purpose: run one function for many patients on several CPU cores.
    Output:  list of the returned dictionaries.

stop_if_any_failed(log, step_name)
    Purpose: print failed patients and end the program if there are any.
    Input:   table with an "error" column; name of the step.

main()
    Runs steps 1-4 in order.

CLASS DICTIONARY
================
DatasetFiles
    Represents: how one dataset is stored on disk.
    Fields:     folder, mask_name, pre_name, post_name, mask_threshold (a
                voxel is breast if above this), rotate (needs the 90-degree
                turn).
    Why:        Duke and I-SPY2 differ only in these six things, so the rest
                of the code can be identical for both.

Patient
    Represents: one row of patient_list.csv.
    Fields:     dataset, patient_id, tumor_side ("L" or "R").
    Why:        these three always travel together.

BreastBox
    Represents: the box that tightly surrounds one breast, in mm.
    Fields:     x_first, x_last, y_first, y_last, z_first, z_last. The "last"
                values are included in the breast.
    Why:        names are safer than remembering the order of six integers.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib  # Third-party library that reads NIfTI (.nii.gz) scans.
import numpy as np
import pandas as pd
from nibabel.affines import voxel_sizes
from nibabel.processing import resample_from_to
from scipy import ndimage

# Width and height of every output image, in pixels. 1 pixel = 1 mm.
IMAGE_SIZE = 275
# Extra space kept around the breast, in mm.
MARGIN_X = 12
MARGIN_Y = 8


# =============================================================================
# CLASSES
# =============================================================================
# @dataclass comes from the Python standard library. It writes the constructor
# for us. frozen=True makes the object read-only after it is created.
@dataclass(frozen=True)
class DatasetFiles:
    folder: str
    mask_name: str
    pre_name: str
    post_name: str
    mask_threshold: float
    rotate: bool


@dataclass(frozen=True)
class Patient:
    dataset: str
    patient_id: str
    tumor_side: str


@dataclass(frozen=True)
class BreastBox:
    x_first: int
    x_last: int
    y_first: int
    y_last: int
    z_first: int
    z_last: int


YIHUI_FOLDER = "/gs/gsfs0/shared-lab/duong-lab/seenalabspace-lab/yihui/VScodeProject"
DATASETS = {
    "duke": DatasetFiles(
        folder=f"{YIHUI_FOLDER}/Duke/test_data",
        mask_name="predicted_breast_mask.nii.gz",
        pre_name="d2n_pre.nii.gz",
        post_name="d2n_post.nii.gz",
        mask_threshold=0.0,
        rotate=False,
    ),
    "ispy": DatasetFiles(
        folder=f"{YIHUI_FOLDER}/BPE/data/bilateral",
        mask_name="breast_pre_contrast.nii.gz",
        pre_name="pre_contrast.nii.gz",
        post_name="post_contrast_1.nii.gz",
        mask_threshold=0.5,
        rotate=True,
    ),
}


# =============================================================================
# IMAGE STEPS
# =============================================================================
def resample_to_1mm(image, reference_image, interpolation_order):
    """
    Purpose: put a scan on a grid where every voxel is 1 x 1 x 1 mm.
    Inputs:  image - the scan to convert.
             reference_image - the patient's PRE scan. Pre, post and mask all
             use its grid, so voxel (x, y, z) is the same spot in all three.
             interpolation_order - 1 blends neighboring voxels (scans).
             0 copies the nearest voxel (masks, which must stay 0 or 1).
    Output:  3D float32 array.
    How:     build the 1 mm grid, then ask nibabel to fill it in.
    Concept: an "affine" is the 4x4 matrix stored in a NIfTI file that turns a
             voxel position into a real position in mm.
    """
    old_shape = np.array(reference_image.shape, dtype=float)
    old_affine = reference_image.affine
    # voxel_sizes() is from nibabel. It reads the mm per voxel on each axis.
    old_spacing = voxel_sizes(old_affine)

    # Same physical size, 1 mm steps: 448 voxels x 0.75 mm = 336 voxels x 1 mm.
    new_shape = np.round(old_shape * old_spacing).astype(int)

    # A corrupt header could ask for an enormous array and freeze the job.
    if new_shape.min() < 1 or new_shape.max() > 2048:
        raise ValueError(f"Unreasonable 1 mm size {new_shape}; check the scan header")

    # Keep each axis pointing the same way, but make each step 1 mm long.
    new_affine = old_affine.copy()
    new_affine[:3, :3] = old_affine[:3, :3] / old_spacing

    # Line up the centers of the old and new grids so the image does not shift.
    # "@" is matrix multiplication.
    old_center_mm = old_affine[:3, :3] @ ((old_shape - 1) / 2) + old_affine[:3, 3]
    new_affine[:3, 3] = old_center_mm - new_affine[:3, :3] @ ((new_shape - 1) / 2)

    # resample_from_to() is from nibabel. It fills the new grid from the old
    # scan, and uses 0 anywhere outside the original scan.
    new_grid = (tuple(int(size) for size in new_shape), new_affine)
    resampled_image = resample_from_to(image, new_grid, order=interpolation_order, cval=0.0)
    return resampled_image.get_fdata(dtype=np.float32)


def load_later_phase(patient_folder, pre_image, first_post_image, phase):
    """
    Purpose: get a later I-SPY2 scan out of image.nii.gz.
    Inputs:  patient_folder; pre_image and first_post_image - the scans in
             pre_contrast.nii.gz and post_contrast_1.nii.gz;
             phase - 2 means the 2nd scan after contrast.
    Output:  nibabel image of that phase.
    How:     image.nii.gz has shape (X, Y, Z, phases). Phase 0 is pre and phase
             1 is the 1st post. Check both against the separate files first, so
             a patient stored in another order stops with an error.
    """
    all_phases = nib.load(patient_folder / "image.nii.gz")
    if len(all_phases.shape) != 4 or all_phases.shape[3] <= phase:
        raise ValueError(f"image.nii.gz has shape {all_phases.shape}, so there is no phase {phase}")
    if all_phases.shape[:3] != pre_image.shape:
        raise ValueError(f"image.nii.gz is {all_phases.shape[:3]} but pre is {pre_image.shape}")

    # dataobj is from nibabel. Slicing it reads only the phases asked for.
    # One read is faster than three, because a .gz file must be unzipped from
    # the start every time.
    volumes = np.asarray(all_phases.dataobj[..., :phase + 1], dtype=np.float32)

    # np.allclose() is True when every voxel matches, apart from rounding.
    if not np.allclose(volumes[..., 0], pre_image.get_fdata(dtype=np.float32)):
        raise ValueError("Phase 0 of image.nii.gz is not the same as pre_contrast.nii.gz")
    if not np.allclose(volumes[..., 1], first_post_image.get_fdata(dtype=np.float32)):
        raise ValueError("Phase 1 of image.nii.gz is not the same as post_contrast_1.nii.gz")

    # Reuse the 1st post scan's affine (its position in mm), so the brightness
    # values are the only thing that changes compared with phase 1.
    return nib.Nifti1Image(volumes[..., phase], first_post_image.affine)


def find_breast_to_analyze(mask_volume, tumor_side):
    """
    Purpose: keep only the breast opposite the tumor.
    Inputs:  mask_volume - 3D True/False mask of both breasts.
             tumor_side - "L" or "R".
    Output:  3D True/False mask of one breast.
    How:     split the mask down the middle, erase the tumor half, then keep
             the largest connected piece to remove stray specks.
    """
    if not mask_volume.any():
        raise ValueError("The breast mask is empty")

    # The median X of all breast voxels falls between the two breasts.
    # np.nonzero() lists the positions of all True voxels, one list per axis.
    x_middle = int(np.median(np.nonzero(mask_volume)[0]))

    # In these files the RIGHT breast is at low X and the LEFT is at high X.
    one_breast = mask_volume.copy()
    if tumor_side == "L":
        one_breast[x_middle:, :, :] = False  # Erase left, keep right.
    elif tumor_side == "R":
        one_breast[:x_middle, :, :] = False  # Erase right, keep left.
    else:
        raise ValueError(f"tumor_side must be L or R, got {tumor_side!r}")

    # ndimage.label() is from SciPy. It gives each connected piece a number:
    # 1, 2, 3... with 0 for background. The 3x3x3 block of ones means voxels
    # that touch at a face, edge or corner count as connected.
    piece_numbers, piece_count = ndimage.label(one_breast, structure=np.ones((3, 3, 3)))
    if piece_count == 0:
        raise ValueError("No breast mask on the side opposite the tumor")

    # np.bincount() counts the voxels in each piece. Ignore the background.
    piece_sizes = np.bincount(piece_numbers.ravel())
    piece_sizes[0] = 0
    return piece_numbers == piece_sizes.argmax()


def find_breast_box(breast_mask):
    """
    Purpose: find the first and last voxel of the breast on each axis.
    Input:   3D True/False mask of one breast.
    Output:  BreastBox.
    How:     .any(axis=(1, 2)) flattens the mask onto the X axis, which leaves
             True for each X position that contains breast. Same for Y and Z.
    """
    x_positions = np.flatnonzero(breast_mask.any(axis=(1, 2)))
    y_positions = np.flatnonzero(breast_mask.any(axis=(0, 2)))
    z_positions = np.flatnonzero(breast_mask.any(axis=(0, 1)))
    return BreastBox(
        x_first=int(x_positions[0]), x_last=int(x_positions[-1]),
        y_first=int(y_positions[0]), y_last=int(y_positions[-1]),
        z_first=int(z_positions[0]), z_last=int(z_positions[-1]),
    )


def choose_crop_range(first, last, margin, axis_length):
    """
    Purpose: add the margin to one side of the box without passing 275.
    Inputs:  first, last - where the breast starts and ends.
             margin - extra mm wanted on both ends.
             axis_length - size of the scan, so we stay inside it.
    Output:  (start, stop), used as volume[start:stop].
    How:     if breast + margin is too big, shrink the MARGIN, never the breast.
    """
    breast_length = last - first + 1
    if breast_length > IMAGE_SIZE:
        raise ValueError(f"Breast is {breast_length} mm, larger than {IMAGE_SIZE}")

    largest_margin_that_fits = (IMAGE_SIZE - breast_length) // 2
    margin = min(margin, largest_margin_that_fits)
    start = max(0, first - margin)
    stop = min(axis_length, last + margin + 1)
    return start, stop


def pad_to_center(volume, target_shape):
    """
    Purpose: surround a volume with zeros until it has the target shape.
    Inputs:  volume - 3D array; target_shape - three sizes.
    Output:  3D array with the original in the center. Nothing is stretched.
    """
    padding = []
    for current_size, target_size in zip(volume.shape, target_shape):
        missing = target_size - current_size
        if missing < 0:
            raise ValueError(f"Volume {volume.shape} does not fit in {target_shape}")
        padding.append((missing // 2, missing - missing // 2))
    return np.pad(volume, padding)  # np.pad() fills with zeros by default.


def load_breast_mask(patient):
    """
    Purpose: load a mask, make it 1 mm, rotate it, and keep the right breast.
    Input:   one Patient.
    Output:  3D True/False mask of the breast to analyze.
    """
    files = DATASETS[patient.dataset]
    patient_folder = Path(files.folder) / patient.patient_id

    # nib.load() only opens the file. Voxels are read when they are needed.
    pre_image = nib.load(patient_folder / files.pre_name)
    mask_image = nib.load(patient_folder / files.mask_name)

    mask_volume = resample_to_1mm(mask_image, pre_image, interpolation_order=0)
    if files.rotate:
        # np.rot90() with k=-1 turns the X-Y plane 90 degrees clockwise.
        mask_volume = np.rot90(mask_volume, k=-1, axes=(0, 1))
    return find_breast_to_analyze(mask_volume > files.mask_threshold, patient.tumor_side)


# =============================================================================
# ONE PATIENT
# =============================================================================
def measure_one_patient(patient):
    """
    Purpose: find how big one breast is, before anything is built.
    Input:   one Patient.
    Output:  dictionary with the size in mm, or an error message.
    """
    row = {"dataset": patient.dataset, "patient_id": patient.patient_id, "error": ""}
    try:
        box = find_breast_box(load_breast_mask(patient))
        row["breast_x_mm"] = box.x_last - box.x_first + 1
        row["breast_y_mm"] = box.y_last - box.y_first + 1
        row["breast_z_mm"] = box.z_last - box.z_first + 1
        if max(row["breast_x_mm"], row["breast_y_mm"]) > IMAGE_SIZE:
            row["error"] = f"breast is wider than {IMAGE_SIZE} mm"
    except Exception as error:
        # Record the problem and move on, so one run lists every bad patient.
        row["error"] = repr(error)
    return row


def build_one_patient(patient, target_depth, output_folder, ispy_post_phase):
    """
    Purpose: make and save the finished 3D file for one patient.
    Inputs:  patient; target_depth - Z size shared by every file;
             output_folder - where the .npy goes;
             ispy_post_phase - which scan after contrast to use for I-SPY2.
    Output:  dictionary for the log.
    How:     steps a-g from the File Description.
    """
    output_path = Path(output_folder) / patient.dataset / f"{patient.patient_id}_3d.npy"
    row = {
        "dataset": patient.dataset,
        "patient_id": patient.patient_id,
        "tumor_side": patient.tumor_side,
        "breast_used": "R" if patient.tumor_side == "L" else "L",
        "path": str(output_path),
        "error": "",
    }
    try:
        files = DATASETS[patient.dataset]
        patient_folder = Path(files.folder) / patient.patient_id
        pre_image = nib.load(patient_folder / files.pre_name)
        post_image = nib.load(patient_folder / files.post_name)
        if patient.dataset == "ispy":
            if ispy_post_phase > 1:
                post_image = load_later_phase(patient_folder, pre_image, post_image, ispy_post_phase)
            row["ispy_post_phase"] = ispy_post_phase
        row["original_spacing_mm"] = str([round(float(mm), 4) for mm in voxel_sizes(pre_image.affine)])

        # a. Make every voxel 1 x 1 x 1 mm.
        pre_volume = resample_to_1mm(pre_image, pre_image, interpolation_order=1)
        post_volume = resample_to_1mm(post_image, pre_image, interpolation_order=1)

        # b. Turn I-SPY2 so it is oriented like Duke.
        if files.rotate:
            pre_volume = np.rot90(pre_volume, k=-1, axes=(0, 1))
            post_volume = np.rot90(post_volume, k=-1, axes=(0, 1))

        # c. Steps a and b for the mask, then keep the breast opposite the tumor.
        breast_mask = load_breast_mask(patient)

        # d. Crop the same box out of all three volumes.
        box = find_breast_box(breast_mask)
        x_start, x_stop = choose_crop_range(box.x_first, box.x_last, MARGIN_X, breast_mask.shape[0])
        y_start, y_stop = choose_crop_range(box.y_first, box.y_last, MARGIN_Y, breast_mask.shape[1])
        crop = np.s_[x_start:x_stop, y_start:y_stop, box.z_first:box.z_last + 1]
        pre_crop = pre_volume[crop]
        post_crop = post_volume[crop]
        mask_crop = breast_mask[crop].astype(np.float32)

        # e. One min and one max for pre AND post. Scaling them separately
        #    would erase the brightness change that BPE is based on.
        #    Only breast voxels set the scale, so a bright vessel or the heart
        #    elsewhere in the box cannot squash the breast into a darker range.
        #    pre_crop[inside_breast] picks out the voxels where the mask is True.
        inside_breast = breast_mask[crop]
        darkest = float(min(pre_crop[inside_breast].min(), post_crop[inside_breast].min()))
        brightest = float(max(pre_crop[inside_breast].max(), post_crop[inside_breast].max()))
        if not np.isfinite([darkest, brightest]).all() or brightest <= darkest:
            raise ValueError(f"Bad brightness range: {darkest} to {brightest}")
        # np.clip() caps voxels OUTSIDE the breast that fall below 0 or above 1.
        # Breast voxels are already within 0-1, so they are never changed.
        pre_scaled = np.clip((pre_crop - darkest) / (brightest - darkest), 0, 1)
        post_scaled = np.clip((post_crop - darkest) / (brightest - darkest), 0, 1)

        # f. Pad AFTER scaling, so padding is exactly 0 and does not affect it.
        target_shape = (IMAGE_SIZE, IMAGE_SIZE, target_depth)
        finished = np.stack([
            pad_to_center(pre_scaled, target_shape),
            pad_to_center(post_scaled, target_shape),
            pad_to_center(mask_crop, target_shape),
        ]).astype(np.float32)

        # Safety check: the saved mask must still contain every breast voxel.
        if int(finished[2].sum()) != int(breast_mask.sum()):
            raise ValueError("Part of the breast was cut off")

        # g. np.save() writes the array in NumPy's .npy format.
        np.save(output_path, finished)
        row.update({
            "breast_voxels": int(breast_mask.sum()),
            "darkest": darkest,
            "brightest": brightest,
            "x_start": x_start, "x_stop": x_stop,
            "y_start": y_start, "y_stop": y_stop,
            "z_start": box.z_first, "z_stop": box.z_last + 1,
            "output_shape": str(finished.shape),
        })
    except Exception as error:
        row["error"] = repr(error)
    return row


# =============================================================================
# ALL PATIENTS
# =============================================================================
def run_in_parallel(function, argument_list, worker_count, step_name):
    """
    Purpose: run one function for many patients on several CPU cores.
    Inputs:  function; argument_list - one tuple of arguments per patient;
             worker_count - number of cores; step_name - for the progress text.
    Output:  list of the returned dictionaries.
    Concept: ProcessPoolExecutor (Python standard library) starts separate
             Python processes. submit() queues a job and as_completed() hands
             back each one as it finishes, in any order.
    """
    rows = []
    with ProcessPoolExecutor(max_workers=worker_count) as pool:
        jobs = [pool.submit(function, *arguments) for arguments in argument_list]
        for finished_count, job in enumerate(as_completed(jobs), start=1):
            rows.append(job.result())
            if finished_count % 25 == 0 or finished_count == len(jobs):
                print(f"{step_name}: {finished_count}/{len(jobs)}", flush=True)
    return rows


def stop_if_any_failed(log, step_name):
    """Print every failed patient, then end the program with an error code."""
    failed = log[log["error"] != ""]
    if len(failed) > 0:
        print(failed[["dataset", "patient_id", "error"]].to_string(index=False))
        sys.exit(f"{step_name}: {len(failed)} patients failed (listed above)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_list", required=True)
    parser.add_argument("--output_folder", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--test_patients", type=int, default=0,
                        help="Only run the first N patients of each dataset (0 = everyone)")
    parser.add_argument("--ispy_post_phase", type=int, default=1, choices=[1, 2],
                        help="Which scan after contrast to use as post for I-SPY2")
    parser.add_argument("--only_dataset", choices=["duke", "ispy"],
                        help="Only build this dataset (default: both)")
    arguments = parser.parse_args()

    # Never mix phases: stop if this folder was already built with another one.
    # Logs made before this option existed have no such column, and used phase 1.
    old_log_path = Path(arguments.output_folder) / "build_log.csv"
    if old_log_path.exists():
        old_log = pd.read_csv(old_log_path)
        old_phases = {1}
        if "ispy_post_phase" in old_log:
            # dropna() skips Duke rows, which have no I-SPY2 phase.
            old_phases = set(old_log["ispy_post_phase"].dropna().astype(int))
        if old_phases and old_phases != {arguments.ispy_post_phase}:
            sys.exit(f"{arguments.output_folder} already holds I-SPY2 phase {old_phases}. Use another folder.")

    # Step 1. Read the patient list.
    patient_table = pd.read_csv(arguments.patient_list)
    if arguments.test_patients > 0:
        patient_table = patient_table.groupby("dataset").head(arguments.test_patients)
    patients = [
        Patient(row.dataset, row.patient_id, row.tumor_side)
        for row in patient_table.itertuples()
    ]
    print(patient_table["dataset"].value_counts().to_string(), flush=True)

    output_folder = Path(arguments.output_folder)
    for dataset in DATASETS:
        (output_folder / dataset).mkdir(parents=True, exist_ok=True)

    # Step 2. Measure every breast. The deepest one sets the shared depth.
    # Both datasets are measured even with --only_dataset, so the depth stays
    # the same as in the full build.
    sizes = pd.DataFrame(run_in_parallel(
        measure_one_patient, [(patient,) for patient in patients], arguments.workers, "Measure"))
    sizes.sort_values(["dataset", "patient_id"]).to_csv(output_folder / "breast_sizes.csv", index=False)
    stop_if_any_failed(sizes, "Measure")
    target_depth = int(sizes["breast_z_mm"].max())
    print(f"Largest breast: X={sizes['breast_x_mm'].max()} Y={sizes['breast_y_mm'].max()} Z={target_depth} mm")
    print(f"Every file will be (3, {IMAGE_SIZE}, {IMAGE_SIZE}, {target_depth})", flush=True)

    # Step 3. Build and save every patient.
    build_arguments = [
        (patient, target_depth, str(output_folder), arguments.ispy_post_phase)
        for patient in patients
        if arguments.only_dataset in (None, patient.dataset)
    ]
    log = pd.DataFrame(run_in_parallel(build_one_patient, build_arguments, arguments.workers, "Build"))

    # Step 4. Save the log, then make sure nobody is missing.
    log.sort_values(["dataset", "patient_id"]).to_csv(output_folder / "build_log.csv", index=False)
    stop_if_any_failed(log, "Build")
    print(f"DONE: {len(log)} patients saved in {output_folder}")


# Worker processes import this file. This check stops them from running main().
if __name__ == "__main__":
    main()
