#!/usr/bin/env python3
"""
FILE DESCRIPTION
================
Trains and tests ONE model: 1slice, 3slice, 5slice, 10slice, 15slice or 3d.
Every model uses this same file, so they all get the same patients, groups,
augmentation, training loop and scoring. Only three things differ for 3D:
the filters are 3x3x3 instead of 3x3, the first layer halves the image to fit
in GPU memory, and the batch size and learning rate (set in the sbatch).

Step 1. Read the CSVs made by cut_slices_from_3d.py, and patient_list.csv to
        know which breast each patient has. Stop if any image is missing.
Step 2. For each of the 5 folds, split the Duke patients into three groups:
          TEST     - this fold (about 173). Scored ONCE, at the very end.
          PICKING  - 100 of the other patients, same mix of BPE grades.
                     Used to pick the best epoch and the cutoff.
          TRAINING - everyone else (about 593). The model learns from these.
Step 3. Train for up to 150 epochs. After every epoch, get the AUROC on the
        PICKING group. Save the model whenever it is the best so far. Stop
        after 50 epochs in a row without a new best.
Step 4. Reload the best model. Choose the cutoff on the PICKING group. Then
        score the TEST group once.
Step 5. After all 5 folds, all 5 models score every I-SPY2 patient. Average
        the 5 probabilities and the 5 cutoffs. I-SPY2 is never used to choose
        anything. If only some folds were requested, this step is skipped.

If the job runs out of time, submit the same command again. Finished folds are
kept and skipped. An unfinished fold starts over.

The folds can also run as 5 separate jobs at the same time, one GPU each (see
run_training.sbatch). Whichever job finishes last does Step 5.

What is saved in the output folder:
    settings.json                      every setting used
    patient_groups.csv                 who was in which group, for each fold
    fold_N/history.csv                 loss, AUROC and time for every epoch
    fold_N/best_model.pt               the model from the best epoch
    fold_N/duke_picking_predictions.csv
    fold_N/duke_test_predictions.csv
    fold_N/results.json                scores, cutoff and times for the fold
    duke_results.csv                   one row per fold
    ispy_predictions.csv               every I-SPY2 patient
    ispy_results.json                  final external scores and timing

FUNCTION DICTIONARY
===================
write_file_safely(path, text)
    Purpose: save a file that other jobs may be reading at the same moment.

load_patient_tables(settings)
    Purpose: read the CSVs and check them.
    Output:  (duke_table, ispy_table).

split_into_groups(duke_table, fold)
    Purpose: step 2.
    Output:  (training_table, picking_table, test_table).

blur_image(image, sigma, axes)
    Purpose: slightly blur a volume along the chosen axes.
    Input:   tensor (channels, depth, X, Y).
    Output:  tensor of the same shape.

move_breast(image)
    Purpose: randomly shift, rotate and zoom. Only used with --strong_augment.
    Input:   tensor (3, depth, X, Y).
    Output:  tensor of the same shape. Pre, post and mask move together.

augment_brightness(image, is_volume, strong)
    Purpose: random brightness changes, for TRAINING patients only.
    Input:   tensor (3, depth, X, Y); strong - use the wider settings.
    Output:  tensor of the same shape. The mask is not changed.

make_loader(table, settings, is_training)
    Purpose: build the PyTorch object that feeds batches to the GPU.
    Output:  DataLoader.

average_features(features, mask, breast_only)
    Purpose: turn a feature map into one number per channel.
    Output:  tensor (batch, channels).

build_classifier(final_norm)
    Purpose: the last layers, which turn 128 numbers into one score.
    Input:   final_norm - put the 128 numbers on a common scale first.
    Output:  nn.Sequential.

build_model(settings)
    Output:  SliceModel or VolumeModel.

predict(model, loader, device)
    Purpose: get the probability of high BPE for every patient in a loader.
    Output:  NumPy array, in the same order as the table.

choose_cutoff(labels, probabilities)
    Purpose: find the cutoff with the best F1 score.
    Output:  float.

score_predictions(labels, probabilities, cutoff)
    Output:  dictionary: AUROC, AUPRC, sensitivity, specificity, F1.

bootstrap_auroc_interval(labels, probabilities)
    Purpose: 95% confidence interval, by resampling patients.
    Output:  [low, high].

train_one_fold(fold, duke_table, settings, device)
    Purpose: steps 2-4.
    Side effect: writes everything in fold_N/.

test_on_ispy(ispy_table, settings, device)
    Purpose: step 5.
    Side effect: writes ispy_predictions.csv and ispy_results.json.

main()
    Runs steps 1-5 in order.

CLASS DICTIONARY
================
BreastDataset
    Represents: a list of patients that PyTorch can load one at a time.
    Fields:     table, is_volume, is_training, strong_augment.
    Why:        PyTorch's DataLoader needs an object with __len__ and
                __getitem__, so several CPU workers can load files at once.

ConvolutionBlock
    Represents: convolution -> GroupNorm -> ReLU.
    Fields:     convolution, norm.
    Why:        used for the first layer and both shrinking layers.

ResidualBlock
    Represents: two convolutions whose result is ADDED to the input.
    Fields:     norm1, convolution1, norm2, convolution2.
    Why:        the shortcut around the block makes deep networks easier to
                train, because the gradient has a direct path back.

ImageEncoder
    Represents: the ResNet that turns one image into 128 numbers.
    Fields:     mixer, first_layer, block1, shrink1, block2, shrink2, block3,
                breast_only_average.
    Why:        2D and 3D need the same layers in the same order. Writing it
                once guarantees they match.

SliceModel
    Represents: the 1, 3, 5, 10 and 15 slice models.
    Fields:     encoder (2D), classifier.
    Why:        it runs the encoder on each slice, then averages the slices.

VolumeModel
    Represents: the 3D model.
    Fields:     encoder (3D), classifier.
    Why:        it runs the encoder once on the whole breast.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

# =============================================================================
# SETTINGS SHARED BY EVERY MODEL
# =============================================================================
FOLDS = [1, 2, 3, 4, 5]
MAX_EPOCHS = 150
PATIENCE = 50                # Stop after this many epochs with no new best.
PICKING_GROUP_SIZE = 100
PICKING_GROUP_SEED = 866     # Fixed, so every model and seed gets the same 100.
HIGH_BPE_WEIGHT = 2.0        # A mistake on a high BPE patient counts double.
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP = 5.0

# Augmentation. There is no contrast or brightness shift: those two change how
# much pre and post appear to differ, which is the thing BPE measures.
AUGMENT_CHANCE = 0.35
SCALE_RANGE = (0.9, 1.1)
GAMMA_RANGE = (0.95, 1.05)
NOISE_SIZE = 0.01
BLUR_CHANCE = 0.05
BLUR_RANGE = (0.3, 0.7)

# Used instead with --strong_augment, to make patients harder to memorize.
# Brightness stops at 1.4x because values above 1 are cut off. Post is brighter
# than pre, so going higher would shrink the enhancement in the brightest tissue.
STRONG_AUGMENT_CHANCE = 0.8
STRONG_SCALE_RANGE = (0.7, 1.4)
MAX_SHIFT_PIXELS = 10
MAX_ROTATION_DEGREES = 10
ZOOM_RANGE = (0.9, 1.1)


# =============================================================================
# DATA
# =============================================================================
class BreastDataset(torch.utils.data.Dataset):
    """
    Loads one patient at a time as a tensor of shape (3, depth, X, Y).
    Channels are pre, post, mask. For slice models, depth = number of slices.
    Using one shape for both means flipping and augmentation are shared code.
    """
    def __init__(self, table, is_volume, is_training, strong_augment):
        self.table = table.reset_index(drop=True)
        self.is_volume = is_volume
        self.is_training = is_training
        self.strong_augment = strong_augment

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        patient = self.table.iloc[index]
        array = np.load(patient["path_padded"])

        if self.is_volume:
            # Saved as (3, X, Y, Z). Move Z next to the channels.
            array = array.transpose(0, 3, 1, 2)
        else:
            # Saved as (slices x 3, X, Y). Split into (slices, 3, X, Y), then
            # swap the first two axes to get (3, slices, X, Y).
            array = array.reshape(-1, 3, *array.shape[1:]).transpose(1, 0, 2, 3)

        # ascontiguousarray() copies the reordered data into one block of
        # memory. torch.from_numpy() then shares that memory without copying.
        image = torch.from_numpy(np.ascontiguousarray(array))

        # Mirror left breasts so every breast faces the same way. X is the
        # second-to-last axis. Pre, post and mask flip together.
        if patient["breast_used"] == "L":
            image = torch.flip(image, dims=[-2])

        if self.is_training and self.strong_augment:
            image = move_breast(image)
        if self.is_training:
            image = augment_brightness(image, self.is_volume, self.strong_augment)

        label = torch.tensor(patient["binary_label"], dtype=torch.float32)
        return image, label


def write_file_safely(path, text):
    """
    Purpose: save a file that other jobs may be reading at the same moment.
    How:     write a temporary file, then rename it. os.replace() (Python
             standard library) swaps the name in one step, so another job sees
             the old file or the new one, never a half-written one.
    """
    temporary_path = Path(f"{path}.{os.getpid()}.{os.uname().nodename}.tmp")
    temporary_path.write_text(text)
    os.replace(temporary_path, path)


def load_patient_tables(settings):
    """
    Purpose: read the Duke and I-SPY2 CSVs and check them.
    Input:   settings.
    Output:  (duke_table, ispy_table), each with a "breast_used" column added.
    """
    csv_folder = Path(settings.data_folder) / "csv"
    # patient_list.csv records the TUMOR side. The images show the other breast.
    patient_list = pd.read_csv(settings.patient_list)
    patient_list["breast_used"] = patient_list["tumor_side"].map({"L": "R", "R": "L"})

    tables = []
    for dataset in ("duke", "ispy"):
        table = pd.read_csv(csv_folder / f"{dataset}_{settings.model}_{settings.task}.csv")
        # merge() matches rows by patient_id. validate="one_to_one" stops the
        # script if a patient appears twice.
        table = table.merge(patient_list[["patient_id", "breast_used"]],
                            on="patient_id", how="left", validate="one_to_one")
        if table["breast_used"].isna().any():
            raise ValueError(f"Some {dataset} patients have no side in patient_list.csv")
        missing_files = [path for path in table["path_padded"] if not Path(path).exists()]
        if missing_files:
            raise FileNotFoundError(f"{len(missing_files)} {dataset} images missing, e.g. {missing_files[0]}")
        # A fixed order makes the random split below repeatable.
        tables.append(table.sort_values("patient_id").reset_index(drop=True))
    return tables[0], tables[1]


def split_into_groups(duke_table, fold):
    """
    Purpose: split Duke into training, picking and test for one fold.
    Inputs:  duke_table; fold (1-5).
    Output:  (training_table, picking_table, test_table).
    How:     train_test_split() is from scikit-learn. stratify keeps the same
             mix of BPE grades 1-4 in both parts.
    """
    test_table = duke_table[duke_table["fold_id"] == fold]
    other_patients = duke_table[duke_table["fold_id"] != fold]
    training_table, picking_table = train_test_split(
        other_patients, test_size=PICKING_GROUP_SIZE,
        stratify=other_patients["bpe_grade"], random_state=PICKING_GROUP_SEED + fold)
    return training_table, picking_table, test_table


def blur_image(image, sigma, axes):
    """
    Purpose: slightly blur a volume along the chosen axes.
    Inputs:  image - (channels, depth, X, Y); sigma - blur strength in pixels;
             axes - which of depth (1), X (2) and Y (3) to blur.
    Output:  tensor of the same shape.
    How:     slide a small bell-shaped filter along one axis at a time. This
             gives the same result as one big 3D filter, but is much faster.
    """
    width = max(3, int(6 * sigma) | 1)  # "| 1" makes the number odd.
    distance = torch.arange(width, dtype=torch.float32) - width // 2
    bell = torch.exp(-distance ** 2 / (2 * sigma ** 2))
    bell = bell / bell.sum()

    channels = image.shape[0]
    blurred = image.unsqueeze(0)  # conv3d() needs a batch axis in front.
    for axis in axes:
        filter_shape = [1, 1, 1]
        filter_shape[axis - 1] = width
        padding = [size // 2 for size in filter_shape]
        bell_filter = bell.view(1, 1, *filter_shape).repeat(channels, 1, 1, 1, 1)
        # groups=channels blurs each channel separately, so pre and post never mix.
        blurred = F.conv3d(blurred, bell_filter, padding=padding, groups=channels)
    return blurred.squeeze(0)


def move_breast(image):
    """
    Purpose: randomly shift, rotate and zoom, so no patient looks identical twice.
    Input:   image - (3, depth, X, Y), values 0-1.
    Output:  tensor of the same shape. The mask is still only 0 or 1.
    How:     pick one random movement and apply it to pre, post, mask and every
             slice, so they stay lined up. There is no left-right flip, because
             all breasts were already turned to face the same way.
    Concept: affine_grid() and grid_sample() are from PyTorch. The first works
             out which old position each new pixel comes from. The second reads
             the image there, blending the 4 nearest pixels.
    """
    if torch.rand(1).item() > STRONG_AUGMENT_CHANCE:
        return image

    # uniform_(-1, 1) gives random numbers from -1 to 1.
    angle = torch.empty(1).uniform_(-1, 1) * np.deg2rad(MAX_ROTATION_DEGREES)
    zoom = torch.empty(1).uniform_(*ZOOM_RANGE)
    # affine_grid() measures the image from -1 to 1, so its full width is 2.
    shift = torch.empty(2).uniform_(-1, 1) * MAX_SHIFT_PIXELS * 2 / image.shape[-1]

    # The 2x3 matrix holds the rotation and zoom, then the shift. It goes from
    # NEW positions back to OLD ones, so dividing by zoom makes the breast bigger.
    cosine, sine = torch.cos(angle) / zoom, torch.sin(angle) / zoom
    movement = torch.stack([torch.cat([cosine, -sine, shift[0:1]]),
                            torch.cat([sine, cosine, shift[1:2]])])

    # grid_sample() wants (batch, channels, X, Y), so treat depth as the batch.
    slices = image.transpose(0, 1)
    # expand() reuses the same movement for every slice without copying it.
    grid = F.affine_grid(movement.expand(len(slices), 2, 3), slices.shape, align_corners=False)
    # Anything that moves in from outside the image is 0, like the padding.
    moved = F.grid_sample(slices, grid, mode="bilinear", align_corners=False).transpose(0, 1)

    # Blending gives the mask edge values between 0 and 1. Make it 0 or 1 again.
    return torch.cat([moved[0:2], (moved[2:3] > 0.5).float()])


def augment_brightness(image, is_volume, strong):
    """
    Purpose: random brightness changes, for TRAINING patients only.
    Input:   image - (3, depth, X, Y), values 0-1; strong - use the wider range.
    Output:  tensor of the same shape, values still 0-1.
    How:     pre and post always get the SAME scale, gamma and blur.
             Slices are blurred in X and Y. 3D is also blurred in Z.
    """
    if torch.rand(1).item() > (STRONG_AUGMENT_CHANCE if strong else AUGMENT_CHANCE):
        return image

    pre_and_post = image[0:2]
    noise_size = NOISE_SIZE
    # uniform_() fills a tensor with a random number from the given range.
    if strong:
        # Pick on a log scale, so darker and brighter are equally likely.
        scale = float(np.exp(torch.empty(1).uniform_(*np.log(STRONG_SCALE_RANGE)).item()))
        # Darker images get less noise, or it would bury the enhancement.
        noise_size = NOISE_SIZE * min(scale, 1)
    else:
        scale = torch.empty(1).uniform_(*SCALE_RANGE).item()
    gamma = torch.empty(1).uniform_(*GAMMA_RANGE).item()
    pre_and_post = (pre_and_post * scale).clamp(0, 1) ** gamma
    pre_and_post = pre_and_post + torch.randn_like(pre_and_post) * noise_size

    if torch.rand(1).item() < BLUR_CHANCE:
        sigma = torch.empty(1).uniform_(*BLUR_RANGE).item()
        pre_and_post = blur_image(pre_and_post, sigma, axes=(1, 2, 3) if is_volume else (2, 3))

    # Put the untouched mask back as the third channel.
    return torch.cat([pre_and_post.clamp(0, 1), image[2:3]])


def make_loader(table, settings, is_training):
    """
    Purpose: build the PyTorch object that feeds batches to the GPU.
    Inputs:  table of patients; settings; is_training.
    Output:  DataLoader. Training patients are shuffled every epoch. Others
             stay in order, so predictions line up with the table.
    Concept: num_workers starts extra processes that load files in advance.
             pin_memory speeds up copying from normal memory to the GPU.
    """
    dataset = BreastDataset(table, settings.model == "3d", is_training, settings.strong_augment)

    # With --final_norm, the model compares patients within a batch, so it
    # crashes on a batch of 1. That happens when dividing the patients into
    # batches leaves 1 over (593 patients in batches of 8). Skip that leftover.
    # Patients are reshuffled, so a different one is skipped every epoch.
    one_patient_left_over = len(table) % settings.batch_size == 1
    skip_last_batch = is_training and settings.final_norm and one_patient_left_over
    return torch.utils.data.DataLoader(
        dataset, batch_size=settings.batch_size, shuffle=is_training, drop_last=skip_last_batch,
        num_workers=settings.workers, pin_memory=torch.cuda.is_available())


# =============================================================================
# MODELS
# =============================================================================
class ConvolutionBlock(nn.Module):
    """
    Convolution -> GroupNorm -> ReLU.
    convolution_type is nn.Conv2d (3x3 filter) or nn.Conv3d (3x3x3 filter).
    stride=2 halves the image size.
    GroupNorm is used instead of BatchNorm because it does not depend on batch
    size, which is different for slices (20) and 3D (8).
    """
    def __init__(self, convolution_type, channels_in, channels_out, stride):
        super().__init__()
        self.convolution = convolution_type(channels_in, channels_out, kernel_size=3,
                                            stride=stride, padding=1, bias=False)
        self.norm = nn.GroupNorm(8, channels_out)

    def forward(self, x):
        return F.relu(self.norm(self.convolution(x)))


class ResidualBlock(nn.Module):
    """Two convolutions whose result is added to the input: output = x + change."""
    def __init__(self, convolution_type, channels):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.convolution1 = convolution_type(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, channels)
        self.convolution2 = convolution_type(channels, channels, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        change = self.convolution1(F.relu(self.norm1(x)))
        change = self.convolution2(F.relu(self.norm2(change)))
        return x + change


def average_features(features, mask, breast_only):
    """
    Purpose: turn a feature map into one number per channel.
    Inputs:  features - (batch, 128, ...); mask - (batch, 1, ...) full size;
             breast_only - average over the breast instead of the whole image.
    Output:  (batch, 128).
    """
    image_axes = tuple(range(2, features.dim()))  # (2, 3) in 2D, (2, 3, 4) in 3D.
    if not breast_only:
        return features.mean(dim=image_axes)

    # Shrink the mask to the size of the feature map. mode="area" averages, so
    # each value is the fraction of that spot that is breast (0 to 1).
    breast_fraction = F.interpolate(mask, size=features.shape[2:], mode="area")
    weighted_sum = (features * breast_fraction).sum(dim=image_axes)
    # clamp() avoids dividing by zero if a mask were ever empty.
    return weighted_sum / breast_fraction.sum(dim=image_axes).clamp(min=1e-6)


class ImageEncoder(nn.Module):
    """
    The ResNet. Turns one image (pre, post, mask) into 128 numbers.
    Channels grow 3 -> 32 -> 64 -> 128 while the image shrinks.
    """
    def __init__(self, convolution_type, first_stride, breast_only_average):
        super().__init__()
        self.breast_only_average = breast_only_average
        # A 1x1 filter that learns how to combine pre, post and mask.
        self.mixer = convolution_type(3, 3, kernel_size=1, bias=False)
        self.first_layer = ConvolutionBlock(convolution_type, 3, 32, stride=first_stride)
        self.block1 = ResidualBlock(convolution_type, 32)
        self.shrink1 = ConvolutionBlock(convolution_type, 32, 64, stride=2)
        self.block2 = ResidualBlock(convolution_type, 64)
        self.shrink2 = ConvolutionBlock(convolution_type, 64, 128, stride=2)
        self.block3 = ResidualBlock(convolution_type, 128)

    def forward(self, image):
        x = self.mixer(image)
        x = self.block1(self.first_layer(x))
        x = self.block2(self.shrink1(x))
        x = self.block3(self.shrink2(x))
        return average_features(x, image[:, 2:3], self.breast_only_average)


def build_classifier(final_norm):
    """
    Purpose: the last layers: 128 numbers in, 1 number out (before the sigmoid).
    Input:   final_norm - True adds BatchNorm in front.
    Output:  nn.Sequential, which runs its layers in order.
    Concept: nn.BatchNorm1d is from PyTorch. For each of the 128 numbers, it
             subtracts the average of the patients in the batch and divides by
             their spread. What all patients share is removed, so what differs
             between them stands out. When predicting, it uses averages saved
             during training, so a patient's score does not depend on who else
             is in the batch.
    """
    layers = [nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)]
    if final_norm:
        # BatchNorm starts at fixed values and uses no random numbers, so every
        # other layer still gets the same starting weights for the same seed.
        layers.insert(0, nn.BatchNorm1d(128))
    return nn.Sequential(*layers)


class SliceModel(nn.Module):
    """1, 3, 5, 10 and 15 slices: encode every slice, average, classify."""
    def __init__(self, breast_only_average, final_norm):
        super().__init__()
        self.encoder = ImageEncoder(nn.Conv2d, first_stride=1, breast_only_average=breast_only_average)
        self.classifier = build_classifier(final_norm)

    def forward(self, x):
        batch_size, channels, slice_count, width, height = x.shape
        # Treat every slice as its own 2D image so the GPU can encode them all
        # at once: (batch, 3, slices, X, Y) -> (batch x slices, 3, X, Y).
        slices = x.transpose(1, 2).reshape(batch_size * slice_count, channels, width, height)
        slice_features = self.encoder(slices)
        # Back to (batch, slices, 128), then average the slices.
        patient_features = slice_features.view(batch_size, slice_count, -1).mean(dim=1)
        return self.classifier(patient_features).squeeze(1)


class VolumeModel(nn.Module):
    """3D: encode the whole breast at once, then classify."""
    def __init__(self, breast_only_average, final_norm):
        super().__init__()
        # first_stride=2 halves the volume right away. Without it, the model
        # needs roughly 8 times more GPU memory.
        self.encoder = ImageEncoder(nn.Conv3d, first_stride=2, breast_only_average=breast_only_average)
        self.classifier = build_classifier(final_norm)

    def forward(self, x):
        return self.classifier(self.encoder(x)).squeeze(1)


def build_model(settings):
    """Choose the model class from the model name."""
    if settings.model == "3d":
        return VolumeModel(settings.breast_only_average, settings.final_norm)
    return SliceModel(settings.breast_only_average, settings.final_norm)


# =============================================================================
# PREDICTING AND SCORING
# =============================================================================
@torch.no_grad()  # Do not store gradients. Saves memory when only predicting.
def predict(model, loader, device):
    """
    Purpose: get the probability of high BPE for every patient in a loader.
    Output:  NumPy array, in the same order as the table.
    Concept: autocast runs the math in BF16, a 16-bit number format that is
             faster and uses less memory than the normal 32-bit format.
    """
    model.eval()
    probabilities = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            outputs = model(images)
        # sigmoid() turns any number into a probability from 0 to 1.
        probabilities.append(torch.sigmoid(outputs.float()).cpu().numpy())
    return np.concatenate(probabilities)


def choose_cutoff(labels, probabilities):
    """
    Purpose: find the cutoff with the best F1 score.
    Output:  float. Patients at or above it are called high BPE.
    How:     precision_recall_curve() is from scikit-learn. It tries every
             probability as a cutoff. Its last entry has no cutoff, so skip it.
    """
    precision, recall, cutoffs = precision_recall_curve(labels, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-9)
    return float(cutoffs[np.argmax(f1)])


def score_predictions(labels, probabilities, cutoff):
    """Output: dictionary with AUROC, AUPRC, sensitivity, specificity and F1."""
    labels = np.asarray(labels)
    called_high = probabilities >= cutoff
    true_high = int((called_high & (labels == 1)).sum())
    true_low = int((~called_high & (labels == 0)).sum())
    false_high = int((called_high & (labels == 0)).sum())
    missed_high = int((~called_high & (labels == 1)).sum())
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "sensitivity": true_high / (true_high + missed_high),
        "specificity": true_low / (true_low + false_high),
        "f1": 2 * true_high / (2 * true_high + false_high + missed_high),
        "cutoff": cutoff,
        "patients": len(labels),
        "high_bpe_patients": int(labels.sum()),
    }


def bootstrap_auroc_interval(labels, probabilities):
    """
    Purpose: 95% confidence interval for the AUROC, by resampling patients.
    Output:  [low, high].
    How:     draw the same number of patients at random WITH repeats, 2000
             times, and get the AUROC each time. Keep the middle 95%.
    """
    labels = np.asarray(labels)
    random_numbers = np.random.default_rng(0)
    scores = []
    while len(scores) < 2000:
        chosen = random_numbers.integers(0, len(labels), len(labels))
        # AUROC needs at least one high and one low patient.
        if labels[chosen].min() != labels[chosen].max():
            scores.append(roc_auc_score(labels[chosen], probabilities[chosen]))
    return [float(value) for value in np.percentile(scores, [2.5, 97.5])]


# =============================================================================
# TRAINING ONE FOLD
# =============================================================================
def train_one_fold(fold, duke_table, settings, device):
    """
    Purpose: steps 2-4 of the File Description for one fold.
    Inputs:  fold (1-5), duke_table, settings, device (the GPU).
    Output:  none. Everything is written to fold_N/.
    """
    fold_folder = Path(settings.output_folder) / f"fold_{fold}"
    fold_folder.mkdir(exist_ok=True)
    training_table, picking_table, test_table = split_into_groups(duke_table, fold)
    print(f"\n=== Fold {fold}: {len(training_table)} training, {len(picking_table)} picking, "
          f"{len(test_table)} test ===", flush=True)

    # Set the random seed for each fold separately, so a fold gives the same
    # starting weights whether or not earlier folds were skipped.
    torch.manual_seed(settings.seed * 100 + fold)

    training_loader = make_loader(training_table, settings, is_training=True)
    picking_loader = make_loader(picking_table, settings, is_training=False)
    picking_labels = picking_table["binary_label"].to_numpy()

    model = build_model(settings).to(device)
    # AdamW is the PyTorch optimizer that updates the weights.
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=WEIGHT_DECAY)
    high_bpe_weight = torch.tensor(HIGH_BPE_WEIGHT, device=device)

    best_auroc, best_epoch, seconds_to_best = -1.0, 0, 0.0
    history = []
    fold_start = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        losses = []
        for images, labels in training_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()  # Clear the gradients from the last batch.
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                outputs = model(images)
            # The loss compares the outputs with the real labels.
            loss = F.binary_cross_entropy_with_logits(outputs.float(), labels, pos_weight=high_bpe_weight)
            loss.backward()  # Work out how each weight affected the loss.
            # Limit the size of the update, so one odd batch cannot wreck the model.
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            optimizer.step()  # Change the weights.
            losses.append(loss.item())

        training_loss = float(np.mean(losses))
        if not np.isfinite(training_loss):
            raise RuntimeError(f"The loss became {training_loss} in fold {fold}, epoch {epoch}")
        training_seconds = time.time() - epoch_start

        # Check the PICKING group. The test fold is not looked at here.
        picking_auroc = float(roc_auc_score(picking_labels, predict(model, picking_loader, device)))
        is_new_best = picking_auroc > best_auroc
        if is_new_best:
            best_auroc, best_epoch = picking_auroc, epoch
            seconds_to_best = time.time() - fold_start
            # state_dict() is every weight in the model.
            torch.save(model.state_dict(), fold_folder / "best_model.pt")

        history.append({"epoch": epoch, "training_loss": training_loss, "picking_auroc": picking_auroc,
                        "training_seconds": training_seconds, "total_seconds": time.time() - epoch_start})
        # Written every epoch, so nothing is lost if the job is stopped.
        pd.DataFrame(history).to_csv(fold_folder / "history.csv", index=False)
        print(f"fold {fold} epoch {epoch:3d}  loss {training_loss:.4f}  picking AUROC {picking_auroc:.4f}  "
              f"{history[-1]['total_seconds']:.0f}s{'  <- best' if is_new_best else ''}", flush=True)

        if epoch - best_epoch >= PATIENCE:
            print(f"No new best in {PATIENCE} epochs, so stop.", flush=True)
            break
    total_seconds = time.time() - fold_start

    # Go back to the best epoch and choose the cutoff on the PICKING group.
    model.load_state_dict(torch.load(fold_folder / "best_model.pt", map_location=device))
    picking_probabilities = predict(model, picking_loader, device)
    cutoff = choose_cutoff(picking_labels, picking_probabilities)

    # The one and only time this model sees the TEST fold.
    test_probabilities = predict(model, make_loader(test_table, settings, is_training=False), device)
    results = {"fold": fold, **score_predictions(test_table["binary_label"], test_probabilities, cutoff)}
    results.update({
        "picking_auroc": best_auroc, "best_epoch": best_epoch, "epochs_run": len(history),
        "seconds_to_best_epoch": seconds_to_best, "total_training_seconds": total_seconds,
        "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0,
    })

    for group_name, table, probabilities in (("picking", picking_table, picking_probabilities),
                                             ("test", test_table, test_probabilities)):
        predictions = table[["patient_id", "bpe_grade", "binary_label"]].copy()
        predictions["probability"] = probabilities
        predictions["called_high"] = (probabilities >= cutoff).astype(int)
        predictions.to_csv(fold_folder / f"duke_{group_name}_predictions.csv", index=False)

    # Written last. main() uses this file to know that the fold is finished.
    write_file_safely(fold_folder / "results.json", json.dumps(results, indent=2))
    print(f"Fold {fold} TEST AUROC {results['auroc']:.4f}  (picking AUROC {best_auroc:.4f}, "
          f"best epoch {best_epoch})", flush=True)


# =============================================================================
# EXTERNAL TEST
# =============================================================================
def test_on_ispy(ispy_table, settings, device):
    """
    Purpose: score every I-SPY2 patient with all five models.
    Output:  none. Writes ispy_predictions.csv and ispy_results.json.
    How:     average the five probabilities and the five cutoffs, both of which
             were chosen without I-SPY2.
    """
    models, cutoffs = [], []
    for fold in FOLDS:
        fold_folder = Path(settings.output_folder) / f"fold_{fold}"
        model = build_model(settings).to(device)
        model.load_state_dict(torch.load(fold_folder / "best_model.pt", map_location=device))
        models.append(model)
        cutoffs.append(json.loads((fold_folder / "results.json").read_text())["cutoff"])

    predictions = ispy_table[["patient_id", "bpe_grade", "binary_label"]].copy()
    # This time includes reading the .npy files and running the model. It does
    # not include preprocessing. Files are read again for each of the 5 models.
    start = time.time()
    for fold, model in zip(FOLDS, models):
        predictions[f"probability_fold{fold}"] = predict(
            model, make_loader(ispy_table, settings, is_training=False), device)
    prediction_seconds = time.time() - start

    fold_columns = [f"probability_fold{fold}" for fold in FOLDS]
    predictions["probability"] = predictions[fold_columns].mean(axis=1)
    cutoff = float(np.mean(cutoffs))
    predictions["called_high"] = (predictions["probability"] >= cutoff).astype(int)
    predictions.to_csv(Path(settings.output_folder) / "ispy_predictions.csv", index=False)

    probabilities = predictions["probability"].to_numpy()
    results = score_predictions(ispy_table["binary_label"], probabilities, cutoff)
    results["auroc_95_interval"] = bootstrap_auroc_interval(ispy_table["binary_label"], probabilities)
    results["prediction_seconds_per_patient_all_5_models"] = prediction_seconds / len(ispy_table)
    (Path(settings.output_folder) / "ispy_results.json").write_text(json.dumps(results, indent=2))
    low, high = results["auroc_95_interval"]
    print(f"\nI-SPY2 AUROC {results['auroc']:.4f} (95% CI {low:.4f} to {high:.4f})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        choices=["1slice", "3slice", "5slice", "10slice", "15slice", "3d"])
    parser.add_argument("--task", required=True, choices=["12v34", "123v4"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--data_folder", required=True, help="output folder of the preprocessing job")
    parser.add_argument("--patient_list", required=True)
    parser.add_argument("--output_folder", required=True)
    parser.add_argument("--folds", default="1,2,3,4,5")
    parser.add_argument("--breast_only_average", action="store_true")
    parser.add_argument("--final_norm", action="store_true",
                        help="compare patients within a batch (BatchNorm) before the classifier")
    parser.add_argument("--strong_augment", action="store_true",
                        help="wider brightness changes, plus random shift, rotation and zoom")
    parser.add_argument("--workers", type=int, default=8)
    settings = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: no GPU found. This will be extremely slow.", flush=True)

    # Step 1. Read and check the patients.
    duke_table, ispy_table = load_patient_tables(settings)
    print(f"{settings.model} {settings.task} seed {settings.seed}: "
          f"{len(duke_table)} Duke, {len(ispy_table)} I-SPY2", flush=True)

    # Save the settings. If this folder already has a run with DIFFERENT
    # settings, stop, so two different runs can never be mixed together.
    output_folder = Path(settings.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    all_settings = {name: value for name, value in vars(settings).items() if name not in ("folds", "workers")}
    all_settings.update({
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "picking_group_size": PICKING_GROUP_SIZE,
        "picking_group_seed": PICKING_GROUP_SEED, "high_bpe_weight": HIGH_BPE_WEIGHT,
        "weight_decay": WEIGHT_DECAY, "gradient_clip": GRADIENT_CLIP, "augment_chance": AUGMENT_CHANCE,
        "scale_range": list(SCALE_RANGE), "gamma_range": list(GAMMA_RANGE), "noise_size": NOISE_SIZE,
        "blur_chance": BLUR_CHANCE, "blur_range": list(BLUR_RANGE), "precision": "bf16",
        "left_breasts_mirrored": True,
    })
    # Runs made before these two options existed do not list them. Leave them
    # out when they are off, so those runs can still be resumed.
    if not settings.final_norm:
        del all_settings["final_norm"]
    if settings.strong_augment:
        # These replace the normal augment_chance and scale_range.
        all_settings.update({
            "augment_chance": STRONG_AUGMENT_CHANCE, "scale_range": list(STRONG_SCALE_RANGE),
            "max_shift_pixels": MAX_SHIFT_PIXELS, "max_rotation_degrees": MAX_ROTATION_DEGREES,
            "zoom_range": list(ZOOM_RANGE),
        })
    else:
        del all_settings["strong_augment"]
    settings_file = output_folder / "settings.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != all_settings:
        raise SystemExit(f"{output_folder} already holds a run with different settings. Use another folder.")
    write_file_safely(settings_file, json.dumps(all_settings, indent=2))

    # Step 2 is repeated inside train_one_fold(). Here it is only written down.
    group_rows = []
    for fold in FOLDS:
        for group_name, table in zip(("training", "picking", "test"), split_into_groups(duke_table, fold)):
            for patient_id in table["patient_id"]:
                group_rows.append({"fold": fold, "patient_id": patient_id, "group": group_name})
    write_file_safely(output_folder / "patient_groups.csv", pd.DataFrame(group_rows).to_csv(index=False))

    # Steps 2-4. Train each fold, skipping any that already finished.
    for fold in [int(number) for number in settings.folds.split(",")]:
        if (output_folder / f"fold_{fold}" / "results.json").exists():
            print(f"Fold {fold} is already finished, so skip it.", flush=True)
        else:
            train_one_fold(fold, duke_table, settings, device)

    # Step 5. Only when all five folds exist.
    result_files = [output_folder / f"fold_{fold}" / "results.json" for fold in FOLDS]
    if not all(result_file.exists() for result_file in result_files):
        print("Not all 5 folds are finished, so I-SPY2 was NOT scored.")
        return
    duke_results = pd.DataFrame([json.loads(result_file.read_text()) for result_file in result_files])
    duke_results.to_csv(output_folder / "duke_results.csv", index=False)
    print(f"\nDuke TEST AUROC {duke_results['auroc'].mean():.4f} (SD across folds {duke_results['auroc'].std():.4f})")
    test_on_ispy(ispy_table, settings, device)
    print("DONE")


# DataLoader workers may import this file. This check stops them running main().
if __name__ == "__main__":
    main()
