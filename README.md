# Fast Single Image Super-Resolution - Lab 7

This project is my implementation of a fast single image super-resolution model for Lab 7. The task is to take a low-resolution RGB image patch of size `32 × 32` and reconstruct a higher-resolution image patch of size `128 × 128`, which means the model performs a `×4` upscaling.

The main aim of this lab was not only to make the output image look close to the original high-resolution image, but also to keep the model reasonably small and fast. Since this is meant to be close to real-time super-resolution, I designed the network with a balance between image quality, number of parameters, and inference speed.

---

## Project Overview

In this lab I worked on the full super-resolution pipeline:

1. Loading the provided high-resolution image dataset.
2. Normalising the image values to the `[0, 1]` range.
3. Creating matching low-resolution images by downsampling each high-resolution image by a factor of `4`.
4. Building a PyTorch `Dataset` class for loading LR/HR image pairs.
5. Splitting the data into training and validation sets.
6. Designing a CNN-based residual super-resolution model in `models.py`.
7. Training the model using MSE loss and Adam optimiser.
8. Evaluating the validation output using PSNR and SSIM.
9. Saving the trained weights as `model.pth` for submission.

The final model takes an input tensor of shape:

```text
(B, 3, 32, 32)
```

and produces an output tensor of shape:

```text
(B, 3, 128, 128)
```

where `B` is the batch size.

---

## Files in this Project

```text
Lab 7.ipynb      Main notebook containing preprocessing, dataset creation, training, validation, and saving steps
models.py        Contains the SuperResolutionModel class used for submission
lab_7.py         Placeholder file only, not used for the implementation
model.pth        Final saved model weights generated after training
best_model.pth   Best validation model saved during training
```

The important implementation file is `models.py`, because the evaluation system expects the model class to be called exactly:

```python
SuperResolutionModel
```

The saved model file also has to be named:

```text
model.pth
```

---

## Dataset Preprocessing

The provided dataset was downloaded as a compressed NumPy file:

```text
/home/tcd/super_resolution/dataset.npz
```

The dataset contains high-resolution images. I first normalised the image values by dividing by `255.0`, because the original images are 8-bit images with pixel values from `0` to `255`. After normalisation, all images have pixel values in the range `[0, 1]`.

I also converted the images to `float32` to reduce memory usage compared to `float64`, while still keeping enough precision for neural network training.

```python
hr_images = hr_images / 255.0
hr_images = hr_images.astype(np.float32)
```

After this, I created the low-resolution image pairs by downsampling each `128 × 128` image to `32 × 32` using `skimage.transform.rescale` with a scale factor of `1/4`.

```python
scale_factor = 1 / 4
```

I used anti-aliasing during downsampling because without it the image can become jagged or contain unwanted aliasing artefacts. The resized images were then stacked into one NumPy array.

The final low-resolution image array had the shape:

```text
(17354, 32, 32, 3)
```

The processed LR/HR pairs were saved into:

```text
/home/tcd/super_resolution/hr_lr_pairs.npz
```

This file contains:

```text
lr_images   Low-resolution images, shape approximately (N, 32, 32, 3)
hr_images   High-resolution target images, shape approximately (N, 128, 128, 3)
```

---

## Train and Validation Split

I used a 90/10 training and validation split using `train_test_split` from scikit-learn.

```python
train_idx, val_idx = train_test_split(indices, test_size=0.1, random_state=42)
```

I used `random_state=42` so that the split is reproducible. This means that if the notebook is run again, the same images should go into the training and validation sets.

The training dataset used random horizontal flipping as a simple augmentation method. This helps the model see more variation without needing an extra dataset.

```python
if self.augment and np.random.rand() > 0.5:
    lr = np.fliplr(lr).copy()
    hr = np.fliplr(hr).copy()
```

The validation dataset does not use augmentation, because validation should measure the model on fixed images.

---

## Model Architecture

The model is implemented in `models.py` as `SuperResolutionModel`.

I used a residual CNN architecture because residual connections help the model train more easily. Instead of forcing every layer to learn the complete output directly, the residual blocks learn corrections or differences. This also helps reduce vanishing gradient problems and allows the network to be a bit deeper without becoming too hard to train.

### Main Design Choices

The model contains:

- An initial convolution layer for early feature extraction.
- Three early residual blocks.
- A main residual trunk made of six residual blocks.
- A long skip connection around the main residual trunk.
- Two `PixelShuffle(2)` upsampling stages.
- A final convolution layer to produce the RGB output.
- A bicubic skip connection for more stable output.

The model uses `64` feature channels internally.

---

## Residual Block

Each residual block keeps the same number of channels and keeps the spatial size unchanged.

The block structure is:

```text
Conv2D → ReLU → Conv2D → scaled residual add
```

In code, the residual block returns:

```python
return x + out * self.scale
```

I used a residual scaling factor of `0.1`. This means the block only adds a small residual correction to the original input. I used this because it can make training more stable, especially when stacking multiple residual blocks.

The convolution layers use a kernel size of `3 × 3` and padding of `1`, so the height and width stay the same. For example, a `32 × 32` feature map remains `32 × 32` after these convolutions.

---

## Upsampling Method

For upsampling, I used `PixelShuffle` instead of directly resizing the image with interpolation inside the main model.

The model upsamples in two stages:

```text
32 × 32  →  64 × 64  →  128 × 128
```

Each stage first increases the number of channels using a convolution, and then `PixelShuffle(2)` rearranges those channels into spatial resolution.

For example:

```python
nn.Conv2d(feature_dim, feature_dim * 4, 3, padding=1)
nn.PixelShuffle(2)
```

This is useful because the network learns how to create the missing high-resolution details instead of only using fixed interpolation.

---

## Bicubic Skip Connection

I also added a bicubic skip connection in the forward pass.

The model first creates a bicubic upsampled version of the input image:

```python
base = F.interpolate(
    x,
    scale_factor=self.upscale_factor,
    mode="bicubic",
    align_corners=False
)
```

Then the model output is added as a smaller correction:

```python
return base + 0.1 * out
```

The idea is that bicubic interpolation already gives a reasonable baseline super-resolved image. The neural network then only needs to learn the missing details and corrections. This makes the output more stable and helps avoid very noisy predictions early in training.

---

## Model Size

The model has:

```text
1,003,651 trainable parameters
```

This is below the lab limit of `5 million` parameters.

This was important because the lab evaluation checks model quality but also checks that the parameter count is not too high. Keeping the model near 1 million parameters gives a reasonable balance between performance and efficiency.

---

## Training Setup

The model was trained using PyTorch.

### Hyperparameters Used

```text
Batch size:       16
Learning rate:    0.001
Epochs:           4
Loss function:    MSELoss
Optimiser:        Adam
Scheduler:        ReduceLROnPlateau
```

I used MSE loss because it directly penalises the pixel-wise difference between the super-resolved image and the original high-resolution target image.

```python
criterion = nn.MSELoss()
```

The optimiser used was Adam:

```python
optimizer = optim.Adam(sr_model.parameters(), lr=LEARNING_RATE)
```

I also used a learning rate scheduler:

```python
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=3
)
```

This reduces the learning rate if the validation loss stops improving.

---

## Evaluation Metrics

I evaluated the model using:

### 1. Validation Loss

This is the average MSE loss on the validation set.

### 2. PSNR

PSNR stands for Peak Signal-to-Noise Ratio. A higher PSNR usually means the reconstructed image is closer to the original image in terms of pixel-level error.

### 3. SSIM

SSIM stands for Structural Similarity Index Measure. It measures how structurally similar the generated image is to the target image. This is useful because two images may have similar pixel error but still look different visually.

---

## Results

After training for 4 epochs, the final validation result was:

```text
Train Loss: 0.003632
Val Loss:   0.003868
PSNR:       26.63 dB
SSIM:       0.7020
```

The best PSNR achieved during training was:

```text
26.63 dB
```

The model weights were first saved as:

```text
best_model.pth
```

Then I loaded the best model weights and saved them in the required submission format as:

```text
model.pth
```

I also verified that `model.pth` contains a `state_dict` and can be loaded back into `SuperResolutionModel` correctly.

---

## How to Run the Project

### 1. Open the notebook

Open:

```text
Lab 7.ipynb
```

This notebook contains the full workflow from dataset download to model training.

### 2. Mount Google Drive in Colab

The notebook starts by mounting Google Drive:

```python
from google.colab import drive
drive.mount('/content/gdrive')
```

Then it changes directory to the lab folder:

```python
%cd /content/gdrive/MyDrive/4c16-labs/code/lab-07/
```

### 3. Download the dataset

The dataset is downloaded using `curl` into:

```text
/home/tcd/super_resolution/dataset.npz
```

### 4. Create LR/HR pairs

Run the preprocessing cells to create:

```text
/home/tcd/super_resolution/hr_lr_pairs.npz
```

### 5. Train the model

Run the cells that define:

- `SuperResolutionDataset`
- `DataLoader`
- `SuperResolutionModel`
- training loop
- validation loop

### 6. Save the model

At the end, the notebook saves the final model weights as:

```text
model.pth
```

This is the file needed for submission.

---

## Important Notes

- `lab_7.py` is only a placeholder and was not used for the implementation.
- The model class name in `models.py` must stay as `SuperResolutionModel`.
- The final weights must be saved as `model.pth`.
- The submitted model must stay below `5 million` parameters.
- My current model has about `1.00 million` trainable parameters.
- The notebook currently trains for only 4 epochs, so training for longer may improve PSNR and SSIM.

---

## Limitations and Possible Improvements

The current model gives a reasonable result, but there are several improvements that could be tried:

1. **Train for more epochs**  
   The model was only trained for 4 epochs. More training would likely improve the validation metrics.

2. **Use L1 loss or combined loss**  
   MSE loss is simple, but L1 loss can sometimes produce sharper images. A combination of MSE/L1 with SSIM-based loss could also be tested.

3. **Add more augmentation**  
   I only used horizontal flipping. Other augmentations such as vertical flips, rotations, or colour jitter could make the model more robust.

4. **Measure inference time**  
   Since the lab focuses on fast super-resolution, timing the model inference would be useful to compare against the target of around `0.03 s` per frame.

5. **Try a lighter model**  
   The model is already below the parameter limit, but a smaller version could be tested if speed becomes more important than PSNR.

6. **Try perceptual or edge-aware losses**  
   Pixel losses do not always match human visual quality. Other losses might improve the sharpness of reconstructed details.

---

## Summary

Overall, I implemented a complete fast image super-resolution pipeline. I created low-resolution and high-resolution image pairs, built a PyTorch dataset, designed a residual CNN with PixelShuffle upsampling, trained it using MSE loss, evaluated it with PSNR and SSIM, and saved the final `model.pth` file in the required format.

The final model is lightweight enough for the lab requirement and achieved a validation PSNR of `26.63 dB` and SSIM of `0.7020` after 4 epochs of training.
