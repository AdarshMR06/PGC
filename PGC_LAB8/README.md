# Experiment 8: Mixed Precision Model Training using FP32 and AMP

**Course:** Parallel and GPU Computing Laboratory

## 1. Objective
To train the same CNN on CIFAR-10 in FP32 and with Automatic Mixed Precision (AMP), and compare training time, test accuracy and peak GPU memory across batch sizes.

## 2. Problem Statement
FP32 stores and computes values using 32 bits, which costs memory and compute time. Determine whether running suitable operations in 16-bit (FP16) speeds up training and reduces GPU memory without an unacceptable loss of accuracy.

## 3. Hardware and Software Requirements

| Item | Configuration used |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU memory | 16 GB (15.9 GB reported by PyTorch) |
| CUDA available | Yes |
| Compute capability | 12.0 |
| NVIDIA driver | 610.88 |
| OS / shell | Windows, PowerShell |
| Python | 3.12.10 |
| PyTorch | 2.14.1+cu130 |
| torchvision | 0.29.2+cpu (dataset loading only) |
| Other | NumPy, Matplotlib |

The scripts require a CUDA GPU. An internet connection is needed for the first dataset download.

## 4. Dataset
CIFAR-10: 32×32 RGB images in 10 classes, with **50,000 training** and **10,000 testing** samples. Pixels are scaled to [0, 1] and normalised per channel using the training-set mean and standard deviation. The whole dataset is moved to GPU memory before training. No data augmentation is used.

## 5. CNN Architecture

| Stage | Layers | Output |
|---|---|---|
| Input | RGB image | 3×32×32 |
| Block 1 | Conv 3×3, BatchNorm, ReLU | 64×32×32 |
| Block 2 | Conv 3×3, BatchNorm, ReLU, MaxPool | 128×16×16 |
| Block 3 | Conv 3×3, BatchNorm, ReLU, MaxPool | 256×8×8 |
| Block 4 | Conv 3×3, BatchNorm, ReLU | 256×8×8 |
| Pooling | Global average pool, Flatten | 256 |
| Classifier | Linear | 10 |

Loss: cross-entropy. Optimiser: Adam (learning rate 0.001). Epochs: 5. Seed: 0.

## 6. FP32 Training
Weights, activations and gradients use 32-bit floating point (1 sign, 8 exponent, 23 fraction bits). It offers good range and precision and serves as the baseline.

## 7. Automatic Mixed Precision (AMP)
AMP runs operations that tolerate lower precision (such as convolutions and matrix multiplications) in FP16 (1 sign, 5 exponent, 10 fraction bits), while keeping sensitive operations in FP32. Model weights remain in FP32. FP16 values are half the size and can use the GPU's Tensor Cores.

## 8. autocast and GradScaler
- **`torch.autocast`** selects the precision of each operation inside its context. It wraps the forward pass and loss.
- **`torch.amp.GradScaler`** prevents small FP16 gradients from underflowing to zero:
  1. `scaler.scale(loss).backward()` multiplies the loss by a scale factor before backpropagation.
  2. `scaler.step(optimizer)` unscales the gradients and skips the update if they contain Inf or NaN.
  3. `scaler.update()` adjusts the scale factor.

For FP32 runs both are disabled (`enabled=False`), so the same training loop is used for both modes.

## 9. Setup and Execution
Run all commands from inside this folder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

**Before re-running:** training scripts *append* to `results.csv`. Copy this folder first if you want to keep the submitted results. `step5_compare.py` also overwrites `comparison.png`.

| Order | Command | Purpose |
|---|---|---|
| 1 | `python step0_check.py` | Check PyTorch, CUDA and GPU |
| 2 | `python lab_common.py` | Download and load CIFAR-10 (shared code) |
| 3 | `python step2_fp32.py` | FP32 training, batch 128 |
| 4 | `python step3_see_autocast.py` | Show weight and output data types |
| 5 | `python step3_amp.py` | AMP training, batch 128 |
| 6 | `python step4_batch_sweep.py` | Both modes, batches 32 to 256 |
| 7 | `python step5_compare.py` | Print comparison and draw graph |

`step0_check.py` prints the "Tensor Cores" line as fixed text; it is not detected at run time.

## 10. Results

### 10.1 How the values are measured
- **Average epoch time:** mean of epochs 2–5 (epoch 1 is treated as warm-up). Evaluation is not timed.
- **Total time:** sum of the training time of all 5 epochs.
- **Accuracy:** test accuracy after epoch 5.
- **Peak memory:** peak allocated by PyTorch over training **and evaluation**, minus what was allocated before the model was created (so the dataset is excluded).

### 10.2 Initial comparison (batch size 128)

| Mode | Avg epoch (s) | Total (s) | Accuracy | Peak memory (MB) |
|---|---:|---:|---:|---:|
| FP32 | 5.86 | 31.34 | 60.58% | 4958 |
| AMP | 3.59 | 22.43 | 66.60% | 2159 |

AMP was 1.63× faster per epoch and 1.40× faster in total.

### 10.3 Batch-size sweep

| Batch | FP32 Time (s) | FP32 Accuracy | FP32 Memory (MB) | AMP Time (s) | AMP Accuracy | AMP Memory (MB) |
|---|---:|---:|---:|---:|---:|---:|
| 32 | 5.04 | 74.54% | 4955 * | 6.24 | 75.83% | 2094 |
| 64 | 5.41 | 67.56% | 1017 | 3.98 | 72.71% | 769 |
| 128 | 5.80 | 67.08% | 1018 | 3.61 | 65.65% | 769 |
| 256 | 6.00 | 62.34% | 1511 | 3.64 | 62.27% | 769 |

\* Measurement anomaly, reported as recorded (see 11.2).

`results.csv` holds all 10 runs: the 2 initial runs followed by the 8 sweep runs. `step5_compare.py` uses the latest row for each mode and batch size, so the table and graph show the sweep values.

## 11. Analysis

### 11.1 Speed-up and memory

| Batch | Speed-up (FP32 time / AMP time) | Memory saved | Accuracy difference (points) |
|---|---:|---:|---:|
| 32 | 0.81× (AMP slower) | 58% * | +1.29 |
| 64 | 1.36× | 24% | +5.15 |
| 128 | 1.61× | 24% | −1.43 |
| 256 | 1.65× | 49% | −0.07 |

AMP was faster from batch 64 upwards. At batch 32 it was slower; a likely reason is that per-step overhead (casting, loss scaling) outweighs the FP16 gain for small batches, but this was not profiled.

### 11.2 Memory anomaly and limitations
- FP32 at batch 32 recorded **4955 MB**, far above batch 64 (1017 MB). This needs further investigation and has not been corrected.
- The same FP32 batch-128 setup recorded 4958 MB in the initial run and 1018 MB in the sweep. AMP batch 128 recorded 2159 MB and 769 MB.
- The high values all come from the first run of a mode in a Python process. A possible cause is cuDNN auto-tuning (`cudnn.benchmark = True`) allocating extra workspace. This is a hypothesis and has not been tested.
- Evaluation uses batches of 1000 images inside the measured window, so it may set the peak for smaller training batches. The values should not be read as training-only memory.
- To investigate: run each configuration in a fresh process, repeat it, and record training and evaluation peaks separately.

### 11.3 Comparison graph
![Comparison graph](comparison.png)

The left panel shows average epoch time. FP32 time rises from 5.04 s to 6.00 s with batch size, while AMP falls from 6.24 s to about 3.6 s. The right panel shows peak memory. AMP is lower at every batch size, subject to the limitations in 11.2.

## 12. Observations and Conclusion
- AMP gave a speed-up of 1.36× to 1.65× for batch sizes 64 to 256, but not for batch 32.
- AMP recorded lower peak memory in every comparison.
- Final accuracy was similar or higher with AMP in most cases. With 5 epochs, one seed and large epoch-to-epoch swings, these differences do not show that AMP improves accuracy.
- Accuracy generally fell as batch size increased in this short run with a fixed learning rate.
- Both modes completed batch 256, the largest size tested. The hardware limit was not determined.

**Conclusion:** on this GPU and model, AMP reduced training time at moderate and large batch sizes with no consistent loss of accuracy. The memory results favour AMP, but the measurement method needs refinement before the exact savings can be relied on.

## 13. Screenshots

**Environment check**
![Environment check](screenshots/01_environment_check.png)

**Library check and dataset loading**
![Dataset loaded](screenshots/02_dataset_loaded.png)

**FP32 training**
![FP32 training](screenshots/03_fp32_training.png)

**AMP training**
![AMP training](screenshots/04_amp_training.png)

**Batch-size sweep** (three terminal captures joined top to bottom; some lines overlap)
![Batch sweep](screenshots/05_batch_sweep.png)

**Comparison script output** (terminal table and file listing; the graph itself is `comparison.png`)
![Comparison output](screenshots/06_comparison_graph.png)
