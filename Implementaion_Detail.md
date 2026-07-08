
Here is a **presentation-ready** description of the architecture as implemented in your repo, with **Samson-sized numbers** where they are fixed by your data (`Y_clean.mat` / `E.mat`).

---

## 1. What the “input” really is (important for slides)

The **hyperspectral cube is not the direct input to the CNN**. Training uses:

| Item | Role | Typical shape on your Samson run |
|------|------|----------------------------------|
| **`net_input1`** | Random **spatial noise** fed to the network (`INPUT = 'noise'`) | `(1, rmax, nr1, nc1)` = **`(1, 3, 95, 95)`** |
| **`img_noisy_np`** | Noisy observation (all **spectral** bands) | **`(p1, nr1, nc1)` = `(156, 95, 95)`** |
| **`E_np1`** | Estimated endmember matrix from preprocessing | **`(p1, rmax)` = `(156, 3)`** |

So:

- **CNN input channels** = **`rmax`** (number of materials / endmembers), **not** `p1` bands.
- **CNN output** = **`rmax` abundance maps** (same **H×W** as the scene).
- The **physical forward model** in the loss is **linear mixing**:  
  \(\mathbf{Y} \approx \mathbf{E}\,\mathbf{A}\) with **`out_HR`** reshaped to **`(1, p1, nr1, nc1)`**.

Spectral dimension **`p1 = 156`**, spatial grid **`95×95`**, **`rmax = 3`** come from loading your `.mat` data (this matches a forward pass on your machine).

---

## 2. High-level diagram (whole system)

```mermaid
flowchart LR
  subgraph dip["Deep image prior (CNN UnmixArch)"]
    Z["Noise z: 1×rmax×H×W"]
    CNN["U-net–style block (1 scale)"]
    A["Abundances Â: 1×rmax×H×W"]
    Z --> CNN --> A
  end
  E["Endmembers E: p1×rmax"]
  Yhat["Reconstructed cube Ŷ: 1×p1×H×W"]
  Y["Noisy Y: 1×p1×H×W"]
  A --> Yhat
  E --> Yhat
  Yhat --> L["Loss: MSE( Y , Ŷ )"]
  Y --> L
```

---

## 3. CNN hyperparameters (`UnDIP_Samson.py` → `UnmixArch`)

From your script:

```108:124:c:\Users\likhi\OneDrive\Documents\Namith\Additional_Project\UnDIP\UnDIP_Samson.py
        class CAE_AbEst(nn.Module):
            def __init__(self):
                super(CAE_AbEst, self).__init__()
                # encoding layers
                self.conv1 = nn.Sequential(
                     UnmixArch(
                            input_depth, rmax,
                            ...
                            num_channels_down = [ 256],
                            num_channels_up =   [ 256],
                            num_channels_skip =    [ 4],  
                            filter_size_up = 3,filter_size_down = 3,  filter_skip_size=1,
                            upsample_mode='bilinear', # downsample_mode='avg',
                            need1x1_up=True,
                            need_sigmoid=True, need_bias=True, pad=pad, act_fun='LeakyReLU').type(dtype)
```

| Hyperparameter | Value | Meaning |
|----------------|--------|---------|
| **`input_depth` / `num_input_channels`** | **`rmax` (3)** | Noise channels = number of endmembers |
| **`num_output_channels`** | **`rmax` (3)** | One map per endmember |
| **Scales (`len(num_channels_down)`)** | **1** | Single encoder–decoder stage (not a deep 5-level U-Net) |
| **`num_channels_down`** | **`[256]`** | Bottleneck width on down path |
| **`num_channels_up`** | **`[256]`** | Same width on up path |
| **`num_channels_skip`** | **`[4]`** | Skip-connection width |
| **`filter_size_down` / `filter_size_up`** | **3** | 3×3 convolutions |
| **`filter_skip_size`** | **1** | 1×1 on skip branch |
| **`pad`** | **`'reflection'`** | Reflection padding before convs (see `common.conv`) |
| **`downsample_mode`** | **`'stride'`** (default) | Downsample via **stride-2 conv**, not avg pool |
| **`upsample_mode`** | **`'bilinear'`** | `nn.Upsample(scale_factor=2, mode='bilinear')` |
| **`need1x1_up`** | **`True`** | Extra **1×1 conv + BN + activation** after fusion |
| **`act_fun`** | **`'LeakyReLU'`** | `LeakyReLU(0.1, inplace=True)` |
| **Normalization** | **BatchNorm2d** after each conv block (`bn` in `UnmixArch`) |
| **Output head** | **`nn.Softmax()`** | Intended as **simplex** abundances (sum-to-one); see note below |

**Parameter count (your build):** **1,265,699** trainable parameters (matches your run).

**Stride / padding (implementation detail):** In `common.conv`, for `pad='reflection'` and `kernel_size=3`, padding is **`ReflectionPad2d(1)`**, then **`Conv2d(..., padding=0)`**. Down path uses **`stride=2`** on the first 3×3 conv; the skip path uses **`stride=1`**, 1×1 kernels.

---

## 4. Layer-by-layer dataflow (tensor shapes, your Samson case)

Below, **`H = W = 95`**, **`rmax = 3`**. This was checked with a real forward pass on your data dimensions.

| Step | Block | Main ops | Output shape **(N,C,H,W)** |
|------|--------|----------|------------------------------|
| 0 | **Network input** | Random noise `z` | **`(1, 3, 95, 95)`** |
| 1 | **Skip branch** | 1×1 conv `3→4`, BN, LeakyReLU | **`(1, 4, 95, 95)`** |
| 2 | **Down branch (encode)** | Reflect pad → 3×3 **stride 2** `3→256` | **`(1, 256, 48, 48)`** |
| 3 | | 3×3 stride 1 `256→256` | **`(1, 256, 48, 48)`** |
| 4 | | **Upsample ×2** (bilinear) | **`(1, 256, 96, 96)`** |
| 5 | **Concat + align** | Concat skip + deep along **channels**; **crop** to common spatial size | **`(1, 260, 95, 95)`** (4+256) |
| 6 | **Decode / refine** | 3×3 `260→256`, BN, LeakyReLU | **`(1, 256, 95, 95)`** |
| 7 | | 1×1 `256→256`, BN, LeakyReLU | **`(1, 256, 95, 95)`** |
| 8 | **Head** | 1×1 `256→3` | **`(1, 3, 95, 95)`** |
| 9 | **Softmax** | `nn.Softmax()` | **`(1, 3, 95, 95)`** |

So: **one** spatial halving (**95 → 48**) and **one** doubling (**48 → 96**), then **crop** to **95** so skip and deep align.

---

## 5. Output of the CNN vs output of the full algorithm

| Output | Meaning | Shape |
|--------|---------|--------|
| **`out_LR`** (after `net1`) | **Estimated abundances** \(\hat{\mathbf{A}}\) (after softmax in the net) | **`(1, rmax, H, W)`** → **`(1, 3, 95, 95)`** |
| **`out_HR`** | **Reconstructed hyperspectral cube** \(\hat{\mathbf{Y}} = \mathbf{E}\hat{\mathbf{A}}\) | **`(1, p1, H, W)`** → **`(1, 156, 95, 95)`** |

The **loss** compares **`out_HR`** to **`img_noisy_torch`** (same shape as ground-truth cube layout): MSE in `closure1`.

---

## 6. Training loop (for “DL parameters” on slides)

| Setting | Value |
|---------|--------|
| Optimizer | **Adam** (`OPTIMIZER1`) |
| Learning rate | **`LR1 = 0.001`** |
| Iterations per run | **`num_iter1 = 3000`** |
| EMA of network output | **`exp_weight = 0.99`** (running average `out_avg`, `out_HR_avg`) |
| What is optimized | **Network weights only** (`OPT_OVER = 'net'`) — not the noise input in default config |

---

## 7. Note for your presentation (Softmax)

The code uses **`nn.Softmax()`** with **no `dim`**. PyTorch warns that the **default dimension may be wrong** for “per-pixel abundances”; conceptually you want **softmax over the **`rmax`** channels** (typically **`dim=1`**). The **idea** on the slide is still: **nonnegative, sum-to-one abundances per pixel**.

---

## 8. One-slide “summary table”

- **Task:** Map **random 3-channel noise** → **3 abundance maps** at **95×95**, then combine with **`E`** (**156×3**) to explain the **156-band** cube.  
- **Depth:** **1 U-Net scale**; **widest** hidden width **256**; **skip** width **4**.  
- **Geometry:** **Stride-2** down, **bilinear ×2** up, **concat + crop** to **95×95**.  
- **Size:** **~1.27M** parameters.

If you want, I can turn this into a **single PowerPoint outline** (title + bullets per slide) or a **one-page PDF-style** block with your exact figure placeholders.