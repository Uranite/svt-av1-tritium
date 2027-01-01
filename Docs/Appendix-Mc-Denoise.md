# Motion-Compensated Denoiser (`--mc-denoise-chain`)

`--mc-denoise` is designed to replicate `mc_degrain` from `vs-jetpack`. By default, it uses MVUtensils for motion estimation and temporal degraining with a `dfttest2` spatial prefilter.

`--mc-denoise-chain` accepts a semicolon-separated stage-chain specification for `--mc-denoise`. When set, it overrides the flat `--mc-denoise-tr`, `--mc-denoise-thsad`, `--mc-denoise-blksize`, `--mc-denoise-prefilter`, and `--mc-denoise-limit` options.

## How It Works

`mc-denoise` runs at the entry of SVT-AV1's **Picture Analysis (PA)** stage, before downsampling, picture statistics, `--scd`, and encoding.

```mermaid
flowchart TD
    IN["Input Frame i (PA Entry)"] --> FGS{"--film-grain != 0?"}
    FGS -- Yes --> SNAP["Snapshot Pre-Denoise Pixels (for Film Grain)"]
    SNAP --> RING
    FGS -- No --> RING["Copy to Pooled Ring Buffer & Order by Watermark"]

    RING --> HOLD["Hold Frame i Until i + tr Arrives (or EOS)"]
    RING --> PRE["pre= Spatial Prefilter (Optional, Cached)"]

    PRE --> SRCH["search= Prefilter (e.g. dfttest / fullrange)"]
    SRCH --> MEPEL["Search Super Pyramid (pel 1/2/4, rfilter)"]

    PRE --> COMP["comp= Prefilter (e.g. cas, Optional)"]
    COMP --> COMPPEL["Comp Super Pyramid (Shared if Identical)"]

    HOLD --> ME["Hierarchical ME (analyse) + Optional recalc (up to 4x)"]
    MEPEL --> ME

    ME --> SCD{"Scene-Change Check (thscd1 / thscd2)"}
    COMPPEL --> DEG["SAD-Weighted Temporal Degrain + Overlap Blend + Limit"]
    SCD -- Usable Refs --> DEG
    SCD -- Scene Cut --> SKIP["Drop Cut Reference"]
    SKIP --> DEG

    DEG --> WB["Write Back to Base Picture (+ Paired Overlay)"]
    WB --> PA["Picture Analysis Stats -> Picture Decision -> AV1 Encode"]
```

1. **Pre-denoise snapshot (`--film-grain -1` or `--film-grain x > 0`):** If film grain synthesis is enabled, the raw frame is snapshotted before denoising so grain parameters are estimated from the original noise while the encoder compresses the denoised frame.
2. **Deterministic sliding window:** Because PA is multithreaded, frames can arrive out of order. `mc-denoise` copies each frame into a 64B-aligned pooled ring buffer and advances a contiguous arrival watermark in picture order. Frame `i` is held until its full `[i - tr, i + tr]` window has arrived (or EOS flushes remaining frames), guaranteeing bit-exact output regardless of thread scheduling. (`LOW_DELAY` and `--avif 1` disable holding.)
3. **Per-frame cached stage DAG:** Each frame is reused as a reference by up to `2 * tr` neighbors. Its spatial prefilters (`pre=`, `search=`, `comp=`) and subpixel super pyramids are tracked as a per-frame dependency graph (`UNBUILT -> BUILDING -> READY`) and computed at most once—either eagerly in the background on the internal work-stealing thread pool (`McdPool`) or on demand. When `search=` and `comp=` share identical pixels and `super` settings, a single pyramid is shared.
4. **Motion estimation & refinement:** For every in-bounds neighbor `j` in `[i - tr, i + tr]` (`j != i`), `analyse` performs coarse-to-fine block matching (SAD or Hadamard SATD) on the search pyramids, followed by 0–4 `recalc` passes on finer block grids.
5. **Temporal degraining & write-back:** `degrain` discards references that trip `thscd1`/`thscd2` scene-change detection, computes SAD-weighted temporal averages from motion-compensated blocks in the compensation pyramids, blends overlapping blocks with raised-cosine windows, and optionally clamps pixel deltas (`limit`). The denoised pixels are written back in-place to the picture (and to its paired overlay picture when `--enable-overlays 1` is active) before continuing through PA and encoding.

## Syntax Overview

- **Stages** are separated by `;`.
- **Spatial filter branches** (`pre=`, `search=`, `comp=`) accept up to 3 filters chained with `+` (`none`/`off` clears a branch):
  - `pre=` runs before both branches.
  - `search=` filters the clip used for motion estimation.
  - `comp=` filters the motion-compensation reference clip.
- **Per-plane parameters** accept 1–3 `/`-separated values (`Y`, `Y/UV`, or `Y/U/V`).
- **`planes`** accepts `y`, `u`, `v`, `uv`, or `yuv`/`all`.

## Spatial Filters

### `dfttest` (aliases: `dfttest2`, `dft`)
| Parameter | Range / Values | Default | Description |
| --- | --- | --- | --- |
| `ftype` | `0–4` | `0` | Filter mode (0: Wiener, 1: hard threshold, 2: constant multiplier `sigma`, 3: power-band multiplier `sigma`/`sigma2`, 4: smooth bandpass multiplier) |
| `sigma` | `≥ 0` | `8.0` | Noise variance threshold |
| `sigma2` | `≥ 0` | `8.0` | Secondary noise variance threshold |
| `pmin` | `≥ 0` | `0.0` | Minimum power spectrum clamp |
| `pmax` | `≥ 0` | `500.0` | Maximum power spectrum clamp |
| `sbsize` | `2–64` | `16` | Spatial block size |
| `sosize` | `0` to `sbsize-1` | `12` | Spatial block overlap (when `> sbsize/2`, `sbsize % (sbsize - sosize)` must be `0`) |
| `swin` | `0–11` | `0` | Spatial window type |
| `sbeta` | `> 0` | `2.5` | Kaiser/Tukey window beta |
| `zmean` | bool | `1` | Subtract block mean before DFT |
| `f0beta` | `> 0` | `1.0` | Wiener exponent for `ftype=0` |
| `slocation` (`sstring`) | `f0:v0\|f1:v1...` | unset | Piecewise-linear frequency:sigma curve (`f` in `[0, 1]`, 2–16 points) |
| `planes` | plane mask | `yuv` | Planes to filter |
| `mask` | bool | `0` | Luma-adaptive mask merge |

### `tbilateral` (alias: `tbil`)
| Parameter | Range / Values | Default | Description |
| --- | --- | --- | --- |
| `diameter` (`d`), `diameterL`, `diameterC` | odd `3–31` | `5` | Kernel diameter (per-plane or luma/chroma) |
| `sdev`, `sdevL`, `sdevC` | `> 0` | `1.4` | Spatial standard deviation |
| `idev`, `idevL`, `idevC` | `> 0` | `7.0` | Intensity standard deviation |
| `cs`, `csL`, `csC` | `≥ 0` | `1.0` | Center-pixel weight scale |
| `d2` | bool | `0` | Use 2nd-derivative weighting |
| `kernS`, `kernI` | `0–9` | `2` | Spatial and intensity kernel functions |
| `restype` | `0–3` | `0` | Estimator (0: mean, 1: median, 2: center-weighted median, 3: MLR) |
| `planes` | plane mask | `yuv` | Planes to filter |

### `cas`
| Parameter | Range / Values | Default | Description |
| --- | --- | --- | --- |
| `sharpness` (`s`, or 1st positional arg) | `0.0–1.0` | `0.5` | Contrast-adaptive sharpening strength |
| `planes` | plane mask | `y` | Planes to filter |

### `fullrange` (alias: `prefilter_to_full_range`)
| Parameter | Range / Values | Default | Description |
| --- | --- | --- | --- |
| `slope` (1st positional arg) | `0` to `(1+2*smooth)/smooth` | `2.0` | Dark-range slope |
| `smooth` (2nd positional arg) | `> 0` | `0.0625` | Curve smoothing |

## Motion & Degrain Stages

### `super` / `super_comp` (alias: `supersharp`)
`super` configures both the search and compensation super clips unless `super_comp` is also specified.

| Parameter | Range / Values | Default | Description |
| --- | --- | --- | --- |
| `pel` | `1, 2, 4` | `2` | Subpixel precision |
| `pad`, `hpad`, `vpad` | `> 0` | `16` | Horizontal/vertical border padding (`pad` sets both; must align with chroma subsampling) |
| `onelevel` / `levels` | bool / `≥ 0` | `0` | Build only the finest level (`onelevel=1` / `levels=1`) or full pyramid (`levels=0`) |
| `sharp` | `0–2` | `2` | Subpel interpolation (0: bilinear, 1: bicubic, 2: Wiener) |
| `rfilter` | `0–2` | `1` | Pyramid downscale filter (0: simple 2×2 box, 1: bilinear, 2: cubic) |
| `chroma` | bool | `1` | Build chroma planes in super clip |

### `analyse` (alias: `analyze`)
| Parameter | Range / Values | Default | Description |
| --- | --- | --- | --- |
| `blksize` (`blk`), `blksizev` | valid block pairs | `16×16` | `4×4, 8×4, 8×8, 16×2, 16×8, 16×16, 32×16, 32×32, 64×32, 64×64, 128×64, 128×128` (`16×2` disallows `satd`/`dct`) |
| `overlap` (`ov`), `overlapv` | `0` to `blksize/2` | `blksize/2` | Block overlap (must align with chroma subsampling) |
| `levels` | int | `0` | Hierarchical ME levels (`0` = auto) |
| `search` | `0–5` | `2` | Search algorithm (0: logarithmic, 1: exhaustive, 2: hex2, 3: UMH, 4: horizontal, 5: vertical) |
| `searchparam` (`sp`) | `≥ 1` | `2` | Search radius / iterations |
| `pelsearch` | `≥ 0` | `0` | Subpel search range |
| `mvlambda` (`lambda`) | `≥ 0` | `1000` | MV coherence penalty |
| `chroma` | bool | `1` | Include chroma in SAD |
| `lsad` | `≥ 0` | `400` | SAD threshold for `mvlambda` |
| `plevel` | `0–2` | `1` | `mvlambda` level scaling |
| `globalmv` (`global`) | bool | `1` | Global motion predictor |
| `pnew` | `0–256` | `25` | Penalty for new MV candidates |
| `pzero` | `0–256` | `pnew` | Penalty for zero MV candidate |
| `pglobal` | `0–256` | `0` | Penalty for global MV candidate |
| `badsad` | `≥ 0` | `10000` | Bad-block re-search SAD threshold |
| `badrange` | int | `24` | Bad-block re-search range |
| `meander` | bool | `1` | Alternating scan direction |
| `trymany` | `0–2` | `0` | Test multiple predictors |
| `satd` / `dct` | bool / `0–10` | `0` | Use Hadamard SATD cost (nonzero `dct` enables `satd`) |
| `truemotion` (`tm`) | bool | — | Preset bundle for `mvlambda`, `lsad`, `plevel`, `pnew`, `pzero`, and `globalmv` |

### `recalc` (alias: `recalculate`; repeatable, up to 4 passes; `recalc(none)`/`recalc(off)` disables)
| Parameter | Range / Values | Default | Description |
| --- | --- | --- | --- |
| `blksize` (`blk`), `blksizev` | valid block pairs (`≤ prev`) | `prev/2` | Same valid pairs as `analyse`; cannot exceed previous stage |
| `overlap` (`ov`), `overlapv` | `0` to `blksize/2` | `blksize/2` | Block overlap (must align with chroma subsampling) |
| `thsad` | `≥ 0` | `200` | SAD threshold above which blocks are recalculated |
| `smooth` | bool | `1` | Interpolate coarse vectors onto finer grid |
| `search` | `0–5` | `2` | Search algorithm |
| `searchparam` (`sp`) | `≥ 1` | `2` | Search radius / iterations |
| `mvlambda` (`lambda`) | `≥ 0` | `1000` | MV coherence penalty |
| `chroma` | bool | `1` | Include chroma in SAD |
| `pnew` | `0–256` | `25` | Penalty for new MV candidates |
| `meander` | bool | `1` | Alternating scan direction |
| `satd` / `dct` | bool / `0–10` | `0` | Use Hadamard SATD cost (nonzero `dct` enables `satd`) |
| `truemotion` (`tm`) | bool | — | Preset bundle for `mvlambda` and `pnew` |

### `degrain`
| Parameter | Range / Values | Default | Description |
| --- | --- | --- | --- |
| `tr` (`radius`) | `1–25` | `1` | Temporal radius |
| `thsad`, `thsadc`, `thsad2` | `≥ 0` | `400` | SAD soft thresholds (luma/chroma and farthest-frame taper) |
| `planes` / `plane` | plane mask / MVTools int | `yuv` | Planes to degrain |
| `limit`, `limitc` | `> 0` | unlimited | Max absolute pixel delta on 8-bit scale (values `> 255` disable clamping) |
| `thscd1` | `0–16320` | `400` | Scene-change block SAD threshold |
| `thscd2` | `0.0–100.0` | `51.0` | Scene-change changed-block percentage |

## Examples

Default `--mc-denoise 1` (equivalent stage chain, useful as a starting template):

```
--mc-denoise 1 --mc-denoise-chain "search=dfttest(slocation=0.0:4.0|0.2:9.0|1.0:15.0,mask=1);super(hpad=16,vpad=16,pel=2,rfilter=1,sharp=2);analyse(blksize=16,overlap=8,search=2,searchparam=2,satd=1,mvlambda=100);recalc(blksize=8,overlap=4,thsad=200,search=2,searchparam=2,satd=1,mvlambda=100);degrain(tr=1,thsad=400,thscd1=400,thscd2=51)"
```

Custom multi-pass TBilateral + CAS chain:

```
--mc-denoise 1 --mc-denoise-chain "pre=tbilateral(diameter=11,sdev=1.0,idev=50.0,cs=3.0,restype=2,d2=1);comp=cas(sharpness=0.2);super(hpad=16,vpad=16,pel=4,rfilter=2,sharp=2);analyse(blksize=64,overlap=32,search=3,searchparam=4,truemotion=1);recalc(blksize=32,overlap=16,search=3,searchparam=4,dct=10);recalc(blksize=16,overlap=8,search=3,searchparam=4,dct=10);recalc(blksize=8,overlap=4,search=3,searchparam=4,dct=10);recalc(blksize=4,overlap=2,search=3,searchparam=4,dct=10);degrain(tr=3,thsad=80,thscd1=400)"
```
