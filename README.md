> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# pace-gpu

Standalone C++/CUDA **Coupled Atmosphere–Ocean System (CAOS)** hyperspectral radiative transfer and optimal-estimation retrieval engine for **NASA PACE OCI** (`346–2258 nm`, 184 bands), with a zero-dependency interactive browser explorer (`web/`).

On a single consumer **NVIDIA RTX 2070 (8 GB)**, `pace-swath-gpu` retrieves **1.67 million** full-resolution ocean pixels across two real PACE OCI granules in **38.5 s GPU** (**43,393 px/s**, `0.023 ms/px`), or **1.27 million** standalone Level-1B ocean pixels (zero NASA L2 inputs) in **42.5 s wall-clock** (`10.6 s` 8-thread HDF5 chunk decode + `30.6 s` GPU).

![US East Coast Gulf Stream full-resolution validation across 1.02M ocean pixels](assets/pace_atlantic_gulfstream_validation.png)

## Physics & Architecture

Traditional operational ocean-color pipelines decouple atmospheric correction from ocean optics (estimating aerosols from NIR/SWIR bands and subtracting them before inverting `Rrs`). In turbid or productive coastal waters, NIR water-leaving radiance and absorbing aerosols can cause decoupled atmospheric correction to produce unphysical negative UV/blue reflectances (`Rrs(351–380 nm) < 0`).

`pace-gpu` jointly retrieves a 12-parameter coupled atmosphere–ocean state (`C_pico`, `C_micro`, `adg_442`, `bbp_442`, `eta_bbp`, `flh_683`, 3 Bohren–Huffman Mie aerosol modes, Cox–Munk glint, `O3`, `H2O`) simultaneously across 83 UV–VIS–NIR–SWIR channels via warp-per-pixel (32-lane) Levenberg–Marquardt Optimal Estimation, then analytically inverts all **172 hyperspectral `Rrs(λ)` bands (`346–719 nm`)**:

- **Vector Rayleigh + Fresnel Ocean (`build_pace_bundle.py`, `cuda/caos_rt.cuh`):** Exact 10-stream 3-Stokes `[I, Q, U]` Adding–Doubling Fourier LUT (`m = 0, 1, 2`) over a specular Fresnel water surface (`n_w = 1.334`), verified to machine precision (`2.43e-17`) against pure-Rayleigh scalar parity and 3D dipole scattering.
- **2-Layer Coupled Aerosol–Rayleigh RT:** 10-stream Wiscombe Delta-M Adding–Doubling with free-troposphere Rayleigh above a Marine Boundary Layer aerosol+Rayleigh slab (`f_top = 0.85` maritime fine/coarse, `0.70` absorbing fine) combined at runtime with exact untruncated Bohren–Huffman Mie single scattering and Cox–Munk facet-tilt glint bounds.
- **Underwater Bio-Optical Model:** Pure seawater (`aw`, `bbw`), 2-component hyperspectral phytoplankton absorption (`a_pico`, `a_micro`), exponential CDOM/detritus absorption, power-law particulate backscattering, and a `683 nm` chlorophyll-a solar-induced fluorescence Gaussian.
- **Direct Multi-Threaded HDF5 Chunk I/O (`cuda/pace_hdf5.hpp`):** Direct `H5Dread_chunk` + 8-thread `zlib` inflate + 4-byte HDF5 unshuffle on PACE OCI L1B (`rhot_blue`, `rhot_red`, `rhot_SWIR`) with pure-L1B SWIR/cirrus ocean screening (`95.2%–96.8%` recall vs. NASA L2 without reading any L2 file).
- **Memory safety:** Verified with `compute-sanitizer --tool memcheck --launch-timeout 60` (`0 errors`).

## Full-Resolution Validation (1.67M Real Ocean Pixels)

### 1. Swath-Scale Validation vs. NASA PACE OCI V3.2 Level-2 (`--stride 1`, RTX 2070)

| Granule | Pixels | GPU Time | Throughput | `log10(Chl)` `r` / RMSE | `Rrs(442)` `r` / RMSE | `Rrs(555)` `r` / RMSE | `AOT(865)` `r` / bias | `adg(442)` `r_log` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Atlantic / Gulf Stream** (`2025-06-25`) | 1,021,550 | 23.8 s | 42,996 px/s | **0.9854** / 0.164 dex | **0.9331** / 0.00179 sr⁻¹ | **0.9396** / 0.00052 sr⁻¹ | **0.7609** / +0.011 | **0.9306** |
| **California Upwelling** (`2025-06-16`) | 649,961 | 14.8 s | 44,042 px/s | **0.9708** / 0.158 dex | **0.9230** / 0.00140 sr⁻¹ | **0.9055** / 0.00041 sr⁻¹ | **0.7322** / +0.046 | **0.8511** |
| **Atlantic Standalone L1B** (no L2 input) | 1,271,155 | 30.6 s | 41,495 px/s | — (`42.5 s` wall) | — | — | — | — |

In productive coastal waters (`Chl ≥ 1.0 mg m⁻³`, `N = 82,756` pixels across both scenes), official NASA `L2_AOP` produces negative `Rrs(351 nm)` on **23.4%** (Atlantic) and **42.1%** (California) of pixels (`18.4%` / `17.2%` at `380 nm`). `pace-gpu`'s coupled bio-optical model enforces physical positivity (`0.0%` negative; direct inverted `Rrs_ret(351 nm)` negative on `0.1%` Atlantic / `4.4%` California).

### 2. Independent Ground-Truth Validation vs. Sea-Level AERONET-OC v3 Buoys

![172-band hyperspectral AERONET-OC buoy validation and California upwelling](assets/pace_hyperspectral_and_aeronet.png)

| AERONET-OC Site (Overpass ±2.5 h) | Buoy Obs | Matchup Radius | `Rrs` RMSE (`pace-gpu` ret / mod) | `Rrs` RMSE (NASA `L2_AOP`) | `Rrs` `r` (`pace-gpu` / L2) | `AOT(865)` (Buoy / `pace-gpu` / L2) |
|---|---:|---:|---:|---:|---:|---:|
| **USC_SEAPRISM** (S. California, `2025-06-16`) | 14 | 12 km (`N=157`, min 0.5 km) | **0.00038 / 0.00033 sr⁻¹** | 0.00046 sr⁻¹ | **0.9915** / 0.9980 | **0.0703** / **0.0745** / 0.0556 |
| **LISCO** (Long Island Sound, `2025-06-25`) | 16 | 35 km (`N=17`, min 30.5 km*) | **0.00111 / 0.00100 sr⁻¹** | 0.00181 sr⁻¹ | **0.9301** / 0.9782 | **0.0713** / 0.1000 / 0.0953 |

*\*Scattered clouds masked the pixel directly over the LISCO platform on June 25; the 17 closest cloud-free Long Island Sound pixels (30.5–35 km east) are compared against both `pace-gpu` and NASA `L2_AOP`.*

## Interactive Browser Explorer (`web/`)

A self-contained, zero-dependency HTML5 Canvas explorer (`web/index.html`) is included using compact binary tiles (`web/data/`) generated directly from our real GPU retrievals:

- Interactive split-screen wipe slider comparing Rayleigh-corrected True Color, `pace-gpu` Chlorophyll-a, NASA L2 Chlorophyll-a, CDOM `adg(442)`, Backscatter `bbp(442)`, `683 nm` Fluorescence, and Aerosol AOD across both Atlantic and California granules.
- Live hover/click hyperspectral `Rrs(λ)` rainbow inspector (`350–715 nm`) plus curated full-172-band landmark & AERONET-OC buoy comparisons.

Run locally with any static file server (or deploy `web/` directly to GitHub Pages / Cloudflare Pages):

```bash
python3 -m http.server 8080 --directory web
# Open http://localhost:8080
```

## Quick Start (Build & Run)

### 1. Build the C++/CUDA binary and static physics bundle

Requires CUDA Toolkit (`nvcc`), `libhdf5`, `zlib`, and Python 3 (`numpy`, `scipy`, `matplotlib`).

```bash
make
```

### 2. Download real NASA PACE OCI granules & AERONET-OC buoy data

Set a NASA Earthdata Login bearer token in `~/.earthdata_token` (`chmod 600`), then fetch the two validation granules (L1B + paired L2_AOP/BGC/IOP):

```bash
python3 fetch_pace.py
python3 build_pace_bundle.py
```

### 3. Run full-resolution GPU retrievals

```bash
# Standalone Level-1B mode (zero L2 inputs, ~42 s wall-clock for 1.27M ocean pixels)
./bin/pace-swath-gpu \
  --l1b data/granules/PACE_OCI.20250625T162519.L1B.V3.nc \
  --standalone-l1b --stride 1 \
  --out out/pace_atlantic_standalone.paceout

# Paired validation mode (Atlantic 1.02M pixels)
./bin/pace-swath-gpu \
  --l1b data/granules/PACE_OCI.20250625T162519.L1B.V3.nc \
  --l2-aop data/granules/PACE_OCI.20250625T162519.L2.OC_AOP.V3_2.nc \
  --l2-bgc data/granules/PACE_OCI.20250625T162519.L2.OC_BGC.V3_2.nc \
  --l2-iop data/granules/PACE_OCI.20250625T162519.L2.OC_IOP.V3_2.nc \
  --stride 1 --out out/pace_atlantic_20250625.paceout

# Paired validation mode (California 650k pixels)
./bin/pace-swath-gpu \
  --l1b data/granules/PACE_OCI.20250616T205822.L1B.V3.nc \
  --l2-aop data/granules/PACE_OCI.20250616T205822.L2.OC_AOP.V3_2.nc \
  --l2-bgc data/granules/PACE_OCI.20250616T205822.L2.OC_BGC.V3_2.nc \
  --l2-iop data/granules/PACE_OCI.20250616T205822.L2.OC_IOP.V3_2.nc \
  --stride 1 --out out/pace_california_20250616.paceout

# Recompute validation metrics, figures, and web tiles
python3 validate_pace.py
python3 build_web_data.py
```

## Known Limitations & Scope

- **Two-granule / two-buoy validation scope:** Quantitative validation currently spans two June 2025 granules (US East Coast and California Upwelling, 1.67M pixels) and two AERONET-OC sites (`USC_SEAPRISM` and `LISCO`). Multi-season global validation across high-latitude solar zenith angles, Saharan dust plumes, and Case-2 river plumes remains future work.
- **Residual blue/UV `Rrs` offset and `AOT(865)` bias:** Relative to NASA `L2_AOP`, `pace-gpu` exhibits a small negative mean `Rrs` bias in the UV/blue (`-0.0009` to `-0.0017 sr⁻¹` at `351–442 nm`) and a positive `AOT(865)` offset (`+0.011` Atlantic, `+0.046` California), driven by the 3-mode aerosol basis, climatological ozone/NO₂ priors without ancillary MERRA-2 surface pressure/humidity, and residual O₂-B (`687 nm`) / H₂O (`700 nm`) gas-transmittance approximations outside the OE fit windows.
- **Scalar aerosol multiple scattering & Case-1/2 bio-optics:** While Rayleigh scattering uses exact 3-Stokes `[I, Q, U]` polarization, the coupled aerosol multiple-scattering shift `dR_ms` uses scalar 10-stream Delta-M Adding–Doubling, and underwater optics assume vertically homogeneous waters with a 2-component phytoplankton absorption basis (`a_pico`, `a_micro`). At very low chlorophyll (`Chl < 0.08 mg m⁻³`), phytoplankton size partitioning (`f_micro`) is weakly constrained because pure seawater dominates total absorption.
- **No vicarious or post-hoc empirical tuning beyond NASA OCI `vcal_gain`:** All retrievals are direct coupled radiative-transfer outputs using NASA's published `vcal_gain` without empirical bias correction.

## License

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for NASA PACE OCI, AERONET-OC, and algorithm attributions.
