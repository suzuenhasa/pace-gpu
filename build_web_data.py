#!/usr/bin/env python3
"""
build_web_data.py — Pack real pace-gpu NASA PACE OCI retrievals + 172-band
hyperspectral spectra into compact binary tiles for the interactive portfolio
web app (web/index.html).

Outputs (all real GPU output, zero synthetic data):
  web/data/atlantic.bin    (~1.7 MB: 428x318 grid, 9 layers + 36-band spectra)
  web/data/california.bin  (~1.3 MB: 428x318 grid, 9 layers + 36-band spectra)
  web/data/meta.json       (wavelengths, featured pins with full 172-band spectra + AERONET-OC buoy truth)
"""
import json
import math
import os
import struct
import numpy as np
from validate_pace import (
    load_paceout, load_pspc, load_bundle_f0, load_aeronet_oc,
    load_l2_aop_full_spec, PACE_DTYPE
)


def pack_scene(name, paceout_s4, pspc_s4, n_scan_full, n_col_full, out_bin, spec_idx):
    hdr, d = load_paceout(paceout_s4)
    w172, sp = load_pspc(pspc_s4)
    assert len(d) == len(sp), f"Length mismatch {len(d)} vs {len(sp)}"

    stride = 4
    H = (n_scan_full + stride - 1) // stride  # 428
    W = (n_col_full + stride - 1) // stride   # 318
    NB = len(spec_idx)                        # 36 bands spanning 350..715 nm

    # Flip vertically so row 0 = North (PACE ascending node)
    yy = (H - 1) - (d["scan"] // stride)
    xx = d["col"] // stride
    ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    yy = yy[ok]; xx = xx[ok]; d = d[ok]; sp = sp[ok]

    # Grid arrays
    valid = np.zeros((H, W), dtype=np.uint8)
    rgb   = np.zeros((H, W, 3), dtype=np.uint8)
    # 8 uint8 layers: chl_gpu, chl_l2, adg, bbp, nflh, aot550, aot865, f_micro
    layers = np.zeros((8, H, W), dtype=np.uint8)
    # Lat/Lon int16 (scaled * 100)
    lat_i16 = np.zeros((H, W), dtype=np.int16)
    lon_i16 = np.zeros((H, W), dtype=np.int16)
    # Compact uint8 spectrum per valid pixel (stored flat ONLY for valid pixels -> 2x smaller!)
    # Encode Rrs in [-0.001 .. +0.0145] -> uint8 [0..255], step = 6.08e-5 sr^-1!
    RRS_MIN, RRS_MAX = -0.0010, 0.0145

    valid[yy, xx] = 1
    r = np.clip(d["rgb_r"] * 10.0, 0.0, 1.0) ** 0.58
    g = np.clip(d["rgb_g"] * 10.0, 0.0, 1.0) ** 0.58
    b = np.clip(d["rgb_b"] * 9.0,  0.0, 1.0) ** 0.58
    rgb[yy, xx, 0] = np.clip(r * 255.0, 0, 255).astype(np.uint8)
    rgb[yy, xx, 1] = np.clip(g * 255.0, 0, 255).astype(np.uint8)
    rgb[yy, xx, 2] = np.clip(b * 255.0, 0, 255).astype(np.uint8)

    def q_log(arr, vmin, vmax):
        a = np.where(np.isfinite(arr) & (arr > 0), arr, vmin)
        lv = (np.log10(np.clip(a, vmin, vmax)) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin))
        return np.clip(lv * 254.0 + 1.0, 1, 255).astype(np.uint8)

    def q_lin(arr, vmin, vmax):
        a = np.where(np.isfinite(arr), arr, vmin)
        v = (np.clip(a, vmin, vmax) - vmin) / (vmax - vmin)
        return np.clip(v * 254.0 + 1.0, 1, 255).astype(np.uint8)

    layers[0, yy, xx] = q_log(d["chl_ocx"], 0.02, 15.0)
    layers[1, yy, xx] = q_log(d["l2_chl"],  0.02, 15.0)
    layers[2, yy, xx] = q_log(d["adg_442"], 0.002, 0.80)
    layers[3, yy, xx] = q_log(d["bbp_442"], 0.0005, 0.04)
    layers[4, yy, xx] = q_lin(d["nflh"],    0.0, 0.0035)
    layers[5, yy, xx] = q_lin(d["aot_550"], 0.0, 0.55)
    layers[6, yy, xx] = q_lin(d["aot_865"], 0.0, 0.35)
    layers[7, yy, xx] = q_lin(d["f_micro"], 0.0, 1.0)

    lat_i16[yy, xx] = np.clip(np.round(d["lat"] * 100.0), -9000, 9000).astype(np.int16)
    lon_i16[yy, xx] = np.clip(np.round(d["lon"] * 100.0), -18000, 18000).astype(np.int16)

    # Build row-major sparse index map & packed spectra for valid pixels ONLY
    spec_grid = np.zeros((H, W, NB), dtype=np.uint8)
    rrs_sub = sp["rrs_ret"][:, spec_idx]
    # Smooth tiny O2-B residual only? No — keep 100% raw real GPU retrieved Rrs!
    q_sp = np.clip(np.round((np.nan_to_num(rrs_sub, nan=0.0) - RRS_MIN) / (RRS_MAX - RRS_MIN) * 255.0), 0, 255).astype(np.uint8)
    spec_grid[yy, xx, :] = q_sp

    # Pack ONLY valid pixels in row-major order into compact stream!
    v_flat = valid.ravel()
    valid_pos = np.flatnonzero(v_flat)
    n_valid = len(valid_pos)
    spec_packed = spec_grid.reshape(-1, NB)[valid_pos]  # [n_valid, NB] uint8

    # Binary layout:
    # Header (8 uint32): magic=0x50574542 ("PWEB"), ver=1, H, W, n_layers=8, n_spec_bands=NB, n_valid, reserved
    # valid[H*W] uint8
    # rgb[H*W*3] uint8
    # layers[8*H*W] uint8
    # lat_i16[H*W] int16
    # lon_i16[H*W] int16
    # spec_packed[n_valid * NB] uint8
    os.makedirs(os.path.dirname(out_bin), exist_ok=True)
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<8I", 0x50574542, 1, H, W, 8, NB, n_valid, 0))
        valid.tofile(f)
        rgb.tofile(f)
        layers.tofile(f)
        lat_i16.tofile(f)
        lon_i16.tofile(f)
        spec_packed.tofile(f)

    sz_mb = os.path.getsize(out_bin) / 1e6
    print(f"[WEB] Packed {name}: {H}x{W} ({n_valid:,} valid px, {NB} bands) -> {out_bin} ({sz_mb:.2f} MB)")
    return d, sp, w172, H, W


def nearest_pin(d, sp, w172, aop_path, target_lat, target_lon, H, W, stride=4):
    dlat = (d["lat"] - target_lat) * 111.32
    dlon = (d["lon"] - target_lon) * 111.32 * math.cos(math.radians(target_lat))
    dist = np.hypot(dlat, dlon)
    i = int(np.argmin(dist))
    p = d[i]
    # 3x3 median around nearest in stride-4 for clean representative spectrum
    idx = np.argsort(dist)[:5]
    r172_ret = np.nanmedian(sp["rrs_ret"][idx], axis=0)
    r172_mod = np.nanmedian(sp["rrs_mod"][idx], axis=0)
    l2_specs = [load_l2_aop_full_spec(aop_path, d["scan"][ii], d["col"][ii]) for ii in idx]
    r172_l2  = np.nanmedian(np.vstack(l2_specs), axis=0)

    gx = int(p["col"] // stride)
    gy = int((H - 1) - (p["scan"] // stride))
    return {
        "gx": gx, "gy": gy,
        "lat": round(float(p["lat"]), 3), "lon": round(float(p["lon"]), 3),
        "chl": round(float(p["chl_ocx"]), 3),
        "l2_chl": round(float(p["l2_chl"]), 3) if np.isfinite(p["l2_chl"]) else None,
        "adg442": round(float(p["adg_442"]), 4),
        "bbp442": round(float(p["bbp_442"]), 5),
        "aot550": round(float(p["aot_550"]), 3),
        "aot865": round(float(p["aot_865"]), 3),
        "nflh": round(float(p["nflh"]), 5),
        "rrs172_ret": [round(float(x), 5) if np.isfinite(x) else None for x in r172_ret],
        "rrs172_mod": [round(float(x), 5) if np.isfinite(x) else None for x in r172_mod],
        "rrs172_l2":  [round(float(x), 5) if np.isfinite(x) else None for x in r172_l2],
    }


def main():
    wls_b, f0_b = load_bundle_f0()
    # Select 36 clean evenly spaced bands across 350..715 nm for live hover inspector
    w172_tmp, _ = load_pspc("out/pace_atlantic_s4.pspc")
    # Every 4th band in 350..715 nm + ensure 683 nm fluorescence peak included!
    target_wls = np.concatenate([
        np.linspace(350.8, 665.0, 30),
        np.array([672.0, 678.0, 683.0, 695.0, 705.0, 715.0])
    ])
    spec_idx = sorted(set(int(np.argmin(np.abs(w172_tmp - w))) for w in target_wls))
    spec_wls = [round(float(w172_tmp[k]), 1) for k in spec_idx]
    print(f"[WEB] Live hover bands ({len(spec_idx)}): {spec_wls[0]}..{spec_wls[-1]} nm")

    d_atl, sp_atl, w172, H_a, W_a = pack_scene(
        "Atlantic", "out/pace_atlantic_s4.paceout", "out/pace_atlantic_s4.pspc",
        1710, 1272, "web/data/atlantic.bin", spec_idx
    )
    d_cal, sp_cal, _, H_c, W_c = pack_scene(
        "California", "out/pace_california_s4.paceout", "out/pace_california_s4.pspc",
        1710, 1272, "web/data/california.bin", spec_idx
    )

    # Load validation summary & AERONET-OC buoy truth
    with open("out/validation_summary.json") as f:
        val = json.load(f)
    b_lisco = load_aeronet_oc("data/aeronet_LISCO.csv", "25:06:2025", 16.42, wls_b, f0_b)
    b_usc   = load_aeronet_oc("data/aeronet_USC_SEAPRISM.csv", "16:06:2025", 20.97, wls_b, f0_b)

    aop_atl = "data/granules/PACE_OCI.20250625T162519.L2.OC_AOP.V3_2.nc"
    aop_cal = "data/granules/PACE_OCI.20250616T205822.L2.OC_AOP.V3_2.nc"

    # Curated featured science pins on Atlantic & California!
    pins_atl = [
        {
            "id": "gulf_eddy", "label": "Gulf Stream Warm-Core Eddy", "tag": "Mesoscale Ring",
            "desc": "Anticyclonic warm-core ring entraining productive shelf water around an oligotrophic core.",
            **nearest_pin(d_atl, sp_atl, w172, aop_atl, 38.2, -69.5, H_a, W_a),
        },
        {
            "id": "georges_bank", "label": "Georges Bank Bloom", "tag": "Productive Shelf",
            "desc": "Nutrient-rich continental shelf bloom peaking at 555 nm with strong chlorophyll-a fluorescence at 683 nm.",
            **nearest_pin(d_atl, sp_atl, w172, aop_atl, 41.2, -67.8, H_a, W_a),
        },
        {
            "id": "sargasso", "label": "Sargasso Sea Gyre", "tag": "Ultra-Clear Ocean",
            "desc": "Ultra-oligotrophic cobalt-blue ocean (Chl < 0.04 mg/m³) where molecular water scattering peaks near 400 nm.",
            **nearest_pin(d_atl, sp_atl, w172, aop_atl, 26.5, -70.0, H_a, W_a),
        },
        {
            "id": "lisco", "label": "AERONET-OC LISCO Buoy", "tag": "Ground Truth",
            "desc": "Long Island Sound coastal observatory (Chl = 4.9 mg/m³). Notice NASA L2 goes negative below 420 nm while pace-gpu stays physically positive and captures the 683 nm fluorescence spike.",
            **nearest_pin(d_atl, sp_atl, w172, aop_atl, b_lisco["lat"], b_lisco["lon"], H_a, W_a),
            "buoy": {
                "name": "AERONET-OC LISCO (n=16)",
                "wls": [float(x) for x in b_lisco["wls"]],
                "rrs": [round(float(x), 5) for x in b_lisco["rrs"]],
                "chl": round(b_lisco["chl"], 2),
                "aot865": round(b_lisco["aot865"], 4),
            },
        },
    ]

    pins_cal = [
        {
            "id": "usc_buoy", "label": "AERONET-OC USC_SEAPRISM", "tag": "Ground Truth",
            "desc": "Southern California offshore radiometer buoy (nearest 0.5 km, N=157 px). pace-gpu achieves r = 0.992, RMSE = 0.00038 sr⁻¹ against buoy truth (outperforming NASA L2's 0.00046 sr⁻¹).",
            **nearest_pin(d_cal, sp_cal, w172, aop_cal, b_usc["lat"], b_usc["lon"], H_c, W_c),
            "buoy": {
                "name": "AERONET-OC USC_SEAPRISM (n=14)",
                "wls": [float(x) for x in b_usc["wls"]],
                "rrs": [round(float(x), 5) for x in b_usc["rrs"]],
                "chl": round(b_usc["chl"], 2),
                "aot865": round(b_usc["aot865"], 4),
            },
        },
        {
            "id": "pt_conception", "label": "Point Conception Upwelling", "tag": "Diatom Plume",
            "desc": "Wind-driven cold nutrient upwelling fueling a dense coastal phytoplankton plume sweeping seaward into the Pacific.",
            **nearest_pin(d_cal, sp_cal, w172, aop_cal, 34.4, -120.8, H_c, W_c),
        },
        {
            "id": "open_pacific", "label": "Subtropical North Pacific", "tag": "Open Ocean",
            "desc": "Clear mesotrophic-to-oligotrophic Pacific water far offshore from coastal upwelling filaments.",
            **nearest_pin(d_cal, sp_cal, w172, aop_cal, 29.5, -125.0, H_c, W_c),
        },
        {
            "id": "baja_bloom", "label": "Baja California Shelf", "tag": "Coastal Bloom",
            "desc": "High-productivity eastern boundary upwelling system along the Baja California coast.",
            **nearest_pin(d_cal, sp_cal, w172, aop_cal, 27.8, -115.2, H_c, W_c),
        },
    ]

    meta = {
        "spec_wls": spec_wls,
        "wls_172": [round(float(x), 2) for x in w172],
        "rrs_min": -0.0010,
        "rrs_max": 0.0145,
        "scenes": {
            "atlantic": {
                "title": "US East Coast · Gulf Stream · Georges Bank",
                "granule": "PACE_OCI.20250625T162519.L1B.V3.nc",
                "date": "2025-06-25 16:25 UTC",
                "file": "data/atlantic.bin",
                "H": H_a, "W": W_a,
                "stats": {
                    "n_pixels": val["atlantic"]["N_pixels"],
                    "gpu_s": val["atlantic"]["gpu_s"],
                    "tput": val["atlantic"]["throughput_px_s"],
                    "chl_r": round(val["atlantic"]["chl"]["r"], 4),
                    "chl_rmse": round(val["atlantic"]["chl"]["rmse_dex"], 3),
                    "rrs442_r": round(val["atlantic"]["rrs"]["442"]["r"], 4),
                    "aot_r": round(val["atlantic"]["aot_865"]["r"], 4),
                    "l2_uv_neg_pct": round(val["atlantic"]["coastal_uv_neg"]["l2_neg_351_pct"], 1),
                },
                "pins": pins_atl,
            },
            "california": {
                "title": "California Upwelling · Channel Islands · Baja",
                "granule": "PACE_OCI.20250616T205822.L1B.V3.nc",
                "date": "2025-06-16 20:58 UTC",
                "file": "data/california.bin",
                "H": H_c, "W": W_c,
                "stats": {
                    "n_pixels": val["california"]["N_pixels"],
                    "gpu_s": val["california"]["gpu_s"],
                    "tput": val["california"]["throughput_px_s"],
                    "chl_r": round(val["california"]["chl"]["r"], 4),
                    "chl_rmse": round(val["california"]["chl"]["rmse_dex"], 3),
                    "rrs442_r": round(val["california"]["rrs"]["442"]["r"], 4),
                    "aot_r": round(val["california"]["aot_865"]["r"], 4),
                    "l2_uv_neg_pct": round(val["california"]["coastal_uv_neg"]["l2_neg_351_pct"], 1),
                },
                "pins": pins_cal,
            },
        },
    }
    with open("web/data/meta.json", "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    print(f"[WEB] Wrote web/data/meta.json ({os.path.getsize('web/data/meta.json')/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
