#pragma once
// ============================================================================
// Multi-Threaded HDF5 PACE OCI L1B/L2 Reader & Binary/CF-1.8 Output Writer
// (pace-gpu/cuda/pace_hdf5.hpp)
//
// Features:
//  - Direct H5Dread_chunk + 8-thread zlib inflate + 4-byte HDF5 unshuffle
//    for PACE OCI rhot_blue {119,1710,1272}, rhot_red {163,1710,1272},
//    rhot_SWIR {9,1710,1272} (chunks {40,16,1272}).
//  - Pure-L1B ocean/cloud/cirrus/glint screening (zero L2 dependency!).
//  - Optional paired NASA L2_AOP, L2_BGC, L2_IOP loader for validation ONLY.
// ============================================================================
#include <hdf5.h>
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include "caos_rt.cuh"

namespace pace {

static constexpr uint32_t BUNDLE_MAGIC  = 0x50414345; // "PACE"
static constexpr uint32_t PACEOUT_MAGIC = 0x504F5554; // "POUT"
static constexpr int N_VAL_WL = 19;
// 19 key validation wavelengths spanning UV -> Red (351, 380 + 17 NASA L2_IOP wavelengths)
static constexpr float VAL_WLS[N_VAL_WL] = {
    351.0f, 380.0f, 400.0f, 413.0f, 425.0f, 442.0f, 460.0f, 475.0f, 490.0f,
    510.0f, 532.0f, 555.0f, 583.0f, 618.0f, 640.0f, 655.0f, 665.0f, 678.0f, 701.0f
};

struct HostBundle {
    uint32_t n_tot, n_aop, n_fit, n_modes, n_taur, n_mur, n_chi, n_theta, n_wla, n_taua;
    std::vector<float> wls, tau_r, aw, bbw, k_oz, k_no2, vcal, f0;
    std::vector<int32_t> src_grp, src_idx, is_fit, fit_idx;
    std::vector<float> a_pico, a_micro, k_h2o, k_o2;
    std::vector<float> ext_m, ssa_m, chi_m, p11_m;
    std::vector<float> tau_g, mu_g, R_vec, R_sca, t_vec, s_vec;
    std::vector<float> wl_a, tau_a_g, dR_ms, t_rat, ds_atm;
    int val_band_idx[N_VAL_WL]; // indices into 0..n_aop-1
    int idx_442, idx_490, idx_555, idx_645, idx_670, idx_865, idx_1378, idx_1618;
};

inline bool load_host_bundle(const std::string& path, HostBundle& B) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[ERR] Cannot open bundle %s\n", path.c_str()); return false; }
    uint32_t hdr[12];
    if (fread(hdr, sizeof(uint32_t), 12, f) != 12 || hdr[0] != BUNDLE_MAGIC || hdr[1] != 2) {
        fprintf(stderr, "[ERR] Invalid PACE bundle v2 header in %s\n", path.c_str());
        fclose(f); return false;
    }
    B.n_tot = hdr[2]; B.n_aop = hdr[3]; B.n_fit = hdr[4]; B.n_modes = hdr[5];
    B.n_taur = hdr[6]; B.n_mur = hdr[7]; B.n_chi = hdr[8]; B.n_theta = hdr[9];
    B.n_wla = hdr[10]; B.n_taua = hdr[11];

    auto rd_f = [&](std::vector<float>& v, size_t n) { v.resize(n); return fread(v.data(), 4, n, f) == n; };
    auto rd_i = [&](std::vector<int32_t>& v, size_t n) { v.resize(n); return fread(v.data(), 4, n, f) == n; };

    bool ok = true;
    ok &= rd_f(B.wls, B.n_tot);
    ok &= rd_i(B.src_grp, B.n_tot);
    ok &= rd_i(B.src_idx, B.n_tot);
    ok &= rd_i(B.is_fit, B.n_tot);
    ok &= rd_f(B.tau_r, B.n_tot);
    ok &= rd_f(B.aw, B.n_tot);
    ok &= rd_f(B.bbw, B.n_tot);
    ok &= rd_f(B.k_oz, B.n_tot);
    ok &= rd_f(B.k_no2, B.n_tot);
    ok &= rd_f(B.vcal, B.n_tot);
    ok &= rd_f(B.f0, B.n_tot);
    ok &= rd_f(B.a_pico, B.n_tot);
    ok &= rd_f(B.a_micro, B.n_tot);
    ok &= rd_f(B.k_h2o, B.n_tot);
    ok &= rd_f(B.k_o2, B.n_tot);
    ok &= rd_f(B.ext_m, (size_t)B.n_modes * B.n_tot);
    ok &= rd_f(B.ssa_m, (size_t)B.n_modes * B.n_tot);
    ok &= rd_f(B.chi_m, (size_t)B.n_modes * B.n_tot * B.n_chi);
    ok &= rd_f(B.p11_m, (size_t)B.n_modes * B.n_tot * B.n_theta);
    ok &= rd_f(B.tau_g, B.n_taur);
    ok &= rd_f(B.mu_g, B.n_mur);
    ok &= rd_f(B.R_vec, (size_t)3 * B.n_taur * B.n_mur * B.n_mur);
    ok &= rd_f(B.R_sca, (size_t)3 * B.n_taur * B.n_mur * B.n_mur);
    ok &= rd_f(B.t_vec, (size_t)B.n_taur * B.n_mur);
    ok &= rd_f(B.s_vec, B.n_taur);
    ok &= rd_f(B.wl_a, B.n_wla);
    ok &= rd_f(B.tau_a_g, B.n_taua);
    ok &= rd_f(B.dR_ms, (size_t)B.n_modes * 3 * B.n_wla * B.n_taua * B.n_mur * B.n_mur);
    ok &= rd_f(B.t_rat, (size_t)B.n_modes * B.n_wla * B.n_taua * B.n_mur);
    ok &= rd_f(B.ds_atm, (size_t)B.n_modes * B.n_wla * B.n_taua);
    fclose(f);
    if (!ok) { fprintf(stderr, "[ERR] Truncated PACE bundle %s\n", path.c_str()); return false; }

    B.fit_idx.clear();
    for (uint32_t k = 0; k < B.n_tot; ++k) if (B.is_fit[k]) B.fit_idx.push_back((int32_t)k);

    auto nearest = [&](float target, uint32_t max_k) -> int {
        int best = 0; float bd = 1e9f;
        for (uint32_t k = 0; k < max_k; ++k) {
            float d = fabsf(B.wls[k] - target);
            if (d < bd) { bd = d; best = (int)k; }
        }
        return best;
    };
    for (int i = 0; i < N_VAL_WL; ++i) B.val_band_idx[i] = nearest(VAL_WLS[i], B.n_aop);
    B.idx_442  = nearest(442.3f, B.n_aop);
    B.idx_490  = nearest(489.7f, B.n_aop);
    B.idx_555  = nearest(555.0f, B.n_aop);
    B.idx_645  = nearest(645.0f, B.n_aop);
    B.idx_670  = nearest(669.5f, B.n_aop);
    B.idx_865  = nearest(865.0f, B.n_tot);
    B.idx_1378 = nearest(1378.2f, B.n_tot);
    B.idx_1618 = nearest(1618.0f, B.n_tot);
    printf("[BUNDLE] Loaded %s: %u bands (%u AOP, %u OE-fit), 3 Mie modes, %ux%u 3-Stokes Rayleigh LUT\n",
           path.c_str(), B.n_tot, B.n_aop, (uint32_t)B.fit_idx.size(), B.n_taur, B.n_mur);
    return true;
}

// 4-byte HDF5 byte-unshuffle (fast linear pass)
inline void unshuffle4(const uint8_t* src, uint8_t* dst, size_t n_elems) {
    const uint8_t* b0 = src;
    const uint8_t* b1 = src + n_elems;
    const uint8_t* b2 = src + 2 * n_elems;
    const uint8_t* b3 = src + 3 * n_elems;
    for (size_t i = 0; i < n_elems; ++i) {
        dst[4 * i + 0] = b0[i];
        dst[4 * i + 1] = b1[i];
        dst[4 * i + 2] = b2[i];
        dst[4 * i + 3] = b3[i];
    }
}

struct PaceGranuleData {
    int n_scan = 0, n_col = 0;
    int P = 0; // selected ocean pixels
    std::vector<int32_t> scan, col;
    std::vector<float> lat, lon, sza, vza, saa, vaa;
    // Flat [P * n_tot] calibrated TOA reflectance (rhot * vcal)
    std::vector<float> rhot;
    // Optional validation-only L2 arrays (length P; NaN if unavailable)
    bool has_l2 = false;
    std::vector<float> l2_chl, l2_aot865, l2_adg442, l2_bbp442, l2_nflh;
    std::vector<float> l2_rrs; // [P * N_VAL_WL]
};

inline bool read_2d_f32(hid_t fid, const char* path, std::vector<float>& out, int& ny, int& nx,
                        float& sf, float& ao) {
    hid_t did = H5Dopen2(fid, path, H5P_DEFAULT);
    if (did < 0) return false;
    hid_t sid = H5Dget_space(did);
    hsize_t dims[2] = {0, 0};
    H5Sget_simple_extent_dims(sid, dims, nullptr);
    ny = (int)dims[0]; nx = (int)dims[1];
    out.resize((size_t)ny * nx);
    H5Dread(did, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    sf = 1.0f; ao = 0.0f;
    if (H5Aexists(did, "scale_factor") > 0) {
        hid_t aid = H5Aopen(did, "scale_factor", H5P_DEFAULT);
        H5Aread(aid, H5T_NATIVE_FLOAT, &sf);
        H5Aclose(aid);
    }
    if (H5Aexists(did, "add_offset") > 0) {
        hid_t aid = H5Aopen(did, "add_offset", H5P_DEFAULT);
        H5Aread(aid, H5T_NATIVE_FLOAT, &ao);
        H5Aclose(aid);
    }
    H5Sclose(sid); H5Dclose(did);
    return true;
}

// Fast multi-threaded chunked extraction of a [nb, ny, nx] L1B rhot dataset
// into flat pixel buffer rhot_out[P * n_tot] for bands belonging to src_grp == target_grp.
inline bool extract_rhot_group_mt(
    hid_t fid, const char* dset_path, int target_grp,
    const HostBundle& B, int ny, int nx,
    const std::vector<int32_t>& pix_map, // [ny * nx] -> pixel index 0..P-1 or -1
    int P, bool use_vcal,
    std::vector<float>& rhot_out
) {
    hid_t did = H5Dopen2(fid, dset_path, H5P_DEFAULT);
    if (did < 0) return false;
    hid_t sid = H5Dget_space(did);
    hsize_t dims[3] = {0, 0, 0};
    H5Sget_simple_extent_dims(sid, dims, nullptr);
    hid_t dcpl = H5Dget_create_plist(did);
    hsize_t cdims[3] = {0, 0, 0};
    H5Pget_chunk(dcpl, 3, cdims);
    H5Pclose(dcpl); H5Sclose(sid);

    int nb = (int)dims[0];
    int cb = (int)cdims[0], cy = (int)cdims[1], cx = (int)cdims[2];
    int n_cb = (nb + cb - 1) / cb;
    int n_cy = (ny + cy - 1) / cy;
    int n_cx = (nx + cx - 1) / cx;

    // Map local band index -> list of target bundle k indices
    std::vector<std::vector<int>> b2k(nb);
    for (uint32_t k = 0; k < B.n_tot; ++k) {
        if (B.src_grp[k] == target_grp && B.src_idx[k] >= 0 && B.src_idx[k] < nb) {
            b2k[B.src_idx[k]].push_back((int)k);
        }
    }

    // Identify active strip-chunks that contain at least 1 selected pixel AND 1 needed band
    struct ChunkJob {
        int ib, iy, ix;
        std::vector<uint8_t> raw;
        uint32_t filter_mask;
    };
    std::vector<ChunkJob> jobs;
    jobs.reserve((size_t)n_cb * n_cy);

    for (int iy = 0; iy < n_cy; ++iy) {
        int y0 = iy * cy, y1 = std::min(ny, y0 + cy);
        bool has_px = false;
        for (int y = y0; y < y1 && !has_px; ++y) {
            const int32_t* row = pix_map.data() + (size_t)y * nx;
            for (int x = 0; x < nx; ++x) if (row[x] >= 0) { has_px = true; break; }
        }
        if (!has_px) continue;

        for (int ib = 0; ib < n_cb; ++ib) {
            int b0 = ib * cb, b1 = std::min(nb, b0 + cb);
            bool has_b = false;
            for (int b = b0; b < b1; ++b) if (!b2k[b].empty()) { has_b = true; break; }
            if (!has_b) continue;

            for (int ix = 0; ix < n_cx; ++ix) {
                hsize_t off[3] = {(hsize_t)(ib * cb), (hsize_t)(iy * cy), (hsize_t)(ix * cx)};
                hsize_t csz = 0;
                if (H5Dget_chunk_storage_size(did, off, &csz) < 0 || csz == 0) continue;
                ChunkJob job;
                job.ib = ib; job.iy = iy; job.ix = ix;
                job.raw.resize(csz);
                if (H5Dread_chunk(did, H5P_DEFAULT, off, &job.filter_mask, job.raw.data()) >= 0) {
                    jobs.push_back(std::move(job));
                }
            }
        }
    }
    H5Dclose(did);

    // Parallel zlib inflate + 4-byte unshuffle + gather into rhot_out
    size_t chunk_elems = (size_t)cb * cy * cx;
    size_t chunk_bytes = chunk_elems * sizeof(float);
    int n_threads = std::min(8, (int)std::max(1u, std::thread::hardware_concurrency()));
    if ((int)jobs.size() < n_threads) n_threads = std::max(1, (int)jobs.size());

    auto worker = [&](int tid) {
        std::vector<uint8_t> inflated(chunk_bytes);
        std::vector<float> unshuf(chunk_elems);
        for (size_t ji = tid; ji < jobs.size(); ji += n_threads) {
            const ChunkJob& jb = jobs[ji];
            uLongf dlen = (uLongf)chunk_bytes;
            const float* fptr = nullptr;
            if ((jb.filter_mask & 2u) == 0 && jb.raw.size() != chunk_bytes) {
                // Deflated + shuffled
                if (uncompress(inflated.data(), &dlen, jb.raw.data(), (uLong)jb.raw.size()) != Z_OK) continue;
                if ((jb.filter_mask & 1u) == 0) {
                    unshuffle4(inflated.data(), reinterpret_cast<uint8_t*>(unshuf.data()), chunk_elems);
                    fptr = unshuf.data();
                } else {
                    fptr = reinterpret_cast<const float*>(inflated.data());
                }
            } else {
                // Uncompressed
                fptr = reinterpret_cast<const float*>(jb.raw.data());
            }

            int b0 = jb.ib * cb, y0 = jb.iy * cy, x0 = jb.ix * cx;
            int b1 = std::min(nb, b0 + cb);
            int y1 = std::min(ny, y0 + cy);
            int x1 = std::min(nx, x0 + cx);
            for (int b = b0; b < b1; ++b) {
                if (b2k[b].empty()) continue;
                int lb = b - b0;
                const float* bslice = fptr + (size_t)lb * cy * cx;
                for (int k : b2k[b]) {
                    float vg = use_vcal ? B.vcal[k] : 1.0f;
                    for (int y = y0; y < y1; ++y) {
                        const int32_t* pm = pix_map.data() + (size_t)y * nx;
                        const float* row = bslice + (size_t)(y - y0) * cx;
                        for (int x = x0; x < x1; ++x) {
                            int p = pm[x];
                            if (p >= 0) {
                                float v = row[x - x0];
                                rhot_out[(size_t)p * B.n_tot + k] = std::isfinite(v) ? (v * vg) : NAN;
                            }
                        }
                    }
                }
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();
    return true;
}

inline bool load_pace_granule(
    const std::string& l1b_path,
    const std::string& l2_aop_path,
    const std::string& l2_bgc_path,
    const std::string& l2_iop_path,
    const HostBundle& B,
    int stride, bool use_vcal, bool standalone_l1b,
    PaceGranuleData& D
) {
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    hid_t f1 = H5Fopen(l1b_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f1 < 0) { fprintf(stderr, "[ERR] Cannot open L1B %s\n", l1b_path.c_str()); return false; }

    int ny = 0, nx = 0;
    float sf, ao;
    std::vector<float> lat2, lon2, sza2, vza2, saa2, vaa2, wm2;
    bool ok = true;
    ok &= read_2d_f32(f1, "geolocation_data/latitude", lat2, ny, nx, sf, ao);
    ok &= read_2d_f32(f1, "geolocation_data/longitude", lon2, ny, nx, sf, ao);
    ok &= read_2d_f32(f1, "geolocation_data/solar_zenith", sza2, ny, nx, sf, ao);
    float sza_sf = sf, sza_ao = ao;
    ok &= read_2d_f32(f1, "geolocation_data/sensor_zenith", vza2, ny, nx, sf, ao);
    float vza_sf = sf, vza_ao = ao;
    ok &= read_2d_f32(f1, "geolocation_data/solar_azimuth", saa2, ny, nx, sf, ao);
    float saa_sf = sf, saa_ao = ao;
    ok &= read_2d_f32(f1, "geolocation_data/sensor_azimuth", vaa2, ny, nx, sf, ao);
    float vaa_sf = sf, vaa_ao = ao;
    ok &= read_2d_f32(f1, "geolocation_data/watermask", wm2, ny, nx, sf, ao);
    if (!ok) { fprintf(stderr, "[ERR] Missing geolocation_data in %s\n", l1b_path.c_str()); H5Fclose(f1); return false; }

    D.n_scan = ny; D.n_col = nx;
    size_t n2 = (size_t)ny * nx;
    for (size_t i = 0; i < n2; ++i) {
        sza2[i] = sza2[i] * sza_sf + sza_ao;
        vza2[i] = vza2[i] * vza_sf + vza_ao;
        saa2[i] = saa2[i] * saa_sf + saa_ao;
        vaa2[i] = vaa2[i] * vaa_sf + vaa_ao;
    }

    // Read full SWIR (only 60 MB!) first for fast pure-L1B cloud/cirrus/glint screening
    std::vector<float> swir3((size_t)9 * ny * nx);
    {
        hid_t ds = H5Dopen2(f1, "observation_data/rhot_SWIR", H5P_DEFAULT);
        H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, swir3.data());
        H5Dclose(ds);
    }
    int b1378 = B.src_idx[B.idx_1378];
    int b1618 = B.src_idx[B.idx_1618];

    // Optional L2 validation datasets
    std::vector<float> l2_chl2, l2_aot2, l2_adg2, l2_bbp2, l2_flh2;
    float aot_sf = 1, aot_ao = 0, adg_sf = 1, adg_ao = 0, bbp_sf = 1, bbp_ao = 0, flh_sf = 1, flh_ao = 0;
    bool has_bgc = false, has_aop = false, has_iop = false;
    if (!l2_bgc_path.empty()) {
        hid_t fb = H5Fopen(l2_bgc_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (fb >= 0) {
            int tny, tnx; float ts, ta;
            has_bgc = read_2d_f32(fb, "geophysical_data/chlor_a", l2_chl2, tny, tnx, ts, ta);
            H5Fclose(fb);
        }
    }
    if (!l2_aop_path.empty()) {
        hid_t fa = H5Fopen(l2_aop_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (fa >= 0) {
            int tny, tnx;
            has_aop = read_2d_f32(fa, "geophysical_data/aot_865", l2_aot2, tny, tnx, aot_sf, aot_ao);
            read_2d_f32(fa, "geophysical_data/nflh", l2_flh2, tny, tnx, flh_sf, flh_ao);
            H5Fclose(fa);
        }
    }
    if (!l2_iop_path.empty()) {
        hid_t fi = H5Fopen(l2_iop_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (fi >= 0) {
            int tny, tnx;
            has_iop = read_2d_f32(fi, "geophysical_data/adg_442", l2_adg2, tny, tnx, adg_sf, adg_ao);
            read_2d_f32(fi, "geophysical_data/bbp_442", l2_bbp2, tny, tnx, bbp_sf, bbp_ao);
            H5Fclose(fi);
        }
    }
    D.has_l2 = has_bgc || has_aop;

    // Select clear ocean pixels
    std::vector<int32_t> pix_map(n2, -1);
    int tp_l1b = 0, fp_l1b = 0, fn_l1b = 0;
    for (int y = 0; y < ny; y += stride) {
        for (int x = 0; x < nx; x += stride) {
            size_t idx = (size_t)y * nx + x;
            if (!std::isfinite(lat2[idx]) || !std::isfinite(sza2[idx])) continue;
            bool is_water = (wm2[idx] > 0.5f);
            bool geom_ok  = (sza2[idx] >= 0.0f && sza2[idx] < 72.0f && vza2[idx] >= 0.0f && vza2[idx] < 65.0f);
            float r1378 = swir3[(size_t)b1378 * n2 + idx];
            float r1618 = swir3[(size_t)b1618 * n2 + idx];
            bool l1b_clear = is_water && geom_ok && std::isfinite(r1378) && std::isfinite(r1618)
                             && (r1378 >= -0.005f && r1378 < 0.015f)
                             && (r1618 >= -0.005f && r1618 < 0.055f);
            bool l2_ok = has_bgc && std::isfinite(l2_chl2[idx]) && (l2_chl2[idx] > 0.003f && l2_chl2[idx] < 200.0f);

            if (has_bgc && is_water) {
                if (l1b_clear && l2_ok) tp_l1b++;
                else if (l1b_clear && !l2_ok) fp_l1b++;
                else if (!l1b_clear && l2_ok) fn_l1b++;
            }

            bool keep = standalone_l1b ? l1b_clear : (has_bgc ? (l2_ok && geom_ok && std::isfinite(r1618)) : l1b_clear);
            if (!keep) continue;

            int p = (int)D.scan.size();
            pix_map[idx] = p;
            D.scan.push_back(y); D.col.push_back(x);
            D.lat.push_back(lat2[idx]); D.lon.push_back(lon2[idx]);
            D.sza.push_back(sza2[idx]); D.vza.push_back(vza2[idx]);
            D.saa.push_back(saa2[idx]); D.vaa.push_back(vaa2[idx]);
        }
    }
    D.P = (int)D.scan.size();
    if (has_bgc) {
        float rec = (tp_l1b + fn_l1b > 0) ? (100.0f * tp_l1b / (tp_l1b + fn_l1b)) : 0.0f;
        float prec = (tp_l1b + fp_l1b > 0) ? (100.0f * tp_l1b / (tp_l1b + fp_l1b)) : 0.0f;
        printf("[PACE-SCREEN] Pure-L1B SWIR cloud/cirrus screen vs NASA L2: TP=%d FP=%d FN=%d (Rec=%.1f%% Prec=%.1f%%)\n",
               tp_l1b, fp_l1b, fn_l1b, rec, prec);
    }
    printf("[PACE-IO] Selected %d ocean pixels (stride=%d, mode=%s)\n",
           D.P, stride, standalone_l1b ? "STANDALONE-L1B" : "L2-MASKED");

    D.rhot.assign((size_t)D.P * B.n_tot, NAN);

    // Fill SWIR bands directly from already-loaded swir3
    for (uint32_t k = 0; k < B.n_tot; ++k) {
        if (B.src_grp[k] != 2) continue;
        int b = B.src_idx[k];
        float vg = use_vcal ? B.vcal[k] : 1.0f;
        for (int p = 0; p < D.P; ++p) {
            size_t idx = (size_t)D.scan[p] * nx + D.col[p];
            float v = swir3[(size_t)b * n2 + idx];
            D.rhot[(size_t)p * B.n_tot + k] = std::isfinite(v) ? (v * vg) : NAN;
        }
    }

    // Parallel multi-threaded chunk decompression for rhot_blue and rhot_red!
    extract_rhot_group_mt(f1, "observation_data/rhot_blue", 0, B, ny, nx, pix_map, D.P, use_vcal, D.rhot);
    extract_rhot_group_mt(f1, "observation_data/rhot_red",  1, B, ny, nx, pix_map, D.P, use_vcal, D.rhot);
    H5Fclose(f1);

    // Populate optional L2 validation references
    D.l2_chl.assign(D.P, NAN);
    D.l2_aot865.assign(D.P, NAN);
    D.l2_adg442.assign(D.P, NAN);
    D.l2_bbp442.assign(D.P, NAN);
    D.l2_nflh.assign(D.P, NAN);
    D.l2_rrs.assign((size_t)D.P * N_VAL_WL, NAN);

    for (int p = 0; p < D.P; ++p) {
        size_t idx = (size_t)D.scan[p] * nx + D.col[p];
        if (has_bgc) D.l2_chl[p] = l2_chl2[idx];
        if (has_aop && l2_aot2[idx] > -30000.0f) D.l2_aot865[p] = l2_aot2[idx] * aot_sf + aot_ao;
        if (has_aop && !l2_flh2.empty() && l2_flh2[idx] > -30000.0f) D.l2_nflh[p] = l2_flh2[idx] * flh_sf + flh_ao;
        if (has_iop && l2_adg2[idx] > -30000.0f) D.l2_adg442[p] = l2_adg2[idx] * adg_sf + adg_ao;
        if (has_iop && !l2_bbp2.empty() && l2_bbp2[idx] > -30000.0f) D.l2_bbp442[p] = l2_bbp2[idx] * bbp_sf + bbp_ao;
    }

    // Read 19 validation bands of L2_AOP Rrs {1710, 1272, 172} if provided
    if (has_aop && !l2_aop_path.empty()) {
        hid_t fa = H5Fopen(l2_aop_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        hid_t dr = H5Dopen2(fa, "geophysical_data/Rrs", H5P_DEFAULT);
        if (dr >= 0) {
            float rsf = 2e-6f, rao = 0.05f;
            if (H5Aexists(dr, "scale_factor") > 0) {
                hid_t aid = H5Aopen(dr, "scale_factor", H5P_DEFAULT); H5Aread(aid, H5T_NATIVE_FLOAT, &rsf); H5Aclose(aid);
            }
            if (H5Aexists(dr, "add_offset") > 0) {
                hid_t aid = H5Aopen(dr, "add_offset", H5P_DEFAULT); H5Aread(aid, H5T_NATIVE_FLOAT, &rao); H5Aclose(aid);
            }
            // Read active scanline slabs only (fast!)
            std::vector<std::vector<int>> scan_pix(ny);
            for (int p = 0; p < D.P; ++p) scan_pix[D.scan[p]].push_back(p);
            hid_t fsp = H5Dget_space(dr);
            hsize_t mdims[3] = {1, (hsize_t)nx, (hsize_t)B.n_aop};
            hid_t msp = H5Screate_simple(3, mdims, nullptr);
            std::vector<int16_t> row_buf((size_t)nx * B.n_aop);
            for (int y = 0; y < ny; ++y) {
                if (scan_pix[y].empty()) continue;
                hsize_t st[3] = {(hsize_t)y, 0, 0};
                hsize_t cnt[3] = {1, (hsize_t)nx, (hsize_t)B.n_aop};
                H5Sselect_hyperslab(fsp, H5S_SELECT_SET, st, nullptr, cnt, nullptr);
                H5Dread(dr, H5T_NATIVE_SHORT, msp, fsp, H5P_DEFAULT, row_buf.data());
                for (int p : scan_pix[y]) {
                    const int16_t* px = row_buf.data() + (size_t)D.col[p] * B.n_aop;
                    for (int vi = 0; vi < N_VAL_WL; ++vi) {
                        int16_t rv = px[B.val_band_idx[vi]];
                        D.l2_rrs[(size_t)p * N_VAL_WL + vi] = (rv == -32767) ? NAN : (rv * rsf + rao);
                    }
                }
            }
            H5Sclose(msp); H5Sclose(fsp); H5Dclose(dr);
        }
        H5Fclose(fa);
    }
    return true;
}

struct PaceOutHeader {
    uint32_t magic;       // PACEOUT_MAGIC
    uint32_t version;     // 1
    uint32_t P_total;
    uint32_t n_scan;
    uint32_t n_col;
    uint32_t n_val_wl;    // 19
    uint32_t has_l2;
    uint32_t reserved0;
    float elapsed_gpu_s;
    float elapsed_wall_s;
    float throughput_px_s;
    float reserved[5];
};

struct PacePixelResult {
    int32_t scan, col;
    float lat, lon, sza, vza, saa, vaa;
    // True-color RGB reflectance (645, 555, 442 nm Rayleigh-corrected / TOA)
    float rgb_r, rgb_g, rgb_b;
    // Retrieved ocean biogeochemistry & IOPs
    float chl_ocx;     // Hu CI + OC4 chlorophyll-a [mg/m^3] from retrieved hyperspectral Rrs
    float chl_bio;     // Coupled bio-optical C_pico + C_micro [mg/m^3]
    float f_micro;     // Phytoplankton community size index [0=pico .. 1=micro]
    float aph_442;     // Phytoplankton absorption at 442 nm [m^-1]
    float adg_442;     // CDOM + detritus absorption at 442 nm [m^-1]
    float bbp_442;     // Particulate backscattering at 442 nm [m^-1]
    float eta_bbp;     // Backscattering spectral slope
    float nflh;        // Retrieved 683 nm Chl-a fluorescence [sr^-1]
    float avw;         // Apparent Visible Wavelength [nm]
    // Retrieved coupled atmosphere
    float aot_550;
    float aot_865;
    float angstrom;
    float ssa_442;
    float f_glint;
    float du_oz;
    float pwv_cm;
    float rms_toa;     // RMS TOA reflectance residual across fit bands
    int32_t n_iter;
    int32_t converged;
    // 19 validation-wavelength retrieved Rrs(lambda) & smooth coupled-model Rrs(lambda)
    float rrs_ret[N_VAL_WL];
    float rrs_mod[N_VAL_WL];
    // Paired NASA L2 references (for validation ONLY)
    float l2_chl, l2_aot865, l2_adg442, l2_bbp442, l2_nflh;
    float l2_rrs[N_VAL_WL];
};

inline bool write_paceout(const std::string& path, const PaceOutHeader& hdr,
                          const std::vector<PacePixelResult>& res) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "[ERR] Cannot write %s\n", path.c_str()); return false; }
    fwrite(&hdr, sizeof(hdr), 1, f);
    if (!res.empty()) fwrite(res.data(), sizeof(PacePixelResult), res.size(), f);
    fclose(f);
    printf("[OUT] Wrote %s (%zu pixels, %.2f MB)\n",
           path.c_str(), res.size(), (sizeof(hdr) + res.size() * sizeof(PacePixelResult)) / 1e6);
    return true;
}

} // namespace pace
