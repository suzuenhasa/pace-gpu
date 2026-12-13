// ============================================================================
// pace-swath-gpu — Full-Physics Coupled Atmosphere-Ocean Hyperspectral
//                  GPU Retrieval Engine for NASA PACE OCI
// (pace-gpu/cuda/pace_swath_gpu.cu)
//
// Warp-per-pixel (32 lanes = 1 pixel) CUDA Levenberg-Marquardt Optimal
// Estimation over 93 UV-VIS-NIR-SWIR channels + full 172-band hyperspectral
// Rrs(lambda) inversion, with exact 3-Stokes vector Rayleigh polarization,
// 3-mode Bohren-Huffman Mie aerosols, Cox-Munk glint, and 2-component
// hyperspectral phytoplankton + CDOM + particulate backscattering bio-optics.
// ============================================================================
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "caos_rt.cuh"
#include "pace_hdf5.hpp"

using namespace pace;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

// ----------------------------------------------------------------------------
// Fast device helper: evaluate aerosol-only part (reusing Rayleigh, ocean, gas)
// for fast 3-parameter aerosol Jacobian!
// ----------------------------------------------------------------------------
__device__ __forceinline__ float eval_caos_aer_only(
    const DevBundle& B, const PixelGeom& G, int k,
    float tr, float rho_r_vec, float td_r, float tu_r, float s_r,
    float rho_w, float t_gas, float f_glint,
    float tau0, float tau1, float tau2
) {
    int NT = B.n_tot;
    float t0 = tau0 * B.ext_m[0 * NT + k];
    float t1 = tau1 * B.ext_m[1 * NT + k];
    float t2 = tau2 * B.ext_m[2 * NT + k];
    float tau_a = t0 + t1 + t2;

    float ts0 = t0 * B.ssa_m[0 * NT + k];
    float ts1 = t1 * B.ssa_m[1 * NT + k];
    float ts2 = t2 * B.ssa_m[2 * NT + k];
    float tau_as = ts0 + ts1 + ts2;
    float inv_tas = 1.0f / fmaxf(tau_as, 1e-9f);

    const float* p0 = B.p11_m + (0 * NT + k) * N_THETA;
    const float* p1 = B.p11_m + (1 * NT + k) * N_THETA;
    const float* p2 = B.p11_m + (2 * NT + k) * N_THETA;
    float Pm_a = (ts0 * interp_p11(p0, G.theta_m_deg)
                + ts1 * interp_p11(p1, G.theta_m_deg)
                + ts2 * interp_p11(p2, G.theta_m_deg)) * inv_tas;
    float Pp_a = (ts0 * interp_p11(p0, G.theta_p_deg)
                + ts1 * interp_p11(p1, G.theta_p_deg)
                + ts2 * interp_p11(p2, G.theta_p_deg)) * inv_tas;

    float f_top = (0.85f * (t0 + t2) + 0.70f * t1) / fmaxf(tau_a, 1e-9f);
    float tau_top = f_top * tr;
    float tau_bot = (1.0f - f_top) * tr + tau_a;
    float tau_tot = tr + tau_a;
    float x_b = tau_bot * G.airm;
    float att_bot = (x_b > 1e-4f) ? ((1.0f - expf(-x_b)) / x_b) : (1.0f - 0.5f * x_b);
    float att_ss = expf(-fminf(tau_top * G.airm, 20.0f)) * att_bot;
    float inv_4mu = 0.25f / (G.mus * G.muv);

    float rho_aer_ss = tau_as * inv_4mu * (Pm_a + (G.fres_s + G.fres_v) * Pp_a) * att_ss;

    float rho_ms_diff, tr_s, tr_v, ds_a;
    eval_coupled_aer_ms(B, G, B.wls[k], tau0, tau1, tau2, rho_ms_diff, tr_s, tr_v, ds_a);

    float rho_atm = rho_r_vec + rho_aer_ss + rho_ms_diff;
    float rho_glint = f_glint * expf(-fminf(tau_tot * G.airm, 20.0f)) * expf(-0.002f * fminf(B.aw[k], 100.0f));
    float td_tot = td_r * tr_s;
    float tu_tot = tu_r * tr_v;
    float s_tot  = fmaxf(0.0f, fminf(0.85f, s_r + ds_a));
    float tdu = td_tot * tu_tot;
    float rho_ocean_toa = tdu * rho_w / fmaxf(1.0f - s_tot * rho_w, 0.2f);
    return t_gas * (rho_atm + rho_glint + rho_ocean_toa);
}

// Compute full forward + 12-parameter Jacobian at band k:
//   - Exact analytic derivatives for x[0..5] (ocean bio-optics) and x[9..11] (glint, O3, H2O)
//   - Cached-Rayleigh forward-difference for x[6..8] (3 Mie aerosol modes)
__device__ __forceinline__ void eval_caos_band_jac(
    const DevBundle& B, const PixelGeom& G, int k, const float x[NX],
    float& rho_toa, float J[NX]
) {
    float wl = B.wls[k];
    float tr = B.tau_r[k];

    float c_pico  = expf(x[0]);
    float c_micro = expf(x[1]);
    float adg442  = expf(x[2]);
    float bbp442  = expf(x[3]);
    float eta     = x[4];
    float flh     = x[5];
    float tau0    = expf(x[6]);
    float tau1    = expf(x[7]);
    float tau2    = expf(x[8]);
    float f_glint = x[9];
    float du_oz   = x[10];
    float pwv     = x[11];

    // 1. Ocean bio-optics + analytic derivatives w.r.t. x[0..5]
    float a_pico_k = B.a_pico[k], a_micro_k = B.a_micro[k];
    float a_ph  = c_pico * a_pico_k + c_micro * a_micro_k;
    float exp_dg = expf(-0.0155f * (wl - 442.0f));
    float a_dg  = adg442 * exp_dg;
    float a_tot = B.aw[k] + a_ph + a_dg;
    float log_wl_r = logf(wl / 442.0f);
    float b_bp  = bbp442 * expf(-eta * log_wl_r);
    float bb_tot = B.bbw[k] + b_bp;
    float ab = fmaxf(a_tot + bb_tot, 1e-6f);
    float u = bb_tot / ab;
    float r_rs = (0.0895f + 0.1247f * u) * u;
    float denom_r = fmaxf(1.0f - 1.7f * r_rs, 0.15f);
    float rrs_w = 0.52f * r_rs / denom_r;

    float d683 = (wl - 683.0f) * (1.0f / 10.5f);
    float g_fl = (fabsf(d683) < 4.0f) ? expf(-0.5f * d683 * d683) : 0.0f;
    float rrs_model = rrs_w + flh * g_fl;
    float rho_w = 3.1415926535f * rrs_model;

    // d(rho_w)/du = pi * (0.52 / denom_r^2) * (0.0895 + 2*0.1247*u)
    float drhow_du = 3.1415926535f * (0.52f / (denom_r * denom_r)) * (0.0895f + 0.2494f * u);
    float du_da  = -u / ab;
    float du_dbb = (1.0f - u) / ab;

    // 2. Precomputed 3-Stokes Rayleigh (cached!)
    float rho_r_vec, td_r, tu_r, s_r;
    eval_rayleigh_vec(B, tr, G.imv, G.tmv, G.ims, G.tms, G.cos_dphi, G.cos_2dphi,
                      rho_r_vec, td_r, tu_r, s_r);

    // 3. Coupled aerosol RT
    int NT = B.n_tot;
    float t0 = tau0 * B.ext_m[0 * NT + k];
    float t1 = tau1 * B.ext_m[1 * NT + k];
    float t2 = tau2 * B.ext_m[2 * NT + k];
    float tau_a = t0 + t1 + t2;

    float ts0 = t0 * B.ssa_m[0 * NT + k];
    float ts1 = t1 * B.ssa_m[1 * NT + k];
    float ts2 = t2 * B.ssa_m[2 * NT + k];
    float tau_as = ts0 + ts1 + ts2;
    float inv_tas = 1.0f / fmaxf(tau_as, 1e-9f);

    const float* p0 = B.p11_m + (0 * NT + k) * N_THETA;
    const float* p1 = B.p11_m + (1 * NT + k) * N_THETA;
    const float* p2 = B.p11_m + (2 * NT + k) * N_THETA;
    float Pm_a = (ts0 * interp_p11(p0, G.theta_m_deg)
                + ts1 * interp_p11(p1, G.theta_m_deg)
                + ts2 * interp_p11(p2, G.theta_m_deg)) * inv_tas;
    float Pp_a = (ts0 * interp_p11(p0, G.theta_p_deg)
                + ts1 * interp_p11(p1, G.theta_p_deg)
                + ts2 * interp_p11(p2, G.theta_p_deg)) * inv_tas;

    float f_top = (0.85f * (t0 + t2) + 0.70f * t1) / fmaxf(tau_a, 1e-9f);
    float tau_top = f_top * tr;
    float tau_bot = (1.0f - f_top) * tr + tau_a;
    float tau_tot = tr + tau_a;
    float x_b = tau_bot * G.airm;
    float att_bot = (x_b > 1e-4f) ? ((1.0f - expf(-x_b)) / x_b) : (1.0f - 0.5f * x_b);
    float att_ss = expf(-fminf(tau_top * G.airm, 20.0f)) * att_bot;
    float inv_4mu = 0.25f / (G.mus * G.muv);

    float rho_aer_ss = tau_as * inv_4mu * (Pm_a + (G.fres_s + G.fres_v) * Pp_a) * att_ss;

    float rho_ms_diff, tr_s, tr_v, ds_a;
    eval_coupled_aer_ms(B, G, wl, tau0, tau1, tau2, rho_ms_diff, tr_s, tr_v, ds_a);

    float rho_atm = rho_r_vec + rho_aer_ss + rho_ms_diff;
    float glint_fac = expf(-fminf(tau_tot * G.airm, 20.0f)) * expf(-0.002f * fminf(B.aw[k], 100.0f));
    float rho_glint = f_glint * glint_fac;

    float td_tot = td_r * tr_s;
    float tu_tot = tu_r * tr_v;
    float s_tot  = fmaxf(0.0f, fminf(0.85f, s_r + ds_a));

    float tau_gas = (du_oz * B.k_oz[k] + 0.00015f * B.k_no2[k]
                   + pwv * B.k_h2o[k] + B.k_o2[k]) * G.airm;
    float t_gas = expf(-fminf(tau_gas, 20.0f));

    float tdu = td_tot * tu_tot;
    float den_oc = fmaxf(1.0f - s_tot * rho_w, 0.2f);
    float rho_ocean_toa = tdu * rho_w / den_oc;
    rho_toa = t_gas * (rho_atm + rho_glint + rho_ocean_toa);

    // Analytic derivatives w.r.t. ocean params x[0..5]
    float drhot_drhow = t_gas * tdu / (den_oc * den_oc);
    float drhot_da  = drhot_drhow * drhow_du * du_da;
    float drhot_dbb = drhot_drhow * drhow_du * du_dbb;
    J[0] = drhot_da * (c_pico * a_pico_k);
    J[1] = drhot_da * (c_micro * a_micro_k);
    J[2] = drhot_da * a_dg;
    J[3] = drhot_dbb * b_bp;
    J[4] = drhot_dbb * (-b_bp * log_wl_r);
    J[5] = drhot_drhow * 3.1415926535f * g_fl;

    // Fast cached-Rayleigh derivatives w.r.t. 3 aerosol modes x[6..8]
    constexpr float eps_a = 1e-2f;
    float ef = expf(eps_a);
    float r6 = eval_caos_aer_only(B, G, k, tr, rho_r_vec, td_r, tu_r, s_r,
                                  rho_w, t_gas, f_glint, tau0 * ef, tau1, tau2);
    float r7 = eval_caos_aer_only(B, G, k, tr, rho_r_vec, td_r, tu_r, s_r,
                                  rho_w, t_gas, f_glint, tau0, tau1 * ef, tau2);
    float r8 = eval_caos_aer_only(B, G, k, tr, rho_r_vec, td_r, tu_r, s_r,
                                  rho_w, t_gas, f_glint, tau0, tau1, tau2 * ef);
    J[6] = (r6 - rho_toa) * (1.0f / eps_a);
    J[7] = (r7 - rho_toa) * (1.0f / eps_a);
    J[8] = (r8 - rho_toa) * (1.0f / eps_a);

    // Analytic derivatives w.r.t. glint & trace gases x[9..11]
    J[9]  = t_gas * glint_fac;
    J[10] = -rho_toa * B.k_oz[k] * G.airm;
    J[11] = -rho_toa * B.k_h2o[k] * G.airm;
}

// Warp-wide sum reduction (float -> double precision accumulation!)
__device__ __forceinline__ double warp_sum_d(double v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// Small 12x12 FP64 Cholesky solver (lane 0)
__device__ __forceinline__ bool solve_chol_12(double A[NX][NX], const double b[NX], double x[NX]) {
    double L[NX][NX];
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (s <= 1e-18 || !isfinite(s)) return false;
                L[i][j] = sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double y[NX];
    for (int i = 0; i < NX; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = NX - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < NX; ++k) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
    }
    return true;
}

__device__ __forceinline__ void clamp_state(float x[NX], float glint_max) {
    x[0]  = fmaxf(-6.2f, fminf( 3.9f, x[0]));   // C_pico  in [0.002 .. 50]
    x[1]  = fmaxf(-6.2f, fminf( 3.9f, x[1]));   // C_micro in [0.002 .. 50]
    x[2]  = fmaxf(-6.5f, fminf( 1.6f, x[2]));   // adg442  in [0.0015 .. 5.0]
    x[3]  = fmaxf(-8.5f, fminf(-1.2f, x[3]));   // bbp442  in [0.0002 .. 0.30]
    x[4]  = fmaxf( 0.0f, fminf( 2.2f, x[4]));   // eta_bbp in [0.0 .. 2.2]
    x[5]  = fmaxf( 0.0f, fminf(0.015f, x[5]));  // flh_683 in [0 .. 0.015]
    x[6]  = fmaxf(-6.9f, fminf( 0.7f, x[6]));   // tau0    in [0.001 .. 2.0]
    x[7]  = fmaxf(-7.6f, fminf( 0.7f, x[7]));   // tau1    in [0.0005 .. 2.0]
    x[8]  = fmaxf(-6.9f, fminf( 0.7f, x[8]));   // tau2    in [0.001 .. 2.0]
    x[9]  = fmaxf( 0.0f, fminf(glint_max, x[9])); // Cox-Munk geometry-bounded glint + whitecaps
    x[10] = fmaxf( 0.22f, fminf(0.42f, x[10])); // du_oz   in [0.22 .. 0.42]
    x[11] = fmaxf( 0.30f, fminf(6.50f, x[11])); // pwv_cm  in [0.30 .. 6.50]
}

// NASA OCI Hu Color Index (CI) + OC4 blended Chlorophyll-a [mg/m^3]
__device__ __forceinline__ float compute_chl_ocx(float r443, float r490, float r510, float r555, float r670) {
    // Hu et al. (2012, 2019) Color Index CI = Rrs(555) - [Rrs(443) + (555-443)/(670-443)*(Rrs(670)-Rrs(443))]
    float ci = r555 - (r443 + 0.4934f * (r670 - r443));
    float chl_ci = powf(10.0f, -0.4287f + 230.47f * ci);

    // OC4v6 band-ratio algorithm (O'Reilly & Werdell 2019)
    float rmax = fmaxf(r443, fmaxf(r490, r510));
    float chl_oc4 = 0.05f;
    if (rmax > 1e-5f && r555 > 1e-5f) {
        float x = log10f(rmax / r555);
        float p = 0.3272f + x * (-2.9940f + x * (2.7218f + x * (-1.2259f + x * (-0.5683f))));
        chl_oc4 = powf(10.0f, fmaxf(-2.5f, fminf(2.5f, p)));
    }
    // Smooth NASA OCI transition: CI for Chl <= 0.25, blend [0.25..0.35], OC4 for >= 0.35
    if (chl_ci <= 0.25f) return fmaxf(0.005f, chl_ci);
    if (chl_ci >= 0.35f) return fmaxf(0.005f, chl_oc4);
    float alpha = (chl_ci - 0.25f) / 0.10f;
    return fmaxf(0.005f, (1.0f - alpha) * chl_ci + alpha * chl_oc4);
}

// Constant indices for validation & derived products
struct DevIdxInfo {
    int val_idx[N_VAL_WL];
    int idx_442, idx_490, idx_510, idx_555, idx_645, idx_670, idx_865;
};

struct DevPixelIn {
    float sza, vza, saa, vaa;
};

struct DevPixelOut {
    float rgb_r, rgb_g, rgb_b;
    float chl_ocx, chl_bio, f_micro;
    float aph_442, adg_442, bbp_442, eta_bbp, nflh, avw;
    float aot_550, aot_865, angstrom, ssa_442, f_glint, du_oz, pwv_cm, rms_toa;
    int32_t n_iter, converged;
    float rrs_ret[N_VAL_WL];
    float rrs_mod[N_VAL_WL];
};

static constexpr int WARPS_PER_BLOCK = 4;

__global__ void pace_retrieve_kernel(
    DevBundle B, DevIdxInfo I,
    const DevPixelIn* __restrict__ pin,
    const float* __restrict__ rhot_batch, // [P_b * n_tot]
    DevPixelOut* __restrict__ pout,
    float* __restrict__ full_rrs_ret,     // optional [P_b * N_AOP] (nullptr if not requested)
    float* __restrict__ full_rrs_mod,     // optional [P_b * N_AOP]
    int P_b, int max_iter
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int pid  = blockIdx.x * WARPS_PER_BLOCK + wid;
    if (pid >= P_b) return;

    __shared__ float s_x[WARPS_PER_BLOCK][NX];
    __shared__ float s_xt[WARPS_PER_BLOCK][NX];
    __shared__ double s_H[WARPS_PER_BLOCK][NX][NX];
    __shared__ double s_g[WARPS_PER_BLOCK][NX];
    __shared__ double s_cost[WARPS_PER_BLOCK];
    __shared__ float s_lam[WARPS_PER_BLOCK];
    __shared__ int   s_done[WARPS_PER_BLOCK];

    const float* r_meas = rhot_batch + (size_t)pid * B.n_tot;
    DevPixelIn gi = pin[pid];
    PixelGeom G = make_pixel_geom(B, gi.sza, gi.vza, gi.saa, gi.vaa);

    // Physical prior mean & 1/sigma^2 (weakly informative except trace gases & slopes)
    const float x_prior[NX] = {
        -1.8f,  // log(C_pico=0.16)
        -2.5f,  // log(C_micro=0.08)
        -3.5f,  // log(adg442=0.03)
        -6.0f,  // log(bbp442=0.0025)
         1.0f,  // eta_bbp
         0.0f,  // flh_683
        -3.0f,  // log(tau0=0.05)
        -4.8f,  // log(tau1=0.008)
        -3.2f,  // log(tau2=0.04)
         0.0f,  // f_glint
         0.305f,// du_oz (305 DU climatology)
         2.20f  // pwv_cm
    };
    const double inv_sa2[NX] = {
        0.04,   // C_pico (sigma_ln = 5.0 -> essentially unregularized)
        0.04,   // C_micro
        0.04,   // adg442
        0.04,   // bbp442
        1.50,   // eta_bbp (sigma = 0.8)
        1.0e4,  // flh_683 (sigma = 0.01)
        0.10,   // tau0
        0.25,   // tau1 (mild preference for non-absorbing unless UV demands absorption!)
        0.10,   // tau2
        25.0,   // f_glint
        1600.0, // du_oz (sigma = 0.025 atm-cm = 25 DU)
        0.30    // pwv_cm (sigma = 1.8 cm)
    };

    // Smart initial guess from 865 nm & 442/555 nm
    if (lane == 0) {
        for (int j = 0; j < NX; ++j) s_x[wid][j] = x_prior[j];
        float r865 = r_meas[I.idx_865];
        if (isfinite(r865) && r865 > 0.008f) {
            float est_tau = fmaxf(0.01f, fminf(0.6f, (r865 - 0.005f) * 6.0f));
            s_x[wid][6] = logf(0.55f * est_tau);
            s_x[wid][8] = logf(0.40f * est_tau);
        }
        s_lam[wid] = 1e-2f;
        s_done[wid] = 0;
    }
    __syncwarp();

    float x_cur[NX];
    for (int j = 0; j < NX; ++j) x_cur[j] = s_x[wid][j];

    // Evaluate initial cost
    auto eval_cost_warp = [&](const float xv[NX]) -> double {
        double c_loc = 0.0;
        for (int m = lane; m < B.n_fit; m += 32) {
            int k = B.fit_idx[m];
            float y = r_meas[k];
            if (!isfinite(y)) continue;
            float rho_m, rrs_m, tg, ras, tdu, st;
            eval_caos_band(B, G, k, xv, rho_m, rrs_m, tg, ras, tdu, st);
            // Measurement uncertainty model: sigma = 0.0005 + 0.004 * y (tighter in blue/green/NIR!)
            float sig = (B.wls[k] > 950.0f) ? (0.0007f + 0.012f * fabsf(y)) : (0.00045f + 0.0035f * fabsf(y));
            double r = ((double)y - (double)rho_m) / (double)sig;
            c_loc += r * r;
        }
        double c_tot = warp_sum_d(c_loc);
        if (lane == 0) {
            for (int j = 0; j < NX; ++j) {
                double dx = (double)xv[j] - (double)x_prior[j];
                c_tot += inv_sa2[j] * dx * dx;
            }
        }
        return __shfl_sync(0xffffffffu, c_tot, 0);
    };

    double cost_cur = eval_cost_warp(x_cur);
    if (lane == 0) s_cost[wid] = cost_cur;
    __syncwarp();

    int n_iter_done = 0;
    int conv = 0;

    for (int it = 0; it < max_iter; ++it) {
        if (s_done[wid]) break;
        n_iter_done = it + 1;

        // Accumulate local normal equations H_loc (78 symmetric) and g_loc (12)
        double g_loc[NX];
        double H_loc[NX][NX];
        for (int i = 0; i < NX; ++i) {
            g_loc[i] = 0.0;
            for (int j = i; j < NX; ++j) H_loc[i][j] = 0.0;
        }

        for (int m = lane; m < B.n_fit; m += 32) {
            int k = B.fit_idx[m];
            float y = r_meas[k];
            if (!isfinite(y)) continue;
            float rho_m;
            float J[NX];
            eval_caos_band_jac(B, G, k, x_cur, rho_m, J);
            float sig = (B.wls[k] > 950.0f) ? (0.0007f + 0.012f * fabsf(y)) : (0.00045f + 0.0035f * fabsf(y));
            double inv_s2 = 1.0 / ((double)sig * (double)sig);
            double res = (double)y - (double)rho_m;
            for (int i = 0; i < NX; ++i) {
                double wi = (double)J[i] * inv_s2;
                g_loc[i] += wi * res;
                for (int j = i; j < NX; ++j) {
                    H_loc[i][j] += wi * (double)J[j];
                }
            }
        }

        // Warp-reduce g and upper-triangle H into shared memory
        for (int i = 0; i < NX; ++i) {
            double gs = warp_sum_d(g_loc[i]);
            if (lane == 0) s_g[wid][i] = gs - inv_sa2[i] * ((double)x_cur[i] - (double)x_prior[i]);
            for (int j = i; j < NX; ++j) {
                double hs = warp_sum_d(H_loc[i][j]);
                if (lane == 0) {
                    s_H[wid][i][j] = hs;
                    s_H[wid][j][i] = hs;
                }
            }
        }
        __syncwarp();

        // Try up to 3 LM damping retries on lane 0 + warp cost evaluation
        for (int tr_i = 0; tr_i < 3; ++tr_i) {
            bool solve_ok = false;
            if (lane == 0) {
                double A[NX][NX], dx[NX];
                double lam = (double)s_lam[wid];
                for (int i = 0; i < NX; ++i) {
                    for (int j = 0; j < NX; ++j) A[i][j] = s_H[wid][i][j];
                    A[i][i] += inv_sa2[i];
                    A[i][i] += lam * fmax(A[i][i], 1.0) + 1e-6;
                }
                solve_ok = solve_chol_12(A, s_g[wid], dx);
                if (solve_ok) {
                    // Limit max step per iteration for smooth convergence
                    double max_step = 0.0;
                    for (int j = 0; j < NX; ++j) {
                        double s_lim = (j <= 3 || (j >= 6 && j <= 8)) ? 1.5 : 0.4;
                        double d = fmax(-s_lim, fmin(s_lim, dx[j]));
                        s_xt[wid][j] = x_cur[j] + (float)d;
                        max_step = fmax(max_step, fabs(d));
                    }
                    clamp_state(s_xt[wid], G.glint_max);
                    if (max_step < 1e-3) s_done[wid] = 1;
                } else {
                    for (int j = 0; j < NX; ++j) s_xt[wid][j] = x_cur[j];
                    s_lam[wid] = fminf(1e4f, s_lam[wid] * 10.0f);
                }
            }
            __syncwarp();

            float x_try[NX];
            for (int j = 0; j < NX; ++j) x_try[j] = s_xt[wid][j];
            double cost_try = eval_cost_warp(x_try);

            int accepted = 0;
            if (lane == 0) {
                if (cost_try < s_cost[wid]) {
                    double rel = (s_cost[wid] - cost_try) / fmax(s_cost[wid], 1.0);
                    s_cost[wid] = cost_try;
                    for (int j = 0; j < NX; ++j) s_x[wid][j] = s_xt[wid][j];
                    s_lam[wid] = fmaxf(1e-4f, s_lam[wid] * 0.35f);
                    if (rel < 2e-3) s_done[wid] = 1;
                    accepted = 1;
                } else {
                    s_lam[wid] = fminf(1e4f, s_lam[wid] * 5.0f);
                }
            }
            accepted = __shfl_sync(0xffffffffu, accepted, 0);
            if (accepted) {
                for (int j = 0; j < NX; ++j) x_cur[j] = s_x[wid][j];
                break;
            }
        }
        __syncwarp();
        if (s_done[wid]) { conv = 1; break; }
    }

    // ------------------------------------------------------------------------
    // Post-OE Full 172-Band Hyperspectral Rrs(lambda) Exact Coupled Inversion!
    // ------------------------------------------------------------------------
    double rms_sq_loc = 0.0;
    int rms_cnt_loc = 0;
    double avw_num_loc = 0.0, avw_den_loc = 0.0;

    // Evaluate ALL 172 AOP bands across the 32 lanes
    __shared__ float s_rrs_ret[WARPS_PER_BLOCK][N_AOP];
    __shared__ float s_rrs_mod[WARPS_PER_BLOCK][N_AOP];

    for (int k = lane; k < B.n_aop; k += 32) {
        float rho_m, rrs_m, tg, ras, tdu, st;
        eval_caos_band(B, G, k, x_cur, rho_m, rrs_m, tg, ras, tdu, st);
        float y = r_meas[k];
        float rrs_r = rrs_m;
        if (isfinite(y) && tg > 0.05f && tdu > 0.05f) {
            float drho = y / tg - ras;
            // Exact inverse of rho_ocean_toa = tdu * rho_w / (1 - s * rho_w)
            float rho_w_ret = drho / fmaxf(tdu + st * drho, 0.05f);
            rrs_r = rho_w_ret * (1.0f / 3.1415926535f);
        }
        s_rrs_ret[wid][k] = rrs_r;
        s_rrs_mod[wid][k] = rrs_m;

        if (full_rrs_ret != nullptr) full_rrs_ret[(size_t)pid * N_AOP + k] = rrs_r;
        if (full_rrs_mod != nullptr) full_rrs_mod[(size_t)pid * N_AOP + k] = rrs_m;

        // AVW integral over 400-700 nm (Vandermeulen et al. 2020)
        float wl = B.wls[k];
        if (wl >= 400.0f && wl <= 700.0f && isfinite(rrs_r) && rrs_r > 0.0f) {
            avw_num_loc += (double)rrs_r;
            avw_den_loc += (double)rrs_r / (double)wl;
        }
    }

    // Compute RMS TOA residual across the 93 fit bands
    for (int m = lane; m < B.n_fit; m += 32) {
        int k = B.fit_idx[m];
        float y = r_meas[k];
        if (!isfinite(y)) continue;
        float rho_m, rrs_m, tg, ras, tdu, st;
        eval_caos_band(B, G, k, x_cur, rho_m, rrs_m, tg, ras, tdu, st);
        double d = (double)y - (double)rho_m;
        rms_sq_loc += d * d;
        rms_cnt_loc += 1;
    }

    double rms_sq = warp_sum_d(rms_sq_loc);
    double rms_cnt = warp_sum_d((double)rms_cnt_loc);
    double avw_num = warp_sum_d(avw_num_loc);
    double avw_den = warp_sum_d(avw_den_loc);
    __syncwarp();

    if (lane == 0) {
        DevPixelOut o{};
        // Rayleigh-corrected RGB reflectance (for crisp true-color ocean maps!)
        auto rcor_band = [&](int k) -> float {
            float rho_r_vec, td_r, tu_r, s_r;
            eval_rayleigh_vec(B, B.tau_r[k], G.imv, G.tmv, G.ims, G.tms, G.cos_dphi, G.cos_2dphi,
                              rho_r_vec, td_r, tu_r, s_r);
            float t_oz = expf(-x_cur[10] * B.k_oz[k] * G.airm);
            return fmaxf(0.0f, r_meas[k] / fmaxf(t_oz, 0.1f) - rho_r_vec);
        };
        o.rgb_r = rcor_band(I.idx_645);
        o.rgb_g = rcor_band(I.idx_555);
        o.rgb_b = rcor_band(I.idx_442);

        float r443 = s_rrs_ret[wid][I.idx_442];
        float r490 = s_rrs_ret[wid][I.idx_490];
        float r510 = s_rrs_ret[wid][I.idx_510];
        float r555 = s_rrs_ret[wid][I.idx_555];
        float r670 = s_rrs_ret[wid][I.idx_670];

        o.chl_ocx = compute_chl_ocx(r443, r490, r510, r555, r670);
        float cp = expf(x_cur[0]), cm = expf(x_cur[1]);
        o.chl_bio = cp + cm;
        o.f_micro = cm / fmaxf(cp + cm, 1e-6f);
        o.aph_442 = cp * B.a_pico[I.idx_442] + cm * B.a_micro[I.idx_442];
        o.adg_442 = expf(x_cur[2]);
        o.bbp_442 = expf(x_cur[3]);
        o.eta_bbp = x_cur[4];
        o.nflh    = x_cur[5];
        o.avw     = (avw_den > 1e-12) ? (float)(avw_num / avw_den) : 500.0f;

        int NT = B.n_tot;
        float t0 = expf(x_cur[6]), t1 = expf(x_cur[7]), t2 = expf(x_cur[8]);
        o.aot_550 = t0 + t1 + t2;
        float a442 = t0 * B.ext_m[0 * NT + I.idx_442] + t1 * B.ext_m[1 * NT + I.idx_442] + t2 * B.ext_m[2 * NT + I.idx_442];
        float a865 = t0 * B.ext_m[0 * NT + I.idx_865] + t1 * B.ext_m[1 * NT + I.idx_865] + t2 * B.ext_m[2 * NT + I.idx_865];
        float s442 = t0 * B.ext_m[0 * NT + I.idx_442] * B.ssa_m[0 * NT + I.idx_442]
                   + t1 * B.ext_m[1 * NT + I.idx_442] * B.ssa_m[1 * NT + I.idx_442]
                   + t2 * B.ext_m[2 * NT + I.idx_442] * B.ssa_m[2 * NT + I.idx_442];
        o.aot_865  = a865;
        o.angstrom = -logf(fmaxf(a865, 1e-6f) / fmaxf(a442, 1e-6f)) / logf(865.0f / 442.3f);
        o.ssa_442  = s442 / fmaxf(a442, 1e-6f);
        o.f_glint  = x_cur[9];
        o.du_oz    = x_cur[10];
        o.pwv_cm   = x_cur[11];
        o.rms_toa  = (rms_cnt > 0.5) ? (float)sqrt(rms_sq / rms_cnt) : 0.0f;
        o.n_iter   = n_iter_done;
        o.converged = conv;

        for (int vi = 0; vi < N_VAL_WL; ++vi) {
            int k = I.val_idx[vi];
            o.rrs_ret[vi] = s_rrs_ret[wid][k];
            o.rrs_mod[vi] = s_rrs_mod[wid][k];
        }
        pout[pid] = o;
    }
}

// Upload HostBundle to GPU
DevBundle upload_bundle(const HostBundle& H) {
    DevBundle D{};
    D.n_tot = (int)H.n_tot; D.n_aop = (int)H.n_aop; D.n_fit = (int)H.fit_idx.size();
    auto up_f = [](const std::vector<float>& v) -> float* {
        float* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    };
    CUDA_CHECK(cudaMalloc(&D.fit_idx, H.fit_idx.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(D.fit_idx, H.fit_idx.data(), H.fit_idx.size() * sizeof(int), cudaMemcpyHostToDevice));
    D.wls = up_f(H.wls); D.tau_r = up_f(H.tau_r); D.aw = up_f(H.aw); D.bbw = up_f(H.bbw);
    D.k_oz = up_f(H.k_oz); D.k_no2 = up_f(H.k_no2); D.vcal = up_f(H.vcal); D.f0 = up_f(H.f0);
    D.a_pico = up_f(H.a_pico); D.a_micro = up_f(H.a_micro); D.k_h2o = up_f(H.k_h2o); D.k_o2 = up_f(H.k_o2);
    D.ext_m = up_f(H.ext_m); D.ssa_m = up_f(H.ssa_m); D.chi_m = up_f(H.chi_m); D.p11_m = up_f(H.p11_m);
    D.tau_g = up_f(H.tau_g); D.mu_g = up_f(H.mu_g);
    D.R_vec = up_f(H.R_vec); D.R_sca = up_f(H.R_sca); D.t_vec = up_f(H.t_vec); D.s_vec = up_f(H.s_vec);
    D.wl_a = up_f(H.wl_a); D.tau_a_g = up_f(H.tau_a_g);
    D.dR_ms = up_f(H.dR_ms); D.t_rat = up_f(H.t_rat); D.ds_atm = up_f(H.ds_atm);
    return D;
}

void free_bundle(DevBundle& D) {
    cudaFree(D.fit_idx); cudaFree(D.wls); cudaFree(D.tau_r); cudaFree(D.aw); cudaFree(D.bbw);
    cudaFree(D.k_oz); cudaFree(D.k_no2); cudaFree(D.vcal); cudaFree(D.f0);
    cudaFree(D.a_pico); cudaFree(D.a_micro); cudaFree(D.k_h2o); cudaFree(D.k_o2);
    cudaFree(D.ext_m); cudaFree(D.ssa_m); cudaFree(D.chi_m); cudaFree(D.p11_m);
    cudaFree(D.tau_g); cudaFree(D.mu_g); cudaFree(D.R_vec); cudaFree(D.R_sca);
    cudaFree(D.t_vec); cudaFree(D.s_vec);
    cudaFree(D.wl_a); cudaFree(D.tau_a_g); cudaFree(D.dR_ms); cudaFree(D.t_rat); cudaFree(D.ds_atm);
}

int main(int argc, char** argv) {
    std::string l1b_path, l2_aop_path, l2_bgc_path, l2_iop_path;
    std::string bundle_path = "cache/pace_caos_bundle.bin";
    std::string out_path = "out/pace_caos.paceout";
    std::string dump_spec_path;
    std::string dump_spec_full_path;
    int stride = 1, max_iter = 12, batch_sz = 32768;
    bool use_vcal = true, standalone_l1b = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--l1b") l1b_path = next();
        else if (a == "--l2-aop") l2_aop_path = next();
        else if (a == "--l2-bgc") l2_bgc_path = next();
        else if (a == "--l2-iop") l2_iop_path = next();
        else if (a == "--bundle") bundle_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--dump-spec") dump_spec_path = next();
        else if (a == "--dump-spec-full") dump_spec_full_path = next();
        else if (a == "--stride") stride = atoi(next().c_str());
        else if (a == "--max-iter") max_iter = atoi(next().c_str());
        else if (a == "--batch") batch_sz = atoi(next().c_str());
        else if (a == "--no-vcal") use_vcal = false;
        else if (a == "--standalone-l1b") standalone_l1b = true;
    }
    if (l1b_path.empty()) {
        fprintf(stderr, "Usage: pace-swath-gpu --l1b PACE_L1B.nc [--l2-aop .. --l2-bgc .. --l2-iop ..] "
                        "[--standalone-l1b] [--stride 1] [--max-iter 8] [--out out.paceout]\n");
        return 1;
    }

    auto t_wall0 = std::chrono::steady_clock::now();
    HostBundle B;
    if (!load_host_bundle(bundle_path, B)) return 1;

    PaceGranuleData D;
    auto t_io0 = std::chrono::steady_clock::now();
    if (!load_pace_granule(l1b_path, l2_aop_path, l2_bgc_path, l2_iop_path,
                           B, stride, use_vcal, standalone_l1b, D)) return 1;
    double io_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_io0).count();
    printf("[IO] Loaded %d pixels (%u bands) in %.2f s\n", D.P, B.n_tot, io_s);
    if (D.P == 0) return 0;

    DevBundle dB = upload_bundle(B);
    DevIdxInfo idxI{};
    for (int i = 0; i < N_VAL_WL; ++i) idxI.val_idx[i] = B.val_band_idx[i];
    idxI.idx_442 = B.idx_442; idxI.idx_490 = B.idx_490;
    idxI.idx_510 = B.val_band_idx[9]; // 510 nm
    idxI.idx_555 = B.idx_555; idxI.idx_645 = B.idx_645;
    idxI.idx_670 = B.idx_670; idxI.idx_865 = B.idx_865;

    int Bmax = std::min(batch_sz, D.P);
    DevPixelIn*  d_pin  = nullptr;
    float*       d_rhot = nullptr;
    DevPixelOut* d_pout = nullptr;
    float*       d_fr_r = nullptr;
    float*       d_fr_m = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pin,  (size_t)Bmax * sizeof(DevPixelIn)));
    CUDA_CHECK(cudaMalloc(&d_rhot, (size_t)Bmax * B.n_tot * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pout, (size_t)Bmax * sizeof(DevPixelOut)));
    bool want_full_spec = !dump_spec_path.empty() || !dump_spec_full_path.empty();
    if (want_full_spec) {
        CUDA_CHECK(cudaMalloc(&d_fr_r, (size_t)Bmax * N_AOP * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fr_m, (size_t)Bmax * N_AOP * sizeof(float)));
    }

    std::vector<DevPixelIn>  h_pin(Bmax);
    std::vector<DevPixelOut> h_pout(Bmax);
    std::vector<PacePixelResult> results(D.P);
    std::vector<float> spec0_ret(N_AOP), spec0_mod(N_AOP);
    std::vector<float> batch_fr_r, batch_fr_m;
    FILE* f_spec_full = nullptr;
    if (!dump_spec_full_path.empty()) {
        batch_fr_r.resize((size_t)Bmax * N_AOP);
        batch_fr_m.resize((size_t)Bmax * N_AOP);
        f_spec_full = fopen(dump_spec_full_path.c_str(), "wb");
        if (f_spec_full) {
            uint32_t shdr[4] = { 0x50535043u, 1u, (uint32_t)D.P, (uint32_t)N_AOP }; // "PSPC"
            fwrite(shdr, 4, 4, f_spec_full);
            fwrite(B.wls.data(), 4, N_AOP, f_spec_full);
        }
    }

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    float gpu_ms_tot = 0.0f;

    for (int p0 = 0; p0 < D.P; p0 += Bmax) {
        int nb = std::min(Bmax, D.P - p0);
        for (int i = 0; i < nb; ++i) {
            h_pin[i] = { D.sza[p0 + i], D.vza[p0 + i], D.saa[p0 + i], D.vaa[p0 + i] };
        }
        CUDA_CHECK(cudaMemcpy(d_pin, h_pin.data(), (size_t)nb * sizeof(DevPixelIn), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rhot, D.rhot.data() + (size_t)p0 * B.n_tot,
                              (size_t)nb * B.n_tot * sizeof(float), cudaMemcpyHostToDevice));

        int n_blocks = (nb + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        bool batch_spec = (f_spec_full != nullptr) || (p0 == 0 && !dump_spec_path.empty());
        CUDA_CHECK(cudaEventRecord(ev0));
        pace_retrieve_kernel<<<n_blocks, WARPS_PER_BLOCK * 32>>>(
            dB, idxI, d_pin, d_rhot, d_pout,
            batch_spec ? d_fr_r : nullptr,
            batch_spec ? d_fr_m : nullptr,
            nb, max_iter
        );
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float bms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&bms, ev0, ev1));
        gpu_ms_tot += bms;

        CUDA_CHECK(cudaMemcpy(h_pout.data(), d_pout, (size_t)nb * sizeof(DevPixelOut), cudaMemcpyDeviceToHost));
        if (p0 == 0 && !dump_spec_path.empty()) {
            CUDA_CHECK(cudaMemcpy(spec0_ret.data(), d_fr_r, N_AOP * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(spec0_mod.data(), d_fr_m, N_AOP * sizeof(float), cudaMemcpyDeviceToHost));
        }
        if (f_spec_full) {
            CUDA_CHECK(cudaMemcpy(batch_fr_r.data(), d_fr_r, (size_t)nb * N_AOP * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(batch_fr_m.data(), d_fr_m, (size_t)nb * N_AOP * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < nb; ++i) {
                int p = p0 + i;
                int32_t sc[2] = { D.scan[p], D.col[p] };
                float ll[2] = { D.lat[p], D.lon[p] };
                fwrite(sc, 4, 2, f_spec_full);
                fwrite(ll, 4, 2, f_spec_full);
                fwrite(batch_fr_r.data() + (size_t)i * N_AOP, 4, N_AOP, f_spec_full);
                fwrite(batch_fr_m.data() + (size_t)i * N_AOP, 4, N_AOP, f_spec_full);
            }
        }

        for (int i = 0; i < nb; ++i) {
            int p = p0 + i;
            PacePixelResult& r = results[p];
            const DevPixelOut& o = h_pout[i];
            r.scan = D.scan[p]; r.col = D.col[p];
            r.lat = D.lat[p]; r.lon = D.lon[p];
            r.sza = D.sza[p]; r.vza = D.vza[p]; r.saa = D.saa[p]; r.vaa = D.vaa[p];
            r.rgb_r = o.rgb_r; r.rgb_g = o.rgb_g; r.rgb_b = o.rgb_b;
            r.chl_ocx = o.chl_ocx; r.chl_bio = o.chl_bio; r.f_micro = o.f_micro;
            r.aph_442 = o.aph_442; r.adg_442 = o.adg_442; r.bbp_442 = o.bbp_442;
            r.eta_bbp = o.eta_bbp; r.nflh = o.nflh; r.avw = o.avw;
            r.aot_550 = o.aot_550; r.aot_865 = o.aot_865; r.angstrom = o.angstrom;
            r.ssa_442 = o.ssa_442; r.f_glint = o.f_glint; r.du_oz = o.du_oz;
            r.pwv_cm = o.pwv_cm; r.rms_toa = o.rms_toa;
            r.n_iter = o.n_iter; r.converged = o.converged;
            memcpy(r.rrs_ret, o.rrs_ret, sizeof(o.rrs_ret));
            memcpy(r.rrs_mod, o.rrs_mod, sizeof(o.rrs_mod));
            r.l2_chl = D.l2_chl[p]; r.l2_aot865 = D.l2_aot865[p];
            r.l2_adg442 = D.l2_adg442[p]; r.l2_bbp442 = D.l2_bbp442[p]; r.l2_nflh = D.l2_nflh[p];
            memcpy(r.l2_rrs, D.l2_rrs.data() + (size_t)p * N_VAL_WL, N_VAL_WL * sizeof(float));
        }
        if ((p0 / Bmax) % 4 == 0 || p0 + nb >= D.P) {
            printf("\r  [GPU] %d / %d pixels (%.1f%%)", p0 + nb, D.P, 100.0 * (p0 + nb) / D.P);
            fflush(stdout);
        }
    }
    printf("\n");

    double gpu_s = gpu_ms_tot * 1e-3;
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    double tput = (gpu_s > 0.0) ? (D.P / gpu_s) : 0.0;
    printf("[DONE] %d pixels | GPU = %.2f s (%.3f ms/px, %.1f px/s) | Wall = %.2f s\n",
           D.P, gpu_s, 1e3 / std::max(tput, 1e-6), tput, wall_s);

    // Quick inline validation summary vs NASA L2
    if (D.has_l2) {
        double s_x = 0, s_y = 0, s_xx = 0, s_yy = 0, s_xy = 0, s_d2 = 0, s_rms = 0;
        int n_c = 0;
        double r442_sx = 0, r442_sy = 0, r442_sxx = 0, r442_syy = 0, r442_sxy = 0, r442_d2 = 0, r442_bias = 0;
        int n_r442 = 0;
        double a_sx = 0, a_sy = 0, a_sxx = 0, a_syy = 0, a_sxy = 0, a_bias = 0;
        int n_a = 0;
        for (const auto& r : results) {
            if (std::isfinite(r.rms_toa)) s_rms += r.rms_toa;
            if (std::isfinite(r.chl_ocx) && std::isfinite(r.l2_chl) && r.chl_ocx > 0.005f && r.l2_chl > 0.005f && r.rms_toa < 0.01f) {
                double lx = log10(r.chl_ocx), ly = log10(r.l2_chl);
                s_x += lx; s_y += ly; s_xx += lx * lx; s_yy += ly * ly; s_xy += lx * ly;
                s_d2 += (lx - ly) * (lx - ly); n_c++;
            }
            // Rrs(442) is val_idx 5
            if (std::isfinite(r.rrs_ret[5]) && std::isfinite(r.l2_rrs[5]) && r.rms_toa < 0.01f) {
                double x = r.rrs_ret[5], y = r.l2_rrs[5];
                r442_sx += x; r442_sy += y; r442_sxx += x * x; r442_syy += y * y; r442_sxy += x * y;
                r442_d2 += (x - y) * (x - y); r442_bias += (x - y); n_r442++;
            }
            if (std::isfinite(r.aot_865) && std::isfinite(r.l2_aot865) && r.l2_aot865 > 0.0f && r.rms_toa < 0.01f) {
                double x = r.aot_865, y = r.l2_aot865;
                a_sx += x; a_sy += y; a_sxx += x * x; a_syy += y * y; a_sxy += x * y;
                a_bias += (x - y); n_a++;
            }
        }
        auto corr = [](int n, double sx, double sy, double sxx, double syy, double sxy) {
            if (n < 3) return 0.0;
            double num = n * sxy - sx * sy;
            double den = sqrt(std::max(1e-18, (n * sxx - sx * sx) * (n * syy - sy * sy)));
            return num / den;
        };
        printf("[VAL vs NASA L2] log10(Chl) N=%d: r=%.4f rmse=%.3f dex | Rrs(442) N=%d: r=%.4f bias=%+.5f rmse=%.5f sr^-1 | AOT865 N=%d: r=%.4f bias=%+.4f | mean TOA RMS=%.5f\n",
               n_c, corr(n_c, s_x, s_y, s_xx, s_yy, s_xy), (n_c > 0 ? sqrt(s_d2 / n_c) : 0.0),
               n_r442, corr(n_r442, r442_sx, r442_sy, r442_sxx, r442_syy, r442_sxy),
               (n_r442 > 0 ? r442_bias / n_r442 : 0.0), (n_r442 > 0 ? sqrt(r442_d2 / n_r442) : 0.0),
               n_a, corr(n_a, a_sx, a_sy, a_sxx, a_syy, a_sxy), (n_a > 0 ? a_bias / n_a : 0.0),
               s_rms / std::max(1, D.P));
    }

    if (!dump_spec_path.empty()) {
        FILE* sf = fopen(dump_spec_path.c_str(), "w");
        if (sf) {
            fprintf(sf, "wl_nm,rhot_meas,rrs_ret,rrs_mod\n");
            for (int k = 0; k < N_AOP; ++k) {
                fprintf(sf, "%.2f,%.6f,%.6f,%.6f\n", B.wls[k], D.rhot[k], spec0_ret[k], spec0_mod[k]);
            }
            fclose(sf);
            printf("[SPEC] Wrote pixel 0 full 172-band spectrum to %s\n", dump_spec_path.c_str());
        }
    }

    PaceOutHeader hdr{};
    hdr.magic = PACEOUT_MAGIC; hdr.version = 1;
    hdr.P_total = (uint32_t)D.P; hdr.n_scan = (uint32_t)D.n_scan; hdr.n_col = (uint32_t)D.n_col;
    hdr.n_val_wl = N_VAL_WL; hdr.has_l2 = D.has_l2 ? 1u : 0u;
    hdr.elapsed_gpu_s = (float)gpu_s; hdr.elapsed_wall_s = (float)wall_s; hdr.throughput_px_s = (float)tput;
    write_paceout(out_path, hdr, results);

    if (f_spec_full) {
        fclose(f_spec_full);
        printf("[SPEC-FULL] Wrote %d pixels x %d bands to %s\n", D.P, N_AOP, dump_spec_full_path.c_str());
    }
    if (d_fr_r) cudaFree(d_fr_r);
    if (d_fr_m) cudaFree(d_fr_m);
    cudaFree(d_pin); cudaFree(d_rhot); cudaFree(d_pout);
    free_bundle(dB);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}
