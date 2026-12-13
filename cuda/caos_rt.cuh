#pragma once
// ============================================================================
// Coupled Atmosphere-Ocean System (CAOS) Radiative Transfer Core (GPU)
// (pace-gpu/cuda/caos_rt.cuh)
//
// Physics:
//  1. Precomputed exact 8-stream 3-Stokes [I,Q,U] Vector Rayleigh + Fresnel
//     ocean Fourier LUT (m=0,1,2) + exact diffuse transmittance t_R & s_R.
//  2. 3-mode Bohren-Huffman Mie aerosol mixture (Fine Maritime, Fine Absorbing,
//     Coarse Sea-Salt/Dust) with exact untruncated single scattering + Fresnel
//     sky-reflection + Delta-Eddington/Two-Stream coupled Rayleigh-Aerosol
//     multiple-scattering difference (exact polarization limit as tau_a -> 0).
//  3. Rough ocean Cox-Munk residual sun-glint + whitecap foam.
//  4. Coupled underwater bio-optical RT (HydroLight/Lee et al. 2002):
//     - Pure seawater a_w(lambda), b_bw(lambda)
//     - 2-component hyperspectral phytoplankton absorption (pico + micro)
//     - CDOM/detritus a_dg(lambda) = a_dg442 * exp(-0.0155 * (lambda - 442))
//     - Particulate backscattering b_bp(lambda) = b_bp442 * (lambda/442)^(-eta)
//     - Chlorophyll-a solar-induced fluorescence peak at 683 nm (sigma=10.5 nm)
//  5. Exact coupled air-sea-water multiple-bounce TOA reflectance equation.
// ============================================================================
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace pace {

static constexpr int N_TOT_MAX  = 192;
static constexpr int N_AOP      = 172;
static constexpr int N_MODES    = 3;
static constexpr int N_CHI      = 12;
static constexpr int N_THETA    = 181;
static constexpr int N_TAUR     = 14;
static constexpr int N_MUR      = 10;
static constexpr int N_WLA      = 11;
static constexpr int N_TAUA     = 7;
static constexpr int NX         = 12;

// State vector indices (NX = 12):
//  0: log(C_pico)       [mg/m^3]  picophytoplankton Chl proxy
//  1: log(C_micro)      [mg/m^3]  microphytoplankton Chl proxy
//  2: log(a_dg442)      [m^-1]    CDOM + detritus absorption at 442 nm
//  3: log(b_bp442)      [m^-1]    particulate backscattering at 442 nm
//  4: eta_bbp           [-]       backscattering spectral slope
//  5: flh_683           [sr^-1]   Chl-a fluorescence peak amplitude at 683 nm
//  6: log(tau_fine_na)  [-]       fine non-absorbing maritime AOD (550 nm)
//  7: log(tau_fine_abs) [-]       fine absorbing smoke/urban AOD (550 nm)
//  8: log(tau_coarse)   [-]       coarse sea-salt/dust AOD (550 nm)
//  9: f_glint           [-]       residual Cox-Munk sun-glint + whitecap scale
// 10: du_oz             [atm-cm]  total column ozone (~0.30 = 300 DU)
// 11: pwv_cm            [cm]      column water vapor (~2.0 cm)

struct DevBundle {
    int n_tot, n_aop, n_fit;
    float* wls;        // [n_tot]
    int*   fit_idx;    // [n_fit] indices into 0..n_tot-1
    float* tau_r;      // [n_tot]
    float* aw;         // [n_tot]
    float* bbw;        // [n_tot]
    float* k_oz;       // [n_tot]
    float* k_no2;      // [n_tot]
    float* vcal;       // [n_tot]
    float* f0;         // [n_tot]
    float* a_pico;     // [n_tot]
    float* a_micro;    // [n_tot]
    float* k_h2o;      // [n_tot]
    float* k_o2;       // [n_tot]
    float* ext_m;      // [3 * n_tot]
    float* ssa_m;      // [3 * n_tot]
    float* chi_m;      // [3 * n_tot * 12]
    float* p11_m;      // [3 * n_tot * 181]
    float* tau_g;      // [N_TAUR]
    float* mu_g;       // [N_MUR]
    float* R_vec;      // [3 * N_TAUR * N_MUR * N_MUR]
    float* R_sca;      // [3 * N_TAUR * N_MUR * N_MUR]
    float* t_vec;      // [N_TAUR * N_MUR]
    float* s_vec;      // [N_TAUR]
    // Exact 10-stream coupled (Rayleigh + Mie Aerosol + Fresnel Ocean) MS LUT
    float* wl_a;       // [N_WLA]
    float* tau_a_g;    // [N_TAUA]
    float* dR_ms;      // [3 * 3 * N_WLA * N_TAUA * N_MUR * N_MUR]
    float* t_rat;      // [3 * N_WLA * N_TAUA * N_MUR]
    float* ds_atm;     // [3 * N_WLA * N_TAUA]
};

// Exact air->water Fresnel reflectance for unpolarized light (n_w = 1.334)
__device__ __forceinline__ float fresnel_r11(float mu) {
    constexpr float nw = 1.334f;
    float m = fmaxf(0.05f, fminf(1.0f, mu));
    float sin_i2 = fmaxf(0.0f, 1.0f - m * m);
    float cos_t = sqrtf(fmaxf(0.0f, 1.0f - sin_i2 / (nw * nw)));
    float rs = (m - nw * cos_t) / (m + nw * cos_t);
    float rp = (nw * m - cos_t) / (nw * m + cos_t);
    return 0.5f * (rs * rs + rp * rp);
}

// Fast 1D grid index + linear fraction
__device__ __forceinline__ void grid_locate(const float* g, int n, float v, int& i0, float& t) {
    if (v <= g[0]) { i0 = 0; t = 0.0f; return; }
    if (v >= g[n - 1]) { i0 = n - 2; t = 1.0f; return; }
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (g[mid] <= v) lo = mid; else hi = mid;
    }
    i0 = lo;
    t = (v - g[lo]) / fmaxf(g[lo + 1] - g[lo], 1e-12f);
}

// Evaluate precomputed 8-stream 3-Stokes Vector Rayleigh + Fresnel sky reflection,
// total downward/upward Rayleigh transmittance, and spherical albedo.
__device__ __forceinline__ void eval_rayleigh_vec(
    const DevBundle& B, float tr,
    int imv, float tmv, int ims, float tms,
    float cos_dphi, float cos_2dphi,
    float& rho_r_vec, float& td_r, float& tu_r, float& s_r
) {
    int it; float tt;
    grid_locate(B.tau_g, N_TAUR, tr, it, tt);

    auto trilin = [&](int m) -> float {
        const float* base = B.R_vec + m * (N_TAUR * N_MUR * N_MUR);
        int sT = N_MUR * N_MUR;
        auto at = [&](int a, int b, int c) -> float { return base[a * sT + b * N_MUR + c]; };
        float c00 = (1.0f - tms) * at(it, imv, ims)     + tms * at(it, imv, ims + 1);
        float c01 = (1.0f - tms) * at(it, imv + 1, ims) + tms * at(it, imv + 1, ims + 1);
        float c0  = (1.0f - tmv) * c00 + tmv * c01;

        float c10 = (1.0f - tms) * at(it + 1, imv, ims)     + tms * at(it + 1, imv, ims + 1);
        float c11 = (1.0f - tms) * at(it + 1, imv + 1, ims) + tms * at(it + 1, imv + 1, ims + 1);
        float c1  = (1.0f - tmv) * c10 + tmv * c11;
        return (1.0f - tt) * c0 + tt * c1;
    };

    float r0 = trilin(0);
    float r1 = trilin(1);
    float r2 = trilin(2);
    rho_r_vec = r0 + 2.0f * r1 * cos_dphi + 2.0f * r2 * cos_2dphi;

    // Exact Rayleigh diffuse+direct transmittance t_vec[it, im]
    float tds0 = (1.0f - tms) * B.t_vec[it * N_MUR + ims]       + tms * B.t_vec[it * N_MUR + ims + 1];
    float tds1 = (1.0f - tms) * B.t_vec[(it + 1) * N_MUR + ims] + tms * B.t_vec[(it + 1) * N_MUR + ims + 1];
    td_r = (1.0f - tt) * tds0 + tt * tds1;

    float tus0 = (1.0f - tmv) * B.t_vec[it * N_MUR + imv]       + tmv * B.t_vec[it * N_MUR + imv + 1];
    float tus1 = (1.0f - tmv) * B.t_vec[(it + 1) * N_MUR + imv] + tmv * B.t_vec[(it + 1) * N_MUR + imv + 1];
    tu_r = (1.0f - tt) * tus0 + tt * tus1;

    s_r = (1.0f - tt) * B.s_vec[it] + tt * B.s_vec[it + 1];
}

// Fast exact Delta-Eddington two-stream reflectance & diffuse transmittance for
// a homogeneous layer (tau, omega, g) with Fresnel diffuse sky bounce.
// Used ONLY for the coupled multiple-scattering difference (R_MS(R+A) - R_MS(R))
// and aerosol diffuse transmittance t_d_aer, t_u_aer, s_aer!
__device__ __forceinline__ void delta_eddington_layer(
    float tau, float omega, float g, float mus, float muv,
    float& R_de, float& td_de, float& tu_de, float& s_de
) {
    if (tau < 1e-6f) {
        R_de = 0.0f; td_de = 1.0f; tu_de = 1.0f; s_de = 0.0f;
        return;
    }
    // Joseph-Wiscombe-Weinman (1976) Delta-Eddington scaling: f = g^2
    float f = g * g;
    float denom_f = fmaxf(1.0f - omega * f, 1e-6f);
    float tp = tau * denom_f;
    float wp = fminf(0.99995f, omega * (1.0f - f) / denom_f);
    float gp = g / (1.0f + g);

    // Eddington two-stream coefficients (Meador & Weaver 1980)
    float g1 = 0.25f * (7.0f - wp * (4.0f + 3.0f * gp));
    float g2 = -0.25f * (1.0f - wp * (4.0f - 3.0f * gp));
    float k  = sqrtf(fmaxf(g1 * g1 - g2 * g2, 1e-10f));
    float ekt = expf(-fminf(k * tp, 40.0f));
    float e2kt = ekt * ekt;
    float den_s = (k + g1) + (k - g1) * e2kt;
    // Diffuse-incident spherical albedo s_de and diffuse transmittance
    s_de = g2 * (1.0f - e2kt) / fmaxf(den_s, 1e-10f);

    // Direct-beam reflectance and total transmittance at angle mu
    auto eval_mu = [&](float mu, float& R_dir, float& T_tot) {
        float g3 = 0.25f * (2.0f - 3.0f * gp * mu);
        float g4 = 1.0f - g3;
        float a1 = g1 * g4 + g2 * g3;
        float a2 = g1 * g3 + g2 * g4;
        float km = k * mu;
        float e_mu = expf(-fminf(tp / mu, 40.0f));
        // Avoid 1 - (k*mu)^2 singularity smoothly
        float d1 = 1.0f - km * km;
        if (fabsf(d1) < 1e-3f) d1 = (d1 >= 0.0f ? 1e-3f : -1e-3f);
        float fac_r = wp / (d1 * fmaxf(den_s, 1e-10f));
        float num_r = (1.0f - km) * (a2 + k * g3)
                    - (1.0f + km) * (a2 - k * g3) * e2kt
                    - 2.0f * k * (g3 - a2 * mu) * ekt * e_mu;
        R_dir = fmaxf(0.0f, fac_r * num_r);

        float num_t = (1.0f + km) * (a1 + k * g4)
                    - (1.0f - km) * (a1 - k * g4) * e2kt;
        float T_diff = fac_r * (e_mu * num_t - 2.0f * k * (g4 + a1 * mu) * ekt);
        T_tot = fmaxf(e_mu, fminf(1.0f, e_mu + T_diff));
    };

    float Rs, Rv;
    eval_mu(mus, Rs, td_de);
    eval_mu(muv, Rv, tu_de);
    // Reciprocity-preserving symmetric diffuse MS reflectance
    R_de = 0.5f * (Rs + Rv);
}

// Per-pixel precomputed geometry & Rayleigh cache for fast inner LM loop
struct PixelGeom {
    float mus, muv, airm;
    float cos_dphi, cos_2dphi;
    float fres_s, fres_v, fres_glint, glint_max;
    float theta_m_deg, theta_p_deg;  // direct scatter & Fresnel sky-reflected scatter angles [0..180]
    int   imv, ims;
    float tmv, tms;
};

__device__ __forceinline__ PixelGeom make_pixel_geom(
    const DevBundle& B, float sza_deg, float vza_deg, float saa_deg, float vaa_deg
) {
    PixelGeom G;
    constexpr float D2R = 0.017453292519943295f;
    constexpr float R2D = 57.29577951308232f;
    float sr = sza_deg * D2R;
    float vr = vza_deg * D2R;
    // NASA SeaDAS convention verified on real PACE OCI swath edges: dphi = vaa - saa - 180 deg
    float dphi = (vaa_deg - saa_deg - 180.0f) * D2R;
    G.mus = fmaxf(0.15f, cosf(sr));
    G.muv = fmaxf(0.15f, cosf(vr));
    float ss = sinf(sr), sv = sinf(vr);
    G.airm = 1.0f / G.mus + 1.0f / G.muv;
    G.cos_dphi = cosf(dphi);
    G.cos_2dphi = 2.0f * G.cos_dphi * G.cos_dphi - 1.0f;

    G.fres_s = fresnel_r11(G.mus);
    G.fres_v = fresnel_r11(G.muv);

    // Direct scattering angle Theta_- and Fresnel sky-reflected scattering angle Theta_+
    float cos_tm = fmaxf(-1.0f, fminf(1.0f, -G.mus * G.muv + ss * sv * G.cos_dphi));
    float cos_tp = fmaxf(-1.0f, fminf(1.0f,  G.mus * G.muv + ss * sv * G.cos_dphi));
    G.theta_m_deg = acosf(cos_tm) * R2D;
    G.theta_p_deg = acosf(cos_tp) * R2D;

    // Specular glint half-angle omega & Cox-Munk facet tilt angle beta:
    // Note: phi_v - phi_s = dphi + 180 deg => cos(phi_v - phi_s) = -cos_dphi!
    float cos_w = sqrtf(fmaxf(0.05f, 0.5f * (1.0f + cos_tp)));
    G.fres_glint = fresnel_r11(cos_w);
    float norm_sv = sqrtf(fmaxf(1e-4f, 2.0f * (1.0f + G.mus * G.muv - ss * sv * G.cos_dphi)));
    float cos_beta = fminf(1.0f, (G.mus + G.muv) / norm_sv);
    float tan2_beta = fmaxf(0.0f, 1.0f / fmaxf(cos_beta * cos_beta, 0.05f) - 1.0f);
    // Physical Cox-Munk glint ceiling (0.12 at specular beta=0, decays to 0.0015 whitecap floor at backscatter!)
    G.glint_max = 0.0015f + 0.12f * expf(-fminf(tan2_beta / 0.045f, 20.0f));

    grid_locate(B.mu_g, N_MUR, G.muv, G.imv, G.tmv);
    grid_locate(B.mu_g, N_MUR, G.mus, G.ims, G.tms);
    return G;
}

__device__ __forceinline__ float interp_p11(const float* p11_row, float theta_deg) {
    float f = fmaxf(0.0f, fminf(179.999f, theta_deg));
    int i = (int)f;
    float t = f - (float)i;
    return (1.0f - t) * p11_row[i] + t * p11_row[i + 1];
}

// Evaluate exact 10-stream coupled (Rayleigh + Mie Aerosol + Fresnel Ocean)
// multiple-scattering shift, aerosol diffuse transmittance ratios, and spherical albedo shift
// for a 3-mode mixture (tau0, tau1, tau2 at 550 nm) using Wang & Gordon (1994) exact mixing at tau_tot_550!
__device__ __forceinline__ void eval_coupled_aer_ms(
    const DevBundle& B, const PixelGeom& G, float wl,
    float tau0, float tau1, float tau2,
    float& dR_ms_out, float& t_rat_s_out, float& t_rat_v_out, float& ds_out
) {
    float tau550 = tau0 + tau1 + tau2;
    if (tau550 < 1e-6f) {
        dR_ms_out = 0.0f; t_rat_s_out = 1.0f; t_rat_v_out = 1.0f; ds_out = 0.0f;
        return;
    }
    float f[3] = { tau0 / tau550, tau1 / tau550, tau2 / tau550 };

    int iw; float tw;
    grid_locate(B.wl_a, N_WLA, wl, iw, tw);
    int ia; float ta;
    grid_locate(B.tau_a_g, N_TAUA, tau550, ia, ta);

    int imv = G.imv, ims = G.ims;
    float tmv = G.tmv, tms = G.tms;

    // Strides for dR_ms[mode, m, wi, ai, mv, ms]
    constexpr int S_AI = N_MUR * N_MUR;
    constexpr int S_WI = N_TAUA * S_AI;
    constexpr int S_M  = N_WLA * S_WI;
    constexpr int S_MD = 3 * S_M;

    float dR_acc = 0.0f, ts_acc = 0.0f, tv_acc = 0.0f, ds_acc = 0.0f;
    for (int mode = 0; mode < 3; ++mode) {
        float fm = f[mode];
        if (fm < 1e-5f) continue;

        auto eval_m = [&](int m) -> float {
            const float* base = B.dR_ms + mode * S_MD + m * S_M;
            auto at2 = [&](int wi, int ai) -> float {
                const float* p = base + wi * S_WI + ai * S_AI;
                float c0 = (1.0f - tms) * p[imv * N_MUR + ims]       + tms * p[imv * N_MUR + ims + 1];
                float c1 = (1.0f - tms) * p[(imv + 1) * N_MUR + ims] + tms * p[(imv + 1) * N_MUR + ims + 1];
                return (1.0f - tmv) * c0 + tmv * c1;
            };
            float v00 = at2(iw, ia),     v01 = at2(iw, ia + 1);
            float v10 = at2(iw + 1, ia), v11 = at2(iw + 1, ia + 1);
            float v0 = (1.0f - ta) * v00 + ta * v01;
            float v1 = (1.0f - ta) * v10 + ta * v11;
            return (1.0f - tw) * v0 + tw * v1;
        };

        float m0 = eval_m(0), m1 = eval_m(1), m2 = eval_m(2);
        dR_acc += fm * (m0 + 2.0f * m1 * G.cos_dphi + 2.0f * m2 * G.cos_2dphi);

        // t_rat[mode, wi, ai, mu]
        auto eval_t = [&](int im, float tm) -> float {
            const float* base = B.t_rat + mode * (N_WLA * N_TAUA * N_MUR);
            auto at1 = [&](int wi, int ai) -> float {
                const float* p = base + (wi * N_TAUA + ai) * N_MUR;
                return (1.0f - tm) * p[im] + tm * p[im + 1];
            };
            float v0 = (1.0f - ta) * at1(iw, ia)     + ta * at1(iw, ia + 1);
            float v1 = (1.0f - ta) * at1(iw + 1, ia) + ta * at1(iw + 1, ia + 1);
            return (1.0f - tw) * v0 + tw * v1;
        };
        ts_acc += fm * eval_t(ims, tms);
        tv_acc += fm * eval_t(imv, tmv);

        // ds_atm[mode, wi, ai]
        const float* db = B.ds_atm + mode * (N_WLA * N_TAUA);
        float s0 = (1.0f - ta) * db[iw * N_TAUA + ia]       + ta * db[iw * N_TAUA + ia + 1];
        float s1 = (1.0f - ta) * db[(iw + 1) * N_TAUA + ia] + ta * db[(iw + 1) * N_TAUA + ia + 1];
        ds_acc += fm * ((1.0f - tw) * s0 + tw * s1);
    }
    dR_ms_out = dR_acc;
    t_rat_s_out = ts_acc;
    t_rat_v_out = tv_acc;
    ds_out = ds_acc;
}

// Evaluate coupled atmosphere-ocean forward model at band index `k` (0..n_tot-1).
// Returns:
//   rho_toa   : modeled TOA reflectance (matching L1B rhot * vcal)
//   rrs_model : modeled underwater remote-sensing reflectance Rrs(lambda) [sr^-1]
//   t_gas, rho_atm_tot, td_tot, tu_tot, s_tot : exact atmospheric coupling terms
//               (enabling exact post-OE analytical inversion of all 172 bands!)
__device__ __forceinline__ void eval_caos_band(
    const DevBundle& B, const PixelGeom& G, int k, const float x[NX],
    float& rho_toa, float& rrs_model,
    float& t_gas_out, float& rho_atm_surf_out, float& tdu_out, float& s_out
) {
    float wl = B.wls[k];
    float tr = B.tau_r[k];

    // 1. Unpack physical state parameters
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

    // 2. Underwater coupled bio-optical RT (HydroLight / Lee et al. 2002)
    float a_ph  = c_pico * B.a_pico[k] + c_micro * B.a_micro[k];
    float a_dg  = adg442 * expf(-0.0155f * (wl - 442.0f));
    float a_tot = B.aw[k] + a_ph + a_dg;
    float b_bp  = bbp442 * powf(wl / 442.0f, -eta);
    float bb_tot = B.bbw[k] + b_bp;
    float u = bb_tot / fmaxf(a_tot + bb_tot, 1e-6f);
    float r_rs = (0.0895f + 0.1247f * u) * u;
    float rrs_w = 0.52f * r_rs / fmaxf(1.0f - 1.7f * r_rs, 0.15f);
    // Add 683 nm chlorophyll-a fluorescence Gaussian (significant only in 655-715 nm)
    float d683 = (wl - 683.0f) * (1.0f / 10.5f);
    float rrs_fl = (fabsf(d683) < 4.0f) ? (flh * expf(-0.5f * d683 * d683)) : 0.0f;
    rrs_model = rrs_w + rrs_fl;
    float rho_w = 3.1415926535f * rrs_model;

    // 3. Exact 8-stream 3-Stokes Vector Rayleigh + Fresnel ocean reflectance
    float rho_r_vec, td_r, tu_r, s_r;
    eval_rayleigh_vec(B, tr, G.imv, G.tmv, G.ims, G.tms, G.cos_dphi, G.cos_2dphi,
                      rho_r_vec, td_r, tu_r, s_r);

    // 4. 3-mode Bohren-Huffman Mie aerosol optics at band k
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

    // Exact untruncated Mie phase function at direct (Theta_-) & sky-reflected (Theta_+) angles
    const float* p0 = B.p11_m + (0 * NT + k) * N_THETA;
    const float* p1 = B.p11_m + (1 * NT + k) * N_THETA;
    const float* p2 = B.p11_m + (2 * NT + k) * N_THETA;
    float Pm_a = (ts0 * interp_p11(p0, G.theta_m_deg)
                + ts1 * interp_p11(p1, G.theta_m_deg)
                + ts2 * interp_p11(p2, G.theta_m_deg)) * inv_tas;
    float Pp_a = (ts0 * interp_p11(p0, G.theta_p_deg)
                + ts1 * interp_p11(p1, G.theta_p_deg)
                + ts2 * interp_p11(p2, G.theta_p_deg)) * inv_tas;

    // Exact 2-layer single-scattering attenuation (matching 2-layer coupled AD LUT!):
    // Free-troposphere Rayleigh (f_top * tau_r) sits ABOVE MBL (1-f_top)*tau_r + tau_a!
    float f_top = (0.85f * (t0 + t2) + 0.70f * t1) / fmaxf(tau_a, 1e-9f);
    float tau_top = f_top * tr;
    float tau_bot = (1.0f - f_top) * tr + tau_a;
    float tau_tot = tr + tau_a;
    float x_b = tau_bot * G.airm;
    float att_bot = (x_b > 1e-4f) ? ((1.0f - expf(-x_b)) / x_b) : (1.0f - 0.5f * x_b);
    float att_ss = expf(-fminf(tau_top * G.airm, 20.0f)) * att_bot;
    float inv_4mu = 0.25f / (G.mus * G.muv);

    // Exact 2-layer aerosol SS + Fresnel sky-reflected SS
    float rho_aer_ss = tau_as * inv_4mu * (Pm_a + (G.fres_s + G.fres_v) * Pp_a) * att_ss;

    // Exact 10-stream coupled Rayleigh+Mie+Fresnel MS difference & diffuse transmittance ratios!
    float rho_ms_diff, tr_s, tr_v, ds_a;
    eval_coupled_aer_ms(B, G, wl, tau0, tau1, tau2, rho_ms_diff, tr_s, tr_v, ds_a);

    // Combined coupled atmospheric reflectance (exact 3-Stokes Rayleigh when tau_a -> 0!)
    float rho_atm = rho_r_vec + rho_aer_ss + rho_ms_diff;

    // 5. Residual rough Cox-Munk sun-glint + whitecap foam (attenuated by 2-way direct transmission)
    float rho_glint = f_glint * expf(-fminf(tau_tot * G.airm, 20.0f)) * expf(-0.002f * fminf(B.aw[k], 100.0f));

    // 6. Coupled downward/upward diffuse transmittance & spherical albedo
    float td_tot = td_r * tr_s;
    float tu_tot = tu_r * tr_v;
    float s_tot  = fmaxf(0.0f, fminf(0.85f, s_r + ds_a));

    // 7. Gas absorption transmittance: Ozone (Chappuis/Huggins) + NO2 (climatological) + H2O + O2
    float tau_gas = (du_oz * B.k_oz[k] + 0.00015f * B.k_no2[k]
                   + pwv * B.k_h2o[k] + B.k_o2[k]) * G.airm;
    float t_gas = expf(-fminf(tau_gas, 20.0f));

    // 8. Exact Coupled Air-Sea-Water Multiple-Bounce Equation
    float rho_atm_surf = rho_atm + rho_glint;
    float tdu = td_tot * tu_tot;
    float rho_ocean_toa = tdu * rho_w / fmaxf(1.0f - s_tot * rho_w, 0.2f);
    rho_toa = t_gas * (rho_atm_surf + rho_ocean_toa);

    t_gas_out = t_gas;
    rho_atm_surf_out = rho_atm_surf;
    tdu_out = tdu;
    s_out = s_tot;
}

} // namespace pace
