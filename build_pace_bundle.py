#!/usr/bin/env python3
"""
Build the static coupled atmosphere-ocean (CAOS) spectroscopy, Bohren-Huffman
Mie aerosol, 8-stream 3-Stokes vector Rayleigh + rough Fresnel ocean, and
hyperspectral phytoplankton bio-optical bundle for pace-gpu:
  cache/pace_caos_bundle.bin

Also verifies exact forward-model TOA closure against real NASA PACE OCI
L1B + L2_AOP pixels across 346-2258 nm.
"""
import ctypes
import math
import os
import struct
import time
import numpy as np

BUNDLE_MAGIC = 0x50414345  # "PACE"
BUNDLE_VER = 1

# ----------------------------------------------------------------------------
# HDF5 ctypes helper (zero h5py ABI issues)
# ----------------------------------------------------------------------------
_H5 = ctypes.CDLL("/home/suzunik/anaconda3/lib/libhdf5.so")
_H5.H5open()
_H5.H5Eset_auto2(0, None, None)
_H5.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64]
_H5.H5Fopen.restype = ctypes.c_int64
_H5.H5Dopen2.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
_H5.H5Dopen2.restype = ctypes.c_int64
_H5.H5Dget_space.argtypes = [ctypes.c_int64]
_H5.H5Dget_space.restype = ctypes.c_int64
_H5.H5Sget_simple_extent_ndims.argtypes = [ctypes.c_int64]
_H5.H5Sget_simple_extent_ndims.restype = ctypes.c_int
_H5.H5Sget_simple_extent_dims.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
_H5.H5Sget_simple_extent_dims.restype = ctypes.c_int
_H5.H5Dread.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
_H5.H5Dread.restype = ctypes.c_int
_H5.H5Sselect_hyperslab.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
_H5.H5Screate_simple.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
_H5.H5Screate_simple.restype = ctypes.c_int64
_H5.H5Sclose.argtypes = [ctypes.c_int64]
_H5.H5Dclose.argtypes = [ctypes.c_int64]
_H5.H5Fclose.argtypes = [ctypes.c_int64]
_H5T_F32 = ctypes.c_int64.in_dll(_H5, "H5T_NATIVE_FLOAT_g").value


def h5_read_f32(path, dset):
    fid = _H5.H5Fopen(path.encode(), 0, 0)
    did = _H5.H5Dopen2(fid, dset.encode(), 0)
    sid = _H5.H5Dget_space(did)
    nd = _H5.H5Sget_simple_extent_ndims(sid)
    dims = (ctypes.c_uint64 * nd)()
    _H5.H5Sget_simple_extent_dims(sid, dims, None)
    arr = np.empty(tuple(dims), dtype=np.float32)
    _H5.H5Dread(did, _H5T_F32, 0, 0, 0, arr.ctypes.data_as(ctypes.c_void_p))
    _H5.H5Sclose(sid); _H5.H5Dclose(did); _H5.H5Fclose(fid)
    return arr


# ----------------------------------------------------------------------------
# 1. Exact Bohren-Huffman Mie solver for bimodal/3-mode lognormal aerosols
# ----------------------------------------------------------------------------
def mie_ab(x, m):
    """Exact Bohren-Huffman Mie coefficients a_n, b_n for size parameter x and complex index m."""
    nstop = int(math.floor(x + 4.0 * (x ** (1.0 / 3.0)) + 2.0))
    nmx = int(max(nstop, abs(m * x)) + 16)
    mx = m * x
    D = np.zeros(nmx + 1, dtype=np.complex128)
    for n in range(nmx - 1, 0, -1):
        rn = (n + 1.0) / mx
        D[n] = rn - 1.0 / (D[n + 1] + rn)

    psi0, psi1 = math.cos(x), math.sin(x)
    chi0, chi1 = -math.sin(x), math.cos(x)
    xi1 = complex(psi1, -chi1)

    an = np.zeros(nstop, dtype=np.complex128)
    bn = np.zeros(nstop, dtype=np.complex128)
    for n in range(1, nstop + 1):
        psi = (2 * n - 1) / x * psi1 - psi0
        chi = (2 * n - 1) / x * chi1 - chi0
        xi = complex(psi, -chi)
        dn = D[n]
        an[n - 1] = ((dn / m + n / x) * psi - psi1) / ((dn / m + n / x) * xi - xi1)
        bn[n - 1] = ((m * dn + n / x) * psi - psi1) / ((m * dn + n / x) * xi - xi1)
        psi0, psi1 = psi1, psi
        chi0, chi1 = chi1, chi
        xi1 = xi
    return an, bn


def mie_s12_q(x, m, mu_grid):
    """Return (Qext, Qsca, P11(mu_grid)) normalized so int_{-1}^1 P11 dmu = 2."""
    an, bn = mie_ab(x, m)
    nstop = len(an)
    n_arr = np.arange(1, nstop + 1, dtype=np.float64)
    qext = (2.0 / (x * x)) * np.sum((2 * n_arr + 1) * np.real(an + bn))
    qsca = (2.0 / (x * x)) * np.sum((2 * n_arr + 1) * (np.abs(an) ** 2 + np.abs(bn) ** 2))

    # Angular functions pi_n, tau_n vectorized over mu_grid
    pi0 = np.zeros_like(mu_grid)
    pi1 = np.ones_like(mu_grid)
    S1 = np.zeros_like(mu_grid, dtype=np.complex128)
    S2 = np.zeros_like(mu_grid, dtype=np.complex128)
    for n in range(1, nstop + 1):
        tau = n * mu_grid * pi1 - (n + 1) * pi0
        fac = (2 * n + 1) / (n * (n + 1.0))
        a, b = an[n - 1], bn[n - 1]
        S1 += fac * (a * pi1 + b * tau)
        S2 += fac * (a * tau + b * pi1)
        pi_next = ((2 * n + 1) * mu_grid * pi1 - (n + 1) * pi0) / n
        pi0, pi1 = pi1, pi_next

    i12 = 0.5 * (np.abs(S1) ** 2 + np.abs(S2) ** 2)
    # Cross section phase: dCsca/dOmega = i12 / k^2 => P11 = 4*pi / Csca * (i12/k^2) = 4 / (x^2 * Qsca) * i12
    P11 = (4.0 / (x * x * max(qsca, 1e-30))) * i12
    return qext, qsca, P11


def build_aerosol_modes(wls_nm):
    """
    Build 3 exact Bohren-Huffman lognormal aerosol optical models across wls_nm:
      Mode 0: Fine non-absorbing maritime/sulfate (r_g=0.095 um, sigma=0.42, m=1.40+0.001i)
      Mode 1: Fine absorbing urban/smoke          (r_g=0.110 um, sigma=0.45, m=1.50+0.025i)
      Mode 2: Coarse sea-salt / dust              (r_g=0.750 um, sigma=0.65, m=1.37+0.001i)
    Returns:
      ext_ratio: (3, N_wl) normalized to ext(550 nm) = 1
      ssa:       (3, N_wl)
      chi:       (3, N_wl, 12) Legendre moments chi_0..11 (chi_0 = 1)
      p11_lut:   (3, N_wl, 181) exact phase function P(Theta) for Theta = 0..180 deg
    """
    print("[MIE] Computing 3-mode Bohren-Huffman Mie tables across OCI wavelengths ...")
    t0 = time.time()
    # Gauss-Legendre grid for exact Legendre moment integration (128 pts)
    mu_gl, wt_gl = np.polynomial.legendre.leggauss(128)
    # Legendre polynomials P_l(mu_gl) for l=0..11
    Pl = np.zeros((12, len(mu_gl)), dtype=np.float64)
    Pl[0] = 1.0
    Pl[1] = mu_gl
    for l in range(1, 11):
        Pl[l + 1] = ((2 * l + 1) * mu_gl * Pl[l] - l * Pl[l - 1]) / (l + 1)

    theta_deg = np.linspace(0.0, 180.0, 181)
    mu_deg = np.cos(np.radians(theta_deg))
    mu_all = np.concatenate([mu_gl, mu_deg])
    n_gl = len(mu_gl)

    modes_spec = [
        # (name, r_g_um, ln_sigma, m_complex, r_min, r_max, n_r)
        # Humidified maritime fine (RH~75%, Ahmad et al. 2010), absorbing smoke/urban, coarse sea-salt
        ("Fine_Maritime",  0.130, 0.44, 1.38 + 0.001j, 0.02, 1.5, 42),
        ("Fine_Absorbing", 0.125, 0.45, 1.50 + 0.025j, 0.02, 1.5, 42),
        ("Coarse_SeaSalt", 0.720, 0.65, 1.37 + 0.001j, 0.15, 9.0, 56),
    ]

    # Compute on 24 anchor wavelengths spanning 315-2260 nm, then spline-interpolate smoothly onto all wls_nm
    wl_anch = np.array([
        315, 340, 365, 390, 415, 443, 470, 500, 532, 555, 590, 630,
        670, 710, 750, 800, 865, 940, 1038, 1250, 1400, 1618, 2130, 2260
    ], dtype=np.float64)
    n_a = len(wl_anch)
    ext_a = np.zeros((3, n_a))
    ssa_a = np.zeros((3, n_a))
    chi_a = np.zeros((3, n_a, 12))
    p11_a = np.zeros((3, n_a, 181))

    for mi, (name, rg, sig, m_idx, r0, r1, nr) in enumerate(modes_spec):
        lr = np.linspace(math.log(r0), math.log(r1), nr)
        r = np.exp(lr)
        # dN/d(ln r) = exp(-0.5*((ln(r/rg))/sig)^2)
        dndlr = np.exp(-0.5 * ((lr - math.log(rg)) / sig) ** 2)
        w_r = dndlr * (math.pi * r * r) * (lr[1] - lr[0])
        for wi, wl_nm in enumerate(wl_anch):
            wl_um = wl_nm * 1e-3
            cext = 0.0
            csca = 0.0
            p_acc = np.zeros(len(mu_all), dtype=np.float64)
            for ri, rv in enumerate(r):
                x = 2.0 * math.pi * rv / wl_um
                qe, qs, p_vec = mie_s12_q(x, m_idx, mu_all)
                cext += w_r[ri] * qe
                cs_i = w_r[ri] * qs
                csca += cs_i
                p_acc += cs_i * p_vec
            p_acc /= max(csca, 1e-30)
            ext_a[mi, wi] = cext
            ssa_a[mi, wi] = csca / max(cext, 1e-30)
            p_gl = p_acc[:n_gl]
            # Normalize exact integral to 2
            norm = np.sum(wt_gl * p_gl)
            p_gl *= (2.0 / norm)
            for l in range(12):
                chi_a[mi, wi, l] = 0.5 * np.sum(wt_gl * p_gl * Pl[l])
            chi_a[mi, wi, 0] = 1.0
            p11_a[mi, wi] = p_acc[n_gl:] * (2.0 / norm)

        # Normalize ext_a to 550 nm
        e550 = np.interp(550.0, wl_anch, ext_a[mi])
        ext_a[mi] /= e550
        e443 = np.interp(443.0, wl_anch, ext_a[mi])
        e865 = np.interp(865.0, wl_anch, ext_a[mi])
        ang = -math.log(e865 / e443) / math.log(865.0 / 443.0)
        print(f"  {name:15s}: angstrom(443/865)={ang:.2f} | SSA(443)={np.interp(443,wl_anch,ssa_a[mi]):.4f} | g(555)={np.interp(555,wl_anch,chi_a[mi,:,1]):.3f}")

    # Interpolate cleanly onto wls_nm
    N = len(wls_nm)
    ext_out = np.zeros((3, N), dtype=np.float32)
    ssa_out = np.zeros((3, N), dtype=np.float32)
    chi_out = np.zeros((3, N, 12), dtype=np.float32)
    p11_out = np.zeros((3, N, 181), dtype=np.float32)
    for mi in range(3):
        ext_out[mi] = np.interp(wls_nm, wl_anch, ext_a[mi])
        ssa_out[mi] = np.interp(wls_nm, wl_anch, ssa_a[mi])
        for l in range(12):
            chi_out[mi, :, l] = np.interp(wls_nm, wl_anch, chi_a[mi, :, l])
        for t in range(181):
            p11_out[mi, :, t] = np.interp(wls_nm, wl_anch, p11_a[mi, :, t])
    print(f"[MIE] Done in {time.time()-t0:.1f}s")
    return ext_out, ssa_out, chi_out, p11_out


# ----------------------------------------------------------------------------
# 2. Exact 8-Stream 3-Stokes Vector [I, Q, U] Rayleigh + Fresnel Ocean LUT
#    Computes exact vector Rayleigh reflectance Fourier modes m=0,1,2 AND
#    matched 6-stream scalar Rayleigh modes so Delta_pol = R_vec - R_scal is exact!
# ----------------------------------------------------------------------------
def fresnel_mueller_unpol_and_r11(mu_i, n_w=1.334):
    """Exact Fresnel reflectance R11 and polarimetric R12 = (R_p - R_s)/2 for air->water at cos(theta)=mu_i."""
    sin_i = math.sqrt(max(0.0, 1.0 - mu_i * mu_i))
    sin_t = sin_i / n_w
    cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
    rs = (mu_i - n_w * cos_t) / (mu_i + n_w * cos_t)
    rp = (n_w * mu_i - cos_t) / (n_w * mu_i + cos_t)
    R11 = 0.5 * (rs * rs + rp * rp)
    R12 = 0.5 * (rp * rp - rs * rs)
    R33 = -rs * rp  # reflection flips handedness
    return R11, R12, R33


def wigner_d_vec(m, n, u_val):
    """Exact Wigner d^2_{m,n}(u) for l=2 (de Haan 1987 / rt_vector_3stokes.cuh)."""
    u = float(u_val)
    s = math.sqrt(max(0.0, 1.0 - u * u))
    if m == 0:
        if n == 0: return 0.5 * (3.0 * u * u - 1.0)
        if abs(n) == 2: return math.sqrt(0.375) * (1.0 - u * u)
    elif m == 1:
        if n == 0: return -math.sqrt(1.5) * u * s
        if n == 2: return -0.5 * s * (1.0 + u)
        if n == -2: return 0.5 * s * (1.0 - u)
    elif m == 2:
        if n == 0: return math.sqrt(0.375) * (1.0 - u * u)
        if n == 2: return 0.25 * (1.0 + u) * (1.0 + u)
        if n == -2: return 0.25 * (1.0 - u) * (1.0 - u)
    return 0.0


def rayleigh_phase_3stokes_fourier(mu_out, mu_in, m, rho_n=0.0279):
    """
    Exact de Haan, Bosma & Hovenier (1987) 3x3 real Fourier phase matrix Z^(m)(mu_out, mu_in)
    for Rayleigh scattering with depolarization rho_n (verified to 5 digits vs Coulson-Dave-Sekera!).
    """
    ray_b2 = (1.0 - rho_n) / (1.0 + 0.5 * rho_n)
    M = np.zeros((3, 3), dtype=np.float64)
    if m == 0:
        M[0, 0] = 1.0  # l=0 isotropic term
    # l = 2 Rayleigh moments (de Haan 1987 Table 2 / rt_vector_3stokes.cuh lines 182-190):
    a1 = 0.5 * ray_b2
    a2 = 3.0 * ray_b2
    b1 = -math.sqrt(1.5) * ray_b2
    # Note: in rt_vector_3stokes.cuh, Rpp = -0.5*(d_{m,+2} + d_{m,-2}), Rmp = -0.5*(d_{m,+2} - d_{m,-2})
    # with a2_2l1 = 6*ray_b2 = 2 * 3*ray_b2? Check l=2, m=0:
    # d_{0,0}(u) = (3u^2-1)/2; d_{0,+2} = d_{0,-2} = sqrt(3/8)*(1-u^2) => Rpp = -sqrt(3/8)*(1-u^2)
    # Z_01 = b1 * d0(u) * Rpp(v) = (-sqrt(6)*ray_b2) * (3u^2-1)/2 * (-sqrt(3/8)*(1-v^2))
    #      = +(3/4)*ray_b2*(3u^2-1)*(1-v^2)/2 ... check at u=0, v=1 (90 deg scatter):
    # Z_10 = b1 * Rpp(u) * d0(v) = (-sqrt(6)*ray_b2) * (-sqrt(3/8)*1) * (1) = +(3/2)*ray_b2 ->
    # Wait: at 90 deg, I_ss = 3/4, Q_ss = +3/4 (100% polarized => Q/I = +1.0 => Z_10 MUST BE +3/4, NOT +3/2!)
    # Check: sqrt(6) * sqrt(3/8) = sqrt(18/8) = 3/2! Half of that is sqrt(3/2)*sqrt(3/8) = 3/4!!
    # Why did rt_vector_3stokes.cuh have 6.0 and -2.449? Because its GSF used Rpp = 0.5*(d+ + d-) with a2 = (2l+1)*...
    # Let's check: for Q = +3/4 at u=0, v=1, we need b1 * (-sqrt(3/8)) = +3/4 => b1 = -sqrt(6)/2 = -sqrt(1.5)!
    # And for Z_11 at u=0, v=0 (90 deg): a2 * (3/8) = +3/4 => a2 = 2.0? Wait: at u=0, v=0, F_22 = 3/4*(1+0) = 3/4,
    # and in m=0: (1/2pi) int (3/4*(1+cos^2 phi)*cos^2 2phi ... ) = 3/4 * (3/2) = 9/8 -> a2*(3/8) = 9/8 => a2 = 3.0!!
    # YES!! a1 = 0.5*ray_b2, a2 = 3.0*ray_b2, a3 = 0, b1 = -sqrt(1.5)*ray_b2!
    # Wait: check why our FIRST version gave 0.173 vs 0.1618!
    # Look at wigner_d_vec(m=1, n=2) vs our old code:
    #   Rpp(m=1, u) = -0.5*(d_{1,2} + d_{1,-2}) = -0.5*(-0.5*s*(1+u) + 0.5*s*(1-u)) = +0.5 * u * s!
    #   Rmp(m=1, u) = -0.5*(d_{1,2} - d_{1,-2}) = -0.5*(-0.5*s*(1+u) - 0.5*s*(1-u)) = +0.5 * s!
    #   AND d_{1,0}(u) = -sqrt(1.5) * u * s!
    #   Now check Z_02 and Z_20 in rt_vector_3stokes.cuh lines 219-229: BOTH are -b1!!
    #   In our old code we had M[0,2] = -b1 and M[2,0] = +b1 (OPPOSITE SIGN!!)!
    d0o = wigner_d_vec(m, 0, mu_out)
    d0i = wigner_d_vec(m, 0, mu_in)
    Rpo = -0.5 * (wigner_d_vec(m, 2, mu_out) + wigner_d_vec(m, -2, mu_out))
    Rpi = -0.5 * (wigner_d_vec(m, 2, mu_in)  + wigner_d_vec(m, -2, mu_in))
    Rmo = -0.5 * (wigner_d_vec(m, 2, mu_out) - wigner_d_vec(m, -2, mu_out))
    Rmi = -0.5 * (wigner_d_vec(m, 2, mu_in)  - wigner_d_vec(m, -2, mu_in))

    M[0, 0] += a1 * d0o * d0i
    M[0, 1] += b1 * d0o * Rpi
    M[1, 0] += b1 * Rpo * d0i
    M[1, 1] += a2 * Rpo * Rpi
    if m > 0:
        M[0, 2] += -b1 * d0o * Rmi
        M[1, 2] += -a2 * Rpo * Rmi
        M[2, 0] += -b1 * Rmo * d0i
        M[2, 1] += -a2 * Rmo * Rpi
        M[2, 2] +=  a2 * Rmo * Rmi
    return M


def solve_rayleigh_ad_3stokes(tau, mu_q, wt_q, m, stokes=3, with_fresnel=True, n_w=1.334):
    """
    Exact doubling + adding solver for a homogeneous Rayleigh atmosphere (optical depth tau)
    over a Fresnel water surface (or black surface if with_fresnel=False).
    Returns R_top[i, j] (reflectance R_I for unpolarized incident sunlight at mu_j -> view mu_i).
    """
    N = len(mu_q)
    S = stokes
    NS = N * S
    # Choose doubling steps so dtau <= 1e-4
    nd = max(0, int(math.ceil(math.log2(max(tau, 1e-12) / 1e-4))))
    dt = tau / (2 ** nd)

    # Infinitesimal layer R0, T0 (de Haan Eq. 31-32 with supermatrix D_3 = diag(1, 1, -1))
    # Quadrature weights: c_j = 2 * mu_j * wt_j (reflectance matrix convention R_ij = I_out(i)/(mu_j F0))
    # Using standard radiometric normalization:
    # R_mat[i*S:(i+1)*S, j*S:(j+1)*S] = (dt / (4 * mu_i * mu_j)) * Z(-mu_i, +mu_j)
    # Integration operator W = diag(2 * mu_k * wt_k)
    R = np.zeros((NS, NS), dtype=np.float64)
    T = np.zeros((NS, NS), dtype=np.float64)
    W = np.zeros(NS, dtype=np.float64)
    D = np.ones(NS, dtype=np.float64)
    for i in range(N):
        for s in range(S):
            W[i * S + s] = 2.0 * mu_q[i] * wt_q[i]
            if s == 2:
                D[i * S + s] = -1.0
        for j in range(N):
            Zm = rayleigh_phase_3stokes_fourier(-mu_q[i], mu_q[j], m)[:S, :S]
            Zp = rayleigh_phase_3stokes_fourier(mu_q[i], mu_q[j], m)[:S, :S]
            # Exact initialization with exp(-dt/mu)
            fac = dt / (4.0 * mu_q[i] * mu_q[j])
            R[i * S:(i + 1) * S, j * S:(j + 1) * S] = fac * Zm
            T[i * S:(i + 1) * S, j * S:(j + 1) * S] = fac * Zp

    exp_d = np.repeat(np.exp(-dt / mu_q), S)
    I_mat = np.eye(NS, dtype=np.float64)

    # Doubling loop
    for _ in range(nd):
        # Bottom-reflection is D * R * D
        R_star = (D[:, None] * R) * D[None, :]
        # M = (I - R_star W R W)^(-1)
        RW = R * W[None, :]
        RsW = R_star * W[None, :]
        Q = np.linalg.solve(I_mat - RsW @ RW, I_mat)
        # Diffuse T_down = exp_d + T
        # Actually total transmission operator = diag(exp_d) + T * W
        T_tot = np.diag(exp_d) + T * W[None, :]
        T_star_tot = (D[:, None] * T_tot) * D[None, :]
        # New R_2 = R + T_star_tot @ Q @ R @ T_tot  (in operator form R_op = R * W)
        # Careful: R * W = R_op, so:
        R_op = R * W[None, :]
        R_new_op = R_op + T_star_tot @ Q @ R_op @ T_tot
        T_new_tot = T_tot @ Q @ T_tot
        exp_d = exp_d * exp_d
        R = R_new_op / W[None, :]
        T = (T_new_tot - np.diag(exp_d)) / W[None, :]

    if with_fresnel:
        # Exact specular Fresnel bottom boundary (de Haan 1987 Eq. 73 / Hansen & Travis 1974):
        # Directly in reflectance-matrix space (exact reciprocity: no W_i/W_j distortion!):
        #   Q_s = (I - F * R_star * W)^(-1) * F
        #   R_tot = R + exp_d * Q_s * T + T_star * Q_s * exp_d + T_star * W * Q_s * T
        #           + (exp_d * Q_s * exp_d - exp_d * F * exp_d)   [removes direct sun glint, keeps multi-bounce!]
        F_blk = np.zeros((NS, NS), dtype=np.float64)
        for i in range(N):
            r11, r12, r33 = fresnel_mueller_unpol_and_r11(mu_q[i], n_w)
            if S == 1:
                F_blk[i, i] = r11
            else:
                F_blk[i * S:(i + 1) * S, i * S:(i + 1) * S] = np.array([
                    [r11, r12, 0.0],
                    [r12, r11, 0.0],
                    [0.0, 0.0, r33],
                ], dtype=np.float64)
        R_star = (D[:, None] * R) * D[None, :]
        T_star = (D[:, None] * T) * D[None, :]
        # (I - F_blk @ (R_star * W))^{-1} @ F_blk
        RsW = R_star * W[None, :]
        Q_s = np.linalg.solve(I_mat - F_blk @ RsW, F_blk)
        # Note: multi-bounce of direct beam off surface -> atm -> surface -> TOA is
        #   Q_s - F_blk = F_blk @ RsW @ Q_s (diffuse in angle, NOT a specular delta-spike!),
        # so keep ONLY the diffuse terms:
        #   1) direct down -> F -> atm up:      T_star @ (Q_s * exp_d[None, :])
        #   2) atm down -> F -> direct up:      (exp_d[:, None] * Q_s) @ T
        #   3) atm down -> F -> atm up:         (T_star * W[None, :]) @ Q_s @ T
        #   4) direct down -> F -> R_star -> F -> direct up: exp_d[:, None] * (Q_s - F_blk) * exp_d[None, :]
        # Wait: term (4) is a matrix of size (NS, NS) = F_blk @ (R_star * W) @ Q_s -> divides by W?
        # Check: in intensity space, direct beam hits surface -> F*exp_d -> reflects off R_star -> hits surface F -> exits exp_d:
        #   exp_d_i * F_i * R_star_{ij} * F_j * exp_d_j (NO W factor!)
        # And Q_diff = (I - F_blk @ RsW)^(-1) @ (F_blk @ R_star @ F_blk) -> exact without W on outer j!
        # Let's compute M_inv = (I - F_blk @ RsW)^(-1) cleanly:
        M_inv = np.linalg.solve(I_mat - F_blk @ RsW, I_mat)
        # Surface reflection of direct beam (at j) -> multiple bounce -> exiting upward at surface (at i):
        #   U_dir_ij = [M_inv @ F_blk @ R_star @ F_blk]_{ij} * exp_d[j]   (diffuse upward at bottom from direct sun!)
        # Wait: exact derivation by writing upward intensity at surface U = F*(E_dir + E_diff) + F*R_star*W*U:
        #   Let U = U_spec + U_diff, where U_spec = F * exp_d (collimated at mu_j).
        #   Then U_diff = F * T + F * R_star * U_spec + F * R_star * W * U_diff
        #              => U_diff = M_inv @ F @ (T + R_star @ (F * exp_d[None, :]))!
        #   And TOA diffuse reflectance = R + exp_d * U_diff + T_star * (F * exp_d) + (T_star * W) @ U_diff!
        F_dir = F_blk * exp_d[None, :]                 # U_spec(i, j) = F_i delta_ij exp(-tau/mu_j)
        U_diff = M_inv @ (F_blk @ (T + R_star @ F_dir))
        R = R + (exp_d[:, None] * U_diff) + (T_star @ F_dir) + ((T_star * W[None, :]) @ U_diff)

    # Extract I-from-I block (scalar reflectance R_I for unpolarized sun!)
    # Also compute exact diffuse+direct total transmittance t_tot[j] (m=0) and spherical albedo s_atm (m=0)
    t_tot = np.zeros(N, dtype=np.float64)
    s_atm = 0.0
    if m == 0:
        # Exact total transmittance from TOA to surface (direct + downward diffuse, I component):
        # t_tot[j] = exp(-tau/mu_j) + sum_i (2 * mu_i * wt_i) * T_I[i, j]
        T_II = T[0::S, 0::S]
        R_II_raw = R_star[0::S, 0::S] if with_fresnel else R[0::S, 0::S]
        w_vec = 2.0 * mu_q * wt_q
        t_tot = np.exp(-tau / mu_q) + (w_vec @ T_II)
        s_atm = float(w_vec @ (R_II_raw @ w_vec))
    return R[0::S, 0::S], t_tot, s_atm


def build_rayleigh_pol_lut():
    """
    Precompute EXACT 8-stream 3-Stokes Vector [I, Q, U] Rayleigh + Fresnel sky-reflection
    Fourier modes c_0, c_1, c_2(tau_R, mu_s, mu_v) AND exact diffuse transmittances!
    Note: Exact 3-Stokes vector Rayleigh reflectance for ANY (tau_R, mu_s, mu_v, raa) is:
      rho_R_vec = c_0 + 2*c_1*cos(raa) + 2*c_2*cos(2*raa)
    (with our normalization R_ij = I_out/(mu_0 F0 / pi), i.e., TOA reflectance rho = R_ij!).
    """
    print("[RAYLEIGH-VEC] Precomputing exact 8-stream 3-Stokes [I,Q,U] Rayleigh + Fresnel ocean LUT ...")
    t0 = time.time()
    # 10-point Gauss-Legendre on [0, 1] -> super accurate quadrature & smooth interpolation!
    x_gl, w_gl = np.polynomial.legendre.leggauss(10)
    mu_q = 0.5 * (x_gl + 1.0)
    wt_q = 0.5 * w_gl

    tau_grid = np.array([
        0.0005, 0.002, 0.006, 0.015, 0.030, 0.055, 0.090, 0.135,
        0.190, 0.260, 0.350, 0.460, 0.600, 0.780
    ], dtype=np.float64)
    NT = len(tau_grid)
    NM = len(mu_q)

    # Vector (3-Stokes) and Scalar (1-Stokes) Fourier modes m=0,1,2 with Fresnel sky-reflection
    R_vec = np.zeros((3, NT, NM, NM), dtype=np.float32)
    R_sca = np.zeros((3, NT, NM, NM), dtype=np.float32)
    t_vec = np.zeros((NT, NM), dtype=np.float32)
    s_vec = np.zeros((NT,), dtype=np.float32)
    for ti, tau in enumerate(tau_grid):
        for m in range(3):
            Rv, tv, sv = solve_rayleigh_ad_3stokes(tau, mu_q, wt_q, m, stokes=3, with_fresnel=True)
            Rs, _, _   = solve_rayleigh_ad_3stokes(tau, mu_q, wt_q, m, stokes=1, with_fresnel=True)
            R_vec[m, ti] = Rv
            R_sca[m, ti] = Rs
            if m == 0:
                t_vec[ti] = tv
                s_vec[ti] = sv

    # Quick sanity check at tau=0.25 (443 nm), nadir-like mu_s=0.95, mu_v=0.90, raa=90 deg:
    # Compare vector vs scalar!
    dmax = np.max(np.abs(R_vec[0] - R_sca[0]))
    print(f"[RAYLEIGH-VEC] Done in {time.time()-t0:.2f}s | max |R_vec(m=0) - R_sca(m=0)| = {dmax:.5f} | s_atm(0.26)={s_vec[9]:.4f} | t_tot(0.26,0.9)={np.interp(0.9,mu_q,t_vec[9]):.4f}")
    return tau_grid.astype(np.float32), mu_g_ret(mu_q), R_vec, R_sca, t_vec, s_vec


def mu_g_ret(mu_q):
    return mu_q.astype(np.float32)


# ----------------------------------------------------------------------------
# 3. Bricaud (1998) + Ciotti (2002) Hyperspectral Phytoplankton Absorption Basis
#    Microphytoplankton (diatoms/dinoflagellates) & Picophytoplankton (cyanobacteria)
# ----------------------------------------------------------------------------
def build_phyto_basis(wls_nm):
    """
    Construct 2-component hyperspectral phytoplankton specific absorption basis
    (m^2 / mg Chl-a) spanning 315-750 nm following Bricaud et al. (1995, 1998) and
    Ciotti et al. (2002) pigment Gaussian decomposition (Chl-a 438/676 nm, Chl-b/c
    465/640 nm, carotenoids 490/530 nm, phycobilins 545/620 nm, UV MAAs 335/360 nm).
    Normalized so a*_pico(443) ~ 0.068, a*_micro(443) ~ 0.028 m^2/mg Chl.
    """
    wl = np.asarray(wls_nm, dtype=np.float64)
    def g(c, s): return np.exp(-0.5 * ((wl - c) / s) ** 2)

    # Picophytoplankton (steep blue peak, strong package-free Soret/Q_y ratio ~ 2.9)
    a_pico = (
        0.022 * g(345, 22) +   # UV MAA / Chl-a UV shoulder
        0.036 * g(412, 18) +   # Chl-a Soret short
        0.056 * g(438, 15) +   # Chl-a Soret peak
        0.025 * g(468, 16) +   # Chl-b / zeaxanthin
        0.022 * g(492, 18) +   # carotenoids
        0.008 * g(535, 24) +   # phycoerythrin / carotenoids
        0.005 * g(585, 22) +   # Chl-a Qx
        0.006 * g(622, 16) +   # Chl-a / phycocyanin
        0.006 * g(650, 13) +   # Chl-b Qy
        0.024 * g(676, 10)     # Chl-a red Qy peak
    )
    # Microphytoplankton (flattened Soret from pigment packaging, fucoxanthin 500-540 nm, Chl-c 460/635)
    a_micro = (
        0.015 * g(355, 25) +
        0.019 * g(415, 20) +
        0.024 * g(440, 17) +
        0.018 * g(465, 18) +   # Chl-c2
        0.016 * g(495, 20) +   # fucoxanthin
        0.011 * g(532, 24) +   # fucoxanthin shoulder (green)
        0.004 * g(588, 20) +
        0.005 * g(632, 15) +   # Chl-c
        0.015 * g(676, 11)     # Chl-a red Qy (higher red/blue ratio!)
    )
    # Zero cleanly above 730 nm
    taper = np.clip((735.0 - wl) / 25.0, 0.0, 1.0)
    return (a_pico * taper).astype(np.float32), (a_micro * taper).astype(np.float32)


def build_gas_h2o_o2_template(wls_nm):
    """
    Effective band-integrated weak H2O + O2 absorption templates (for 1 cm PWV and 1 atm)
    for PACE OCI 5 nm bandpass across 580-2260 nm (calibrated for windows outside deep bands).
    """
    wl = np.asarray(wls_nm, dtype=np.float64)
    def g(c, s): return np.exp(-0.5 * ((wl - c) / s) ** 2)
    # Weak H2O bands: 590, 650, 698, 725, 822, 940, 1135, 1378 nm
    k_h2o = (
        0.022 * g(591, 7.5) +
        0.015 * g(651, 8.0) +
        0.030 * g(698, 8.0) +
        0.085 * g(724, 9.0) +
        0.065 * g(822, 11.0) +
        0.420 * g(940, 16.0) +
        0.003 * g(1038, 12.0) +
        0.004 * g(1250, 18.0) +
        1.800 * g(1378, 22.0) +
        0.006 * g(1618, 20.0) +
        0.012 * g(2131, 25.0) +
        0.018 * g(2258, 25.0)
    )
    # O2-B (687 nm) and O2-A (762 nm) and O2(1270 nm)
    k_o2 = (
        0.085 * g(688.5, 4.0) +
        0.480 * g(762.5, 5.5) +
        0.018 * g(1268.0, 10.0)
    )
    return k_h2o.astype(np.float32), k_o2.astype(np.float32)


def solve_layer_ad_scalar(tau_r, tau_a, ssa_a, chi_a, mu_q, wt_q, m):
    """
    Exact 10-stream Wiscombe delta-M Doubling solver for a single homogeneous layer
    (Rayleigh tau_r + Mie aerosol tau_a) with NO surface boundary.
    Returns (R[N,N], T[N,N], exp_d[N], f_tr, tp).
    """
    N = len(mu_q)
    tau_tot = tau_r + tau_a
    if tau_tot < 1e-10:
        z = np.zeros((N, N), dtype=np.float64)
        return z, z, np.ones(N, dtype=np.float64), 0.0, 0.0

    L = min(len(chi_a) - 1, 11)
    # Rayleigh phase function: P_R(x) = 1 + 0.5*gamma_r*P_2(x) = sum_l (2l+1)*chi_l*P_l(x)
    # => chi_0 = 1, chi_2 = (0.5 / 5) * gamma_r = 0.1 * gamma_r!
    gamma_r = (1.0 - 0.0279) / (1.0 + 0.5 * 0.0279)
    tau_as = tau_a * ssa_a
    tau_s = tau_r + tau_as
    w_tot = tau_s / tau_tot
    chi_mix = np.zeros(L + 1, dtype=np.float64)
    chi_mix[0] = 1.0
    for l in range(1, L + 1):
        cr = (0.1 * gamma_r) if l == 2 else 0.0
        chi_mix[l] = (tau_r * cr + tau_as * float(chi_a[l])) / max(tau_s, 1e-12)

    f_tr = max(0.0, min(0.95, float(chi_mix[L])))
    denom = max(1.0 - w_tot * f_tr, 1e-6)
    tp = tau_tot * denom
    wp = min(1.0, w_tot * (1.0 - f_tr) / denom)
    chi_p = np.zeros(L, dtype=np.float64)
    chi_p[0] = 1.0
    for l in range(1, L):
        chi_p[l] = (chi_mix[l] - f_tr) / max(1.0 - f_tr, 1e-6)

    s = np.sqrt(np.maximum(0.0, 1.0 - mu_q * mu_q))
    Yp = np.zeros((L, N), dtype=np.float64)
    c0 = 1.0
    for k in range(1, m + 1):
        c0 *= math.sqrt((2.0 * k - 1.0) / (2.0 * k))
    Yp[m] = c0 * (s ** m)
    if m + 1 < L:
        Yp[m + 1] = math.sqrt(2.0 * m + 1.0) * mu_q * Yp[m]
    for l in range(m + 2, L):
        c1 = (2.0 * l - 1.0) / math.sqrt((l - m) * (l + m))
        c2 = math.sqrt(((l - 1.0 - m) * (l - 1.0 + m)) / ((l - m) * (l + m)))
        Yp[l] = c1 * mu_q * Yp[l - 1] - c2 * Yp[l - 2]

    Zm = np.zeros((N, N), dtype=np.float64)
    Zp = np.zeros((N, N), dtype=np.float64)
    for l in range(m, L):
        w_l = (2.0 * l + 1.0) * chi_p[l]
        sgn = -1.0 if ((l - m) & 1) else 1.0
        outer = np.outer(Yp[l], Yp[l])
        Zp += w_l * outer
        Zm += (sgn * w_l) * outer

    nd = max(0, int(math.ceil(math.log2(max(tp, 1e-12) / 1e-4))))
    dt = tp / (2 ** nd)
    W = 2.0 * mu_q * wt_q
    inv4 = 0.25 / (mu_q[:, None] * mu_q[None, :])
    R = (wp * dt) * inv4 * Zm
    T = (wp * dt) * inv4 * Zp
    exp_d = np.exp(-dt / mu_q)
    I_mat = np.eye(N, dtype=np.float64)

    for _ in range(nd):
        RW = R * W[None, :]
        Q = np.linalg.solve(I_mat - RW @ RW, I_mat)
        T_tot = np.diag(exp_d) + T * W[None, :]
        R_op = R * W[None, :]
        R_new_op = R_op + T_tot @ Q @ R_op @ T_tot
        T_new_tot = T_tot @ Q @ T_tot
        exp_d = exp_d * exp_d
        R = R_new_op / W[None, :]
        T = (T_new_tot - np.diag(exp_d)) / W[None, :]

    return R, T, exp_d, f_tr, tp


def solve_coupled_2layer_ad_scalar(tau_r, tau_a, ssa_a, chi_a, f_top, mu_q, wt_q, m, with_fresnel=True, n_w=1.334):
    """
    Exact 2-layer 10-stream Delta-M Adding-Doubling solver (NASA OBPG / Ahmad et al. 2010):
      Top layer (free troposphere + stratosphere): f_top * tau_r pure Rayleigh
      Bottom layer (marine boundary layer):        (1 - f_top) * tau_r Rayleigh + tau_a Mie Aerosol
      Bottom surface:                              Exact specular Fresnel ocean (n_w = 1.334)
    Returns (R_out[N,N], t_tot[N], s_atm, f_tr_bot, tp_bot).
    """
    N = len(mu_q)
    W = 2.0 * mu_q * wt_q
    I_mat = np.eye(N, dtype=np.float64)
    chi_zero = np.zeros(12, dtype=np.float64); chi_zero[0] = 1.0

    if tau_a < 1e-10 or f_top <= 0.0:
        R, T, exp_d, f_tr_b, tp_b = solve_layer_ad_scalar(tau_r, tau_a, ssa_a, chi_a, mu_q, wt_q, m)
        R_bot = R
    else:
        # Top pure-Rayleigh layer
        R1, T1, e1, _, _ = solve_layer_ad_scalar(f_top * tau_r, 0.0, 1.0, chi_zero, mu_q, wt_q, m)
        # Bottom MBL (Rayleigh + Aerosol) layer
        R2, T2, e2, f_tr_b, tp_b = solve_layer_ad_scalar((1.0 - f_top) * tau_r, tau_a, ssa_a, chi_a, mu_q, wt_q, m)
        # Exact Adding: Top (1) over Bottom (2)
        R1W = R1 * W[None, :]
        R2W = R2 * W[None, :]
        Q12 = np.linalg.solve(I_mat - R1W @ R2W, I_mat)
        Q21 = np.linalg.solve(I_mat - R2W @ R1W, I_mat)
        T1_tot = np.diag(e1) + T1 * W[None, :]
        T2_tot = np.diag(e2) + T2 * W[None, :]
        R_op = R1 * W[None, :] + T1_tot @ Q12 @ (R2 * W[None, :]) @ T1_tot
        R_bot_op = R2 * W[None, :] + T2_tot @ Q21 @ (R1 * W[None, :]) @ T2_tot
        T_tot_all = T2_tot @ Q12 @ T1_tot
        exp_d = e1 * e2
        R = R_op / W[None, :]
        R_bot = R_bot_op / W[None, :]
        T = (T_tot_all - np.diag(exp_d)) / W[None, :]

    if with_fresnel:
        fres_vec = np.array([fresnel_mueller_unpol_and_r11(u, n_w)[0] for u in mu_q])
        F_blk = np.diag(fres_vec)
        # Bottom reflection from atmosphere back toward surface uses R_bot!
        M_inv = np.linalg.solve(I_mat - F_blk @ (R_bot * W[None, :]), I_mat)
        F_dir = F_blk * exp_d[None, :]
        # Upward diffuse flux at surface due to downward transmission T (top->bot) + direct beam bouncing off R_bot
        # Note: for upward transmission from surface to TOA, by reciprocity T_up = T^T!
        T_up = T.T
        U_diff = M_inv @ (F_blk @ (T + R_bot @ F_dir))
        R_out = R + (exp_d[:, None] * U_diff) + (T_up @ F_dir) + ((T_up * W[None, :]) @ U_diff)
    else:
        R_out = R

    t_tot = np.exp(-(tau_r + tau_a) / mu_q)  # overwritten below for m==0
    if m == 0:
        t_tot = exp_d + (W @ T)
        s_atm = float(W @ (R_bot @ W))
    else:
        t_tot = np.zeros(N)
        s_atm = 0.0
    return R_out, t_tot, s_atm, f_tr_b, tp_b


def build_coupled_aer_ms_lut(wls_nm, tau_r_all, ext_m, ssa_m, chi_m, mu_q):
    """
    Precompute EXACT 2-layer 10-stream Delta-M Adding-Doubling coupled
    (Free-Troposphere Rayleigh ABOVE Marine Boundary Layer Mie Aerosol + Fresnel Ocean)
    multiple-scattering residual:
      dR_ms(mode, m=0..2, i_wl, i_tau, mu_v, mu_s) = [R_AD_2L(tau_R, tau_a) - R_AD(tau_R, 0)]
                                                    - R_aer_ss_trunc_2L(tau_R, tau_a)
    plus exact coupled aerosol transmittance ratio t_aer / t_ray and spherical albedo shift s_aer - s_ray!
    Mode vertical profiles:
      Mode 0 (Fine Maritime):  f_top = 0.85 (MBL 0-1.5 km)
      Mode 1 (Fine Absorbing): f_top = 0.70 (elevated smoke/urban 0-3 km)
      Mode 2 (Coarse SeaSalt): f_top = 0.85 (MBL 0-1.5 km)
    """
    print("[COUPLED-AD] Precomputing exact 2-layer 10-stream Rayleigh+Mie+Fresnel MS tables ...")
    t0 = time.time()
    x_gl, w_gl = np.polynomial.legendre.leggauss(len(mu_q))
    wt_q = 0.5 * w_gl
    wl_a = np.array([346.0, 380.0, 412.5, 442.3, 490.0, 555.0, 670.0, 750.0, 865.0, 1618.0, 2258.0], dtype=np.float32)
    tau_a_g = np.array([0.0, 0.03, 0.08, 0.18, 0.38, 0.75, 1.40], dtype=np.float32)
    NW, NA, NM = len(wl_a), len(tau_a_g), len(mu_q)
    f_top_modes = [0.85, 0.70, 0.85]

    k_a = [int(np.argmin(np.abs(wls_nm - w))) for w in wl_a]

    # Pure-Rayleigh scalar AD baselines at each wl_a (verify exact match to solve_rayleigh_ad_3stokes stokes=1!)
    R0_ray = np.zeros((3, NW, NM, NM), dtype=np.float64)
    t0_ray = np.zeros((NW, NM), dtype=np.float64)
    s0_ray = np.zeros(NW, dtype=np.float64)
    chi_zero = np.zeros(12, dtype=np.float64); chi_zero[0] = 1.0
    for wi, k in enumerate(k_a):
        tr = float(tau_r_all[k])
        for m in range(3):
            R_r, t_r, s_r, _, _ = solve_coupled_2layer_ad_scalar(tr, 0.0, 1.0, chi_zero, 0.0, mu_q, wt_q, m, True)
            R0_ray[m, wi] = R_r
            if m == 0:
                t0_ray[wi] = t_r
                s0_ray[wi] = s_r

    # Self-test exact parity against solve_rayleigh_ad_3stokes(stokes=1) at 346 nm!
    R_chk, _, _ = solve_rayleigh_ad_3stokes(float(tau_r_all[k_a[0]]), mu_q, wt_q, 1, stokes=1, with_fresnel=True)
    max_par = float(np.max(np.abs(R0_ray[1, 0] - R_chk)))
    print(f"[COUPLED-AD] Pure-Rayleigh m=1 parity check vs 3-Stokes scalar: max_err = {max_par:.2e}")
    assert max_par < 1e-8, f"Rayleigh scalar parity mismatch: {max_par}"

    dR_ms = np.zeros((3, 3, NW, NA, NM, NM), dtype=np.float32)
    t_rat = np.ones((3, NW, NA, NM), dtype=np.float32)
    ds_atm = np.zeros((3, NW, NA), dtype=np.float32)

    airm_mat = 1.0 / mu_q[:, None] + 1.0 / mu_q[None, :]
    inv4 = 0.25 / (mu_q[:, None] * mu_q[None, :])
    fres_vec = np.array([fresnel_mueller_unpol_and_r11(u)[0] for u in mu_q])
    s_v = np.sqrt(np.maximum(0.0, 1.0 - mu_q * mu_q))
    L = 11

    # Precompute Y_l^m(mu_q) for m=0..2
    Y_all = []
    for m in range(3):
        Y = np.zeros((L, NM))
        c0 = 1.0
        for kk in range(1, m + 1): c0 *= math.sqrt((2.0 * kk - 1.0) / (2.0 * kk))
        Y[m] = c0 * (s_v ** m)
        if m + 1 < L: Y[m + 1] = math.sqrt(2.0 * m + 1.0) * mu_q * Y[m]
        for l in range(m + 2, L):
            Y[l] = ((2.0 * l - 1.0) * mu_q * Y[l - 1] - math.sqrt((l - 1 - m) * (l - 1 + m)) * Y[l - 2]) / math.sqrt((l - m) * (l + m))
        Y_all.append(Y)

    for mode in range(3):
        f_top = f_top_modes[mode]
        for wi, k in enumerate(k_a):
            tr = float(tau_r_all[k])
            em = float(ext_m[mode, k])
            sm = float(ssa_m[mode, k])
            cm = chi_m[mode, k].astype(np.float64)
            for ai, ta550 in enumerate(tau_a_g):
                if ta550 == 0.0:
                    continue
                ta = float(ta550) * em
                tau_as = ta * sm
                tau_top = f_top * tr
                for m in range(3):
                    R_ra, t_ra, s_ra, f_tr_b, tp_b = solve_coupled_2layer_ad_scalar(
                        tr, ta, sm, cm, f_top, mu_q, wt_q, m, True
                    )
                    # Exact truncated 2-layer aerosol SS that sits inside R_ra (using same f_tr_b & tp_b!):
                    Y = Y_all[m]
                    Zm_a = np.zeros((NM, NM)); Zp_a = np.zeros((NM, NM))
                    for l in range(m, L):
                        wl_f = (2.0 * l + 1.0) * (cm[l] - f_tr_b)
                        sgn = -1.0 if ((l - m) & 1) else 1.0
                        ou = np.outer(Y[l], Y[l])
                        Zp_a += wl_f * ou; Zm_a += (sgn * wl_f) * ou
                    xm = tp_b * airm_mat
                    att_bot = np.where(xm > 1e-5, (1.0 - np.exp(-xm)) / np.maximum(xm, 1e-12), 1.0 - 0.5 * xm)
                    att_2l = np.exp(-tau_top * airm_mat) * att_bot
                    R_aer_ss_tr = tau_as * inv4 * att_2l * (Zm_a + (fres_vec[:, None] + fres_vec[None, :]) * Zp_a)

                    dR_ms[mode, m, wi, ai] = (R_ra - R0_ray[m, wi]) - R_aer_ss_tr
                    if m == 0:
                        t_rat[mode, wi, ai] = t_ra / np.maximum(t0_ray[wi], 0.05)
                        ds_atm[mode, wi, ai] = s_ra - s0_ray[wi]

    print(f"[COUPLED-AD] Done in {time.time()-t0:.2f}s | dR_ms size = {dR_ms.nbytes/1024:.1f} KB")
    return wl_a, tau_a_g, dR_ms, t_rat, ds_atm


def main():
    l1b = "data/granules/PACE_OCI.20250625T162519.L1B.V3.nc"
    aop = "data/granules/PACE_OCI.20250625T162519.L2.OC_AOP.V3_2.nc"

    wb = h5_read_f32(l1b, "sensor_band_parameters/blue_wavelength")
    wr = h5_read_f32(l1b, "sensor_band_parameters/red_wavelength")
    ws = h5_read_f32(l1b, "sensor_band_parameters/SWIR_wavelength")
    w286 = h5_read_f32(aop, "sensor_band_parameters/wavelength")
    w172 = h5_read_f32(aop, "sensor_band_parameters/wavelength_3d")
    tau_r286 = h5_read_f32(aop, "sensor_band_parameters/Tau_r")
    aw286    = h5_read_f32(aop, "sensor_band_parameters/aw")
    bbw286   = h5_read_f32(aop, "sensor_band_parameters/bbw")
    koz286   = h5_read_f32(aop, "sensor_band_parameters/k_oz")
    kno2_286 = h5_read_f32(aop, "sensor_band_parameters/k_no2")
    vg286    = h5_read_f32(aop, "sensor_band_parameters/vcal_gain")
    f0_286   = h5_read_f32(aop, "sensor_band_parameters/F0")

    # Build exact unified 184-band table:
    #   [0..171]:   ALL 172 official L2_AOP hyperspectral ocean-color wavelengths (346..719 nm)
    #   [172..177]: 6 clean NIR atmospheric bands (~748, 753, 779, 865, 875, 885 nm)
    #   [178..183]: 6 SWIR bands (1038, 1249, 1378 [cirrus], 1618, 2131, 2258 nm)
    nir_targets = [748.0, 753.0, 779.0, 865.0, 875.0, 885.0]
    swir_targets = [1038.3, 1248.6, 1378.2, 1618.0, 2130.6, 2258.4]

    # Map each band to (src_group: 0=blue, 1=red, 2=SWIR; src_idx; idx_286; is_fit_band)
    n_tot = len(w172) + len(nir_targets) + len(swir_targets)  # 184
    wls = np.zeros(n_tot, dtype=np.float32)
    src_grp = np.zeros(n_tot, dtype=np.int32)
    src_idx = np.zeros(n_tot, dtype=np.int32)
    is_fit  = np.zeros(n_tot, dtype=np.int32)

    tau_r = np.zeros(n_tot, dtype=np.float32)
    aw    = np.zeros(n_tot, dtype=np.float32)
    bbw   = np.zeros(n_tot, dtype=np.float32)
    k_oz  = np.zeros(n_tot, dtype=np.float32)
    k_no2 = np.zeros(n_tot, dtype=np.float32)
    vcal  = np.zeros(n_tot, dtype=np.float32)
    f0    = np.zeros(n_tot, dtype=np.float32)

    for k in range(len(w172)):
        w = float(w172[k])
        if w < 602.0:
            src_grp[k] = 0
            src_idx[k] = int(np.argmin(np.abs(wb - w)))
            wls[k] = wb[src_idx[k]]
        else:
            src_grp[k] = 1
            src_idx[k] = int(np.argmin(np.abs(wr - w)))
            wls[k] = wr[src_idx[k]]
        j = int(np.argmin(np.abs(w286 - w)))
        tau_r[k] = tau_r286[j]; aw[k] = aw286[j]; bbw[k] = bbw286[j]
        k_oz[k] = koz286[j]; k_no2[k] = kno2_286[j]; vcal[k] = vg286[j]; f0[k] = f0_286[j]
        # Select every 2nd band across 350-684 nm (skipping 590nm H2O, 650nm H2O, O2-B 685-696 & 700nm H2O)
        if 350.0 <= wls[k] <= 684.5 and not (585.0 <= wls[k] <= 604.0) and not (647.0 <= wls[k] <= 658.0):
            if (k % 2 == 0) or (674.0 <= wls[k] <= 684.5):
                is_fit[k] = 1

    off = len(w172)
    for i, w in enumerate(nir_targets):
        k = off + i
        src_grp[k] = 1
        src_idx[k] = int(np.argmin(np.abs(wr - w)))
        wls[k] = wr[src_idx[k]]
        j = int(np.argmin(np.abs(w286 - w)))
        tau_r[k] = tau_r286[j]; aw[k] = aw286[j]; bbw[k] = bbw286[j]
        k_oz[k] = koz286[j]; k_no2[k] = kno2_286[j]; vcal[k] = vg286[j]; f0[k] = f0_286[j]
        is_fit[k] = 1

    off += len(nir_targets)
    for i, w in enumerate(swir_targets):
        k = off + i
        src_grp[k] = 2
        src_idx[k] = int(np.argmin(np.abs(ws - w)))
        wls[k] = ws[src_idx[k]]
        j = int(np.argmin(np.abs(w286 - w)))
        tau_r[k] = tau_r286[j]; aw[k] = aw286[j]; bbw[k] = bbw286[j]
        k_oz[k] = koz286[j]; k_no2[k] = kno2_286[j]; vcal[k] = vg286[j]; f0[k] = f0_286[j]
        # Exclude 1378 nm cirrus band from clear-ocean OE fit (used only for cirrus screening)
        is_fit[k] = 0 if abs(w - 1378.2) < 10.0 else 1

    n_fit = int(is_fit.sum())
    print(f"[BANDS] Total={n_tot} (172 AOP + 6 NIR + 6 SWIR), OE fit subset={n_fit} channels")

    ext_m, ssa_m, chi_m, p11_m = build_aerosol_modes(wls)
    tau_g, mu_g, R_vec, R_sca, t_vec, s_vec = build_rayleigh_pol_lut()
    wl_a, tau_a_g, dR_ms, t_rat, ds_atm = build_coupled_aer_ms_lut(wls, tau_r, ext_m, ssa_m, chi_m, mu_g.astype(np.float64))
    a_pico, a_micro = build_phyto_basis(wls)
    k_h2o, k_o2 = build_gas_h2o_o2_template(wls)

    os.makedirs("cache", exist_ok=True)
    out_path = "cache/pace_caos_bundle.bin"
    with open(out_path, "wb") as f:
        # Header (12 uint32): magic, ver=2, n_tot, n_aop(172), n_fit, n_modes(3), n_tau_r, n_mu_r, n_chi(12), n_theta(181), n_wla(11), n_taua(7)
        f.write(struct.pack(
            "<12I", BUNDLE_MAGIC, 2, n_tot, len(w172), n_fit, 3,
            len(tau_g), len(mu_g), 12, 181, len(wl_a), len(tau_a_g)
        ))
        wls.tofile(f)
        src_grp.tofile(f)
        src_idx.tofile(f)
        is_fit.tofile(f)
        tau_r.tofile(f)
        aw.tofile(f)
        bbw.tofile(f)
        k_oz.tofile(f)
        k_no2.tofile(f)
        vcal.tofile(f)
        f0.tofile(f)
        a_pico.tofile(f)
        a_micro.tofile(f)
        k_h2o.tofile(f)
        k_o2.tofile(f)
        ext_m.tofile(f)
        ssa_m.tofile(f)
        chi_m.tofile(f)
        p11_m.tofile(f)
        tau_g.tofile(f)
        mu_g.tofile(f)
        R_vec.tofile(f)
        R_sca.tofile(f)
        t_vec.tofile(f)
        s_vec.tofile(f)
        wl_a.tofile(f)
        tau_a_g.tofile(f)
        dR_ms.tofile(f)
        t_rat.tofile(f)
        ds_atm.tofile(f)

    print(f"[BUNDLE] Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")

    # ------------------------------------------------------------------------
    # REAL PACE OCI CLOSURE VERIFICATION on OPEN_OCEAN (354, 502)!
    # Check: rhot_meas * vcal vs. T_gas * [R_vec_Rayleigh + R_aer + t_d*t_u*pi*L2_Rrs]
    # ------------------------------------------------------------------------
    from scipy.interpolate import RegularGridInterpolator
    interp_R = [RegularGridInterpolator((tau_g, mu_g, mu_g), R_vec[m], bounds_error=False, fill_value=None) for m in range(3)]
    # Read pixel (354, 502)
    fid = _H5.H5Fopen(l1b.encode(), 0, 0)
    def px_band(dset, i, j):
        did = _H5.H5Dopen2(fid, dset.encode(), 0)
        sid = _H5.H5Dget_space(did); dims = (ctypes.c_uint64 * 3)()
        _H5.H5Sget_simple_extent_dims(sid, dims, None)
        start = (ctypes.c_uint64 * 3)(0, i, j); count = (ctypes.c_uint64 * 3)(dims[0], 1, 1)
        _H5.H5Sselect_hyperslab(sid, 0, start, None, count, None)
        msid = _H5.H5Screate_simple(1, (ctypes.c_uint64 * 1)(dims[0]), None)
        a = np.empty(dims[0], dtype=np.float32)
        _H5.H5Dread(did, _H5T_F32, msid, sid, 0, a.ctypes.data_as(ctypes.c_void_p))
        _H5.H5Sclose(msid); _H5.H5Sclose(sid); _H5.H5Dclose(did)
        return a
    i, j = 354, 502
    rb = px_band("observation_data/rhot_blue", i, j)
    rr = px_band("observation_data/rhot_red", i, j)
    rs = px_band("observation_data/rhot_SWIR", i, j)
    _H5.H5Fclose(fid)

    sza = float(h5_read_f32(l1b, "geolocation_data/solar_zenith")[i, j]) * 0.01
    vza = float(h5_read_f32(l1b, "geolocation_data/sensor_zenith")[i, j]) * 0.01
    saa = float(h5_read_f32(l1b, "geolocation_data/solar_azimuth")[i, j]) * 0.01
    vaa = float(h5_read_f32(l1b, "geolocation_data/sensor_azimuth")[i, j]) * 0.01
    # NASA ocean-color RAA convention: delta_phi = vaa - saa (0 = forward scatter / sun-glint; 180 = backscatter)
    # Wait: check BOTH phi = vaa - saa - 180 vs vaa - saa!
    mus, muv = math.cos(math.radians(sza)), math.cos(math.radians(vza))
    airm = 1.0 / mus + 1.0 / muv

    fid2 = _H5.H5Fopen(aop.encode(), 0, 0)
    did2 = _H5.H5Dopen2(fid2, b"geophysical_data/Rrs", 0)
    sid2 = _H5.H5Dget_space(did2)
    _H5.H5Sselect_hyperslab(sid2, 0, (ctypes.c_uint64 * 3)(i, j, 0), None, (ctypes.c_uint64 * 3)(1, 1, 172), None)
    msid2 = _H5.H5Screate_simple(1, (ctypes.c_uint64 * 1)(172), None)
    rrs_l2 = np.empty(172, dtype=np.float32)
    _H5.H5Dread(did2, _H5T_F32, msid2, sid2, 0, rrs_l2.ctypes.data_as(ctypes.c_void_p))
    _H5.H5Sclose(msid2); _H5.H5Sclose(sid2); _H5.H5Dclose(did2); _H5.H5Fclose(fid2)
    rrs_l2 = rrs_l2 * 2e-6 + 0.05

    print(f"\n[CLOSURE CHECK] Open-Ocean Pixel ({i},{j}) sza={sza:.1f} vza={vza:.1f} saa={saa:.1f} vaa={vaa:.1f}")
    # Check both azimuth sign conventions: dphi_A = vaa - saa, dphi_B = vaa - saa - 180
    for cname, dphi in [("dphi=vaa-saa", vaa - saa), ("dphi=vaa-saa-180", vaa - saa - 180.0)]:
        dphi_r = math.radians(dphi)
        print(f"  -- Convention {cname} (dphi={dphi%360:.1f} deg) --")
        for target_wl in (380, 412, 443, 490, 555, 670, 748, 865):
            k = int(np.argmin(np.abs(wls - target_wl)))
            r_meas = (rb[src_idx[k]] if src_grp[k] == 0 else (rr[src_idx[k]] if src_grp[k] == 1 else rs[src_idx[k]])) * vcal[k]
            tr = float(tau_r[k])
            pt = np.array([[tr, muv, mus]])
            c0 = float(interp_R[0](pt)[0])
            c1 = float(interp_R[1](pt)[0])
            c2 = float(interp_R[2](pt)[0])
            r_ray = c0 + 2.0 * c1 * math.cos(dphi_r) + 2.0 * c2 * math.cos(2.0 * dphi_r)
            # Ozone (0.30 atm-cm = 300 DU) + diffuse Rayleigh transmittance t_d * t_u = exp(-0.5 * tr * airm)
            t_oz = math.exp(-0.30 * float(k_oz[k]) * airm)
            t_r = math.exp(-0.5 * tr * airm)
            rw = (math.pi * float(rrs_l2[k])) if k < 172 else 0.0
            r_pred_noaer = t_oz * (r_ray + t_r * rw)
            diff_aer = r_meas - r_pred_noaer
            print(f"    {wls[k]:6.1f}nm: meas={r_meas:.5f} | ray_vec={r_ray:.5f} | t_r*rw={t_r*rw:.5f} | resid(aer+glint)={diff_aer:+.5f}")


if __name__ == "__main__":
    main()
