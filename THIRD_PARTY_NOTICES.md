# Third-Party Data & Scientific Notices

`pace-gpu` is an original C++/CUDA and Python implementation released under the MIT License. It validates against and operates on publicly distributed Earth-observation datasets whose own terms and attributions apply:

## Satellite & In-Situ Datasets

- **NASA PACE OCI Level-1B (V3) & Level-2 (V3.2 OC_AOP, OC_BGC, OC_IOP):**
  Distributed by the NASA Ocean Biology Distributed Active Archive Center (OB.DAAC), Goddard Space Flight Center. Raw NetCDF-4 granules are not redistributed in this repository; users fetch them directly from NASA Earthdata via `fetch_pace.py`. Derived compact visual tiles in `web/data/` are generated from our own GPU retrievals of granules `PACE_OCI.20250625T162519.L1B.V3.nc` and `PACE_OCI.20250616T205822.L1B.V3.nc`.
- **AERONET-OC (Version 3 Level 1.5 SeaPRISM):**
  Ground-truth normalized water-leaving radiance (`Lwn_f/Q`) and aerosol optical depth from the NASA Aerosol Robotic Network – Ocean Color (`https://aeronet.gsfc.nasa.gov/`):
  - **LISCO** (Long Island Sound Coastal Observatory): PIs Sam Ahmed and Alex Gilerson (CCNY).
  - **USC_SEAPRISM** (University of Southern California): PIs Burton Jones and Matthew Ragan.

## Scientific Algorithms & References

- **Vector 3-Stokes Rayleigh Adding–Doubling:** de Haan, J. F., Bosma, P. B., & Hovenier, J. W. (1987), *Astron. Astrophys.*, 183, 371–391.
- **Delta-M Scaling & 2-Layer Coupled Atmosphere–Ocean RT:** Wiscombe, W. J. (1977), *J. Atmos. Sci.*, 34, 1408–1422; Gordon, H. R., & Wang, M. (1994), *Appl. Opt.*, 33, 443–452; Ahmad, Z., et al. (2010), *Appl. Opt.*, 49, 5545–5560.
- **Mie Scattering:** Bohren, C. F., & Huffman, D. R. (1983), *Absorption and Scattering of Light by Small Particles*, Wiley.
- **Underwater Bio-Optical Model & Chlorophyll Algorithms:** Lee, Z., Carder, K. L., & Arnone, R. A. (2002), *Appl. Opt.*, 41, 5755–5772; Bricaud, A., et al. (1998), *J. Geophys. Res.*, 103, 31033–31044; Ciotti, A. M., et al. (2002), *Limnol. Oceanogr.*, 47, 404–417; Hu, C., Lee, Z., & Franz, B. (2012), *J. Geophys. Res.*, 117, C01011; O'Reilly, J. E., & Werdell, P. J. (2019), *Remote Sens. Environ.*, 229, 32–47.

## Linked Libraries

- **HDF5** (BSD-style license, The HDF Group) and **zlib** (zlib License) are dynamically linked at build/runtime and not bundled in this repository.
