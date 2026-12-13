CUDA_DIR ?= /usr/local/cuda-11.8
NVCC     := $(CUDA_DIR)/bin/nvcc
ARCH     ?= sm_75
HDF5_DIR ?= /home/suzunik/anaconda3

NVCC_FLAGS := -O3 -arch=$(ARCH) -std=c++17 \
	-I$(HDF5_DIR)/include -L$(HDF5_DIR)/lib -Xlinker -rpath,$(HDF5_DIR)/lib

all: bin/pace-swath-gpu

bin/pace-swath-gpu: cuda/pace_swath_gpu.cu cuda/caos_rt.cuh cuda/pace_hdf5.hpp
	@mkdir -p bin
	$(NVCC) $(NVCC_FLAGS) cuda/pace_swath_gpu.cu -o $@ -lhdf5 -lz -lpthread

clean:
	rm -rf bin/pace-swath-gpu
