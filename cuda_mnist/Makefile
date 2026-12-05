NVCC ?= nvcc
SM ?= 90
AVX512 ?= 0
BUILD_DIR ?= build/sm-$(SM)-avx$(AVX512)

NVCCFLAGS := -O3 --std=c++17 -arch=sm_$(SM) --fmad=true -Xcompiler=-pthread
MODEL := -DC1=4 -DC2=8 -DHIDDEN=0 -DFUSE_INPUT_NORMALIZATION=1 -DFULL_REQUEST_GRAPH=1
ifeq ($(AVX512),1)
V8_CPUFLAGS := -Xcompiler=-mavx512f,-mavx512bw
endif
ifneq ($(CUDA_LIB_DIR),)
CUDA_LIB_FLAGS := -L"$(CUDA_LIB_DIR)"
endif
ifneq ($(CUDA_DRIVER_DIR),)
DRIVER_FLAGS := -L"$(CUDA_DRIVER_DIR)"
endif

.PHONY: all v7 v8
all: v7 v8
v7: $(BUILD_DIR)/v7-bench
v8: $(BUILD_DIR)/v8-bench

$(BUILD_DIR)/v7-bench: $(wildcard v7/*.cu v7/*.cuh) Makefile
	mkdir -p "$(BUILD_DIR)"
	$(NVCC) $(NVCCFLAGS) $(MODEL) -DCONV1_IMPL=4 -DCONV2_IMPL=1 \
		-DFC_WARP32=1 -DCPU_READ_THREADS=1 v7/v4_main.cu $(CUDA_LIB_FLAGS) -o "$@"

$(BUILD_DIR)/v8-bench: $(wildcard v8/*.cu v8/*.cuh) Makefile
	mkdir -p "$(BUILD_DIR)"
	$(NVCC) $(NVCCFLAGS) $(MODEL) $(V8_CPUFLAGS) -DFUSE_NETWORK=1 \
		-DNETWORK_IMPL=7 -DBINARY_INPUT=1 -DBINARY_IMAGES_PER_BLOCK=1 -DBINARY_THREADS=224 \
		-DCONV1_IMPL=4 -DCPU_READ_THREADS=1 v8/benchmark.cu $(CUDA_LIB_FLAGS) $(DRIVER_FLAGS) -lcuda -o "$@"
