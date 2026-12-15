# make          GPU benchmark + CPU reference
# make cpu_ref  CPU reference only (no CUDA needed)
# make test     CPU correctness tests
# make regs     registers and spills per kernel
ARCH ?= sm_89
NVFLAGS = -O3 -arch=$(ARCH) -std=c++17 -lineinfo
CXXFLAGS = -O3 -march=native -std=c++17 -fopenmp -Wall -Wno-unknown-pragmas -Icpu_ref/host_shim
CPU_SRC = cpu_ref/ik_cpu_ref.cpp ik_batch.cu cpu_ref/host_shim/cuda_runtime.h

.PHONY: all gpu cpu_ref test regs clean

all: gpu cpu_ref

gpu: build/ik_batch

cpu_ref: build/ik_cpu_ref build/libik_cpu_ref.so

build/ik_batch: ik_batch.cu
	mkdir -p build
	nvcc $(NVFLAGS) $< -o $@

build/ik_cpu_ref: $(CPU_SRC)
	mkdir -p build
	g++ $(CXXFLAGS) $< -o $@

build/libik_cpu_ref.so: $(CPU_SRC)
	mkdir -p build
	g++ $(CXXFLAGS) -fPIC -shared -DIK_REF_NO_MAIN $< -o $@

test: build/ik_cpu_ref
	./build/ik_cpu_ref test

regs:
	nvcc $(NVFLAGS) -Xptxas -v -c ik_batch.cu -o /dev/null

clean:
	rm -rf build
