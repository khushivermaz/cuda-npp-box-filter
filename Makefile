COMPILER     = nvcc
CUDA_INC     = /usr/local/cuda/include
CUDA_LIB     = /usr/local/cuda/lib64
OPENCV_FLAGS = $(shell pkg-config --cflags --libs opencv4 2>/dev/null || \
               pkg-config --cflags --libs opencv 2>/dev/null)
COMPILER_FLAGS = -I./ -I$(CUDA_INC) --std c++17 -O2 \
                 $(OPENCV_FLAGS) \
                 -lnppif -lnppc -lnppig -lcudart

TARGET = box_filter.exe

.PHONY: all clean build run

all: clean build

build: box_filter.cu box_filter.h
	$(COMPILER) $(COMPILER_FLAGS) box_filter.cu -o $(TARGET)

clean:
	rm -f $(TARGET)
	rm -rf output/

run: build
	bash run.sh

help:
	@echo "Usage: ./$(TARGET) [options]"
	@echo "  -i <dir>   Input directory  (default: input)"
	@echo "  -o <dir>   Output directory (default: output)"
	@echo "  -w <int>   Filter width     (default: 5)"
	@echo "  -H <int>   Filter height    (default: 5)"
	@echo "  -n <int>   Max images       (default: 10)"
