CC = /usr/local/cuda/bin/nvcc

all: main.cu
	$(CC) -arch=sm_89 -o bitonic $<

.PHONY: clean
clean:
	-rm bitonic *~
