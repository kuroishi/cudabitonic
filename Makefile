CC = /usr/local/cuda/bin/nvcc

all: main.cu
	$(CC) -o bitonic $<

.PHONY: clean
clean:
	-rm bitonic *~
