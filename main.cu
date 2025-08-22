#include <stdio.h>
#include <stdlib.h>

/*
% /usr/local/cuda/bin/__nvcc_device_query
89
*/

__global__ void bitonic_sort_kernel() {
  printf("hello, GPU world!\n");
}

int main()
{
  //printf("hello, world!\n");
  bitonic_sort_kernel<<<1, 1>>>();
  cudaDeviceSynchronize();

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(err));
    return -1;
  }

  return 0;
}
