#include <stdio.h>
#include <stdlib.h>

/*
% /usr/local/cuda/bin/__nvcc_device_query
89
*/

__global__ void bitonic_sort_kernel(int *a, int *b, int *c) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    c[idx] = a[idx] + b[idx];
}

int main()
{

  const int N = 16;
  int a[N], b[N], c[N];
  int *d_a, *d_b, *d_c;

  for (int i = 0; i < N; i++) {
    a[i] = i;
    b[i] = i * 2;
  }

  cudaMalloc((void **)&d_a, N * sizeof(int));
  cudaMalloc((void **)&d_b, N * sizeof(int));
  cudaMalloc((void **)&d_c, N * sizeof(int));

  cudaMemcpy(d_a, a, N * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, b, N * sizeof(int), cudaMemcpyHostToDevice);

  int blockSize = 4;
  int gridSize = (N + blockSize - 1) / blockSize;

  bitonic_sort_kernel<<<gridSize, blockSize>>>(d_a, d_b, d_c);
  cudaMemcpy(c, d_c, N * sizeof(int), cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();

  for (int i = 0; i < N; i++) {
    printf("c[%d] = %d\n", i, c[i]);
  }

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(err));
    return -1;
  }
  
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);

  return 0;
}
