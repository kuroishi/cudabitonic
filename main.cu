#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

/*
% /usr/local/cuda/bin/__nvcc_device_query
89
*/

__global__
void bitonic_sort_kernel(int *a, int dist, int main_block_idx) {

  //printf("dist: %d\n", dist);
  //printf("a[0]: %d\n", a[0]);
  //a[0] = 10;

  bool up = ((threadIdx.x >> main_block_idx) & 2) == 0;

  if ((threadIdx.x & dist) == 0 && (a[threadIdx.x] > a[threadIdx.x | dist]) == up) {
    int t = a[threadIdx.x];
    a[threadIdx.x] = a[threadIdx.x | dist];
    a[threadIdx.x | dist] = t;
  }

  //  int idx = threadIdx.x + blockIdx.x * blockDim.x;
  //  ret = a[idx] + dist;
  //  printf("%d", ret);
}

int main()
{

  const uint32_t N = 4194304;
  int a[N] = {80,93,31,62,47,44,82,69,60,32,78,30,88,1,90,77};
  //  int c[N];
  int *d_a;
    //*d_c;
    //*d_b, *d_c;

  cudaMalloc((void **)&d_a, N * sizeof(int));
  //  cudaMalloc((void **)&d_b, N * sizeof(int));
  //  cudaMalloc((void **)&d_c, N * sizeof(int));

  cudaMemcpy(d_a, a, N * sizeof(int), cudaMemcpyHostToDevice);
  //  cudaMemcpy(d_b, b, N * sizeof(int), cudaMemcpyHostToDevice);

  //int blockSize = 1;
  //int gridSize = (N + blockSize - 1) / blockSize;

  for (int i = 0; i < 4; i++) {
    for (int j = 0; j <= i; j++) {
      int dist = 1 << (i - j);
      bitonic_sort_kernel<<<1, 16>>>(d_a, dist, i);
      cudaDeviceSynchronize();
    }
  }
  cudaMemcpy(a, d_a, N * sizeof(int), cudaMemcpyDeviceToHost);
  
  for (int i = 0; i < N; i++) {
    printf("a[%d] = %d\n", i, a[i]);
  }
  /*
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(err));
    return -1;
  }
  */
  
  cudaFree(d_a);
  //  cudaFree(d_b);
  //  cudaFree(d_c);

  return 0;
}
