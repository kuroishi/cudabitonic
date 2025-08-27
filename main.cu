#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

/*
  % /usr/local/cuda/bin/nvcc -o checkcudaprop checkcudaprop.cc -I/usr/local/cuda/include
  nvcc warning : Support for offline compilation for architectures prior to '<compute/sm/lt
  o>_75' will be removed in a future release (Use -Wno-deprecated-gpu-targets to suppress w
  arning).
  % ./checkcudaprop
  Device: NVIDIA GeForce RTX 4060 Ti
  Maximum number of threads per block:1024
  Max dimension size of a thread block (x,y,z): (1024,1024,64)
  Max dimension size of a grid size    (x,y,z): (2147483647,65535,65535)
*/

/*
  % /usr/local/cuda/bin/__nvcc_device_query
  89
*/

#define N 1024

__global__
void bitonic_sort_kernel(int *a, int dist, int main_block_idx) {
  //printf("dist: %d\n", dist);
  //printf("a[0]: %d\n", a[0]);
  //a[0] = 10;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  bool up = ((idx >> main_block_idx) & 2) == 0;
  if ((idx & dist) == 0 && (a[idx] > a[idx | dist]) == up) {
    int t = a[idx];
    a[idx] = a[idx | dist];
    a[idx | dist] = t;
  }
}

int init(int *a) {
  int idx = 0;
  char buf[16];
  FILE *fp = fdopen(0, "r");
  if (fp == NULL) {
    fprintf(stderr, "error\n");
    return -1;
  }
  while (fgets(buf, sizeof(buf), stdin) != NULL) {
    if (sscanf(buf, "%d", &a[idx++]) != 1) {
      fprintf(stderr, "error\n");
      return -1;
    }
    if (idx == N * 8192) {
      break;
    }
  }
  fclose(fp);
  return 0;
}

int main(int argc, char *argv[])
{
  int a[N * 8192];
  int *d_a;

  init(a);

  // alloc memory for cuda
  cudaMalloc((void **)&d_a, N * 8192 * sizeof(int));

  // copy memory host -> device
  cudaMemcpy(d_a, a, N * 8192 * sizeof(int), cudaMemcpyHostToDevice);

  for (int i = 0; i < (int)log2(N * 8192); i++) {
    for (int j = 0; j <= i; j++) {
      int dist = 1 << (i - j);
      // call parallel function
      bitonic_sort_kernel<<<8192, N>>>(d_a, dist, i);
      // wait
      cudaDeviceSynchronize();
    }
  }
  // copy memory device -> host
  cudaMemcpy(a, d_a, N * 8192 * sizeof(int), cudaMemcpyDeviceToHost);

  for (int i = 0; i < N * 8192; i++) {
    printf("a[%d] = %d\n", i, a[i]);
  }

  // free memory
  cudaFree(d_a);

  return 0;
}
