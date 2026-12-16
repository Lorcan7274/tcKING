#include "king_common.h"
#include <cstdint>

// stop with the file, line and reason if a CUDA call fails
#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e = (x);                                                       \
    if (e != cudaSuccess) {                                                    \
      std::cerr << __FILE__ << ':' << __LINE__ << ' ' << cudaGetErrorString(e) \
                << '\n';                                                       \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

__global__ void kernel(const uint64_t *hom, const uint64_t *r2h,
                       const uint2 *tiles, PairCounts *out, const size_t N,
                       const size_t W) {

  const size_t T = 16;

  uint2 tile = tiles[blockIdx.x];

  // flat to 2D
  int row = threadIdx.x / T;
  int col = threadIdx.x % T;

  size_t a = tile.x * T + row;
  size_t b = tile.y * T + col;

  // to avoid duplicates only count pairs where b > a
  //
  if (a < b && b < N) {

    PairCounts c;

    for (size_t w = 0; w < W; ++w) {
      uint64_t hom_a = hom[a * W + w];
      uint64_t r2h_a = r2h[a * W + w];
      uint64_t hom_b = hom[b * W + w];
      uint64_t r2h_b = r2h[b * W + w];

      // het = has the second allele, but is not homozygous
      uint64_t het_a = r2h_a & ~hom_a;
      uint64_t het_b = r2h_b & ~hom_b;

      // a genotype is present if either of its two bits is set
      c.nsnp += __popcll((hom_a | r2h_a) & (hom_b | r2h_b));
      // both homozygous, for different alleles
      c.ibs0 += __popcll(hom_a & hom_b & (r2h_a ^ r2h_b));
      c.hethet += __popcll(het_a & het_b);
      c.het1hom2 += __popcll(het_a & hom_b);
      c.het2hom1 += __popcll(het_b & hom_a);
    }
    out[a * N + b] = c;
  }
}

__host__ void callKernel(uint64_t *hom, uint64_t *r2h, PairCounts *out,
                         size_t N, size_t W) {

  // allocate memory
  size_t homDataSize = sizeof(uint64_t) * N * W;
  size_t r2hDataSize = sizeof(uint64_t) * N * W;
  size_t outDataSize = sizeof(PairCounts) * N * N;

  uint64_t *hom_d, *r2h_d;
  PairCounts *out_d;

  CK(cudaMalloc(&hom_d, homDataSize));
  CK(cudaMalloc(&r2h_d, r2hDataSize));
  CK(cudaMalloc(&out_d, outDataSize));

  // copy to gpu
  CK(cudaMemcpy(hom_d, hom, homDataSize, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(r2h_d, r2h, r2hDataSize, cudaMemcpyHostToDevice));

  const size_t T = 16;
  size_t numTiles = (N + T - 1) / T;

  std::vector<uint2> tiles;
  for (size_t ti = 0; ti < numTiles; ++ti) {
    for (size_t tj = ti; tj < numTiles; ++tj) {
      tiles.push_back(make_uint2(ti, tj));
    }
  }

  uint2 *tiles_d;
  size_t tiles_dDataSize = sizeof(uint2) * tiles.size();
  CK(cudaMalloc(&tiles_d, tiles_dDataSize));
  CK(cudaMemcpy(tiles_d, tiles.data(), tiles_dDataSize,
                cudaMemcpyHostToDevice));

  // call kernel

  dim3 block(256);
  dim3 grid(tiles.size());

  kernel<<<grid, block>>>(hom_d, r2h_d, tiles_d, out_d, N, W);

  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    std::cerr << "Error: " << cudaGetErrorString(e);
    std::exit(1);
  }
  // copy back out

  CK(cudaMemcpy(out, out_d, outDataSize, cudaMemcpyDeviceToHost));

  // free memory
  CK(cudaFree(hom_d));
  CK(cudaFree(r2h_d));
  CK(cudaFree(out_d));
  CK(cudaFree(tiles_d));
}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <bfile prefix>\n";
    return 1;
  }
  const std::string prefix{argv[1]};

  auto samples = readFam(prefix + ".fam");
  if (samples.empty()) {
    std::cerr << "no samples in " << prefix << ".fam\n";
    return 1;
  }
  auto bim = readBim(prefix + ".bim");
  const size_t N = samples.size();
  auto raw = readBed(prefix + ".bed", bim, N);
  auto g = buildPlanes(raw, bim, N);

  // one result slot per (a, b), filled in by the GPU
  std::vector<PairCounts> out(N * N);
  callKernel(g.hom.data(), g.r2h.data(), out.data(), N, g.W);

  printHeader();
  for (size_t a = 0; a < N; ++a) {
    for (size_t b = a + 1; b < N; ++b) {
      printPair(samples[a], samples[b], out[a * N + b]);
    }
  }
}
