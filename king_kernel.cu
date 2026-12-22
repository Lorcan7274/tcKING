#include "king_common.h"
#include <cstdint>
#include <mma.h>

using namespace nvcuda;

constexpr size_t TILE_SIZE = 128;         // samples per side of the output tile
constexpr size_t THREADS_PER_BLOCK = 256; // 8 warps
constexpr size_t WORDS_PER_STAGE = 4;     // words per sample in shared memory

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

__global__ void kernel(uint64_t *mixed, uint2 *tiles, int *counts, size_t paddedSamples,
                       size_t wordsPerSample) {

  uint2 tile = tiles[blockIdx.x];
  size_t tileRowStart = tile.x * TILE_SIZE;
  size_t tileColStart = tile.y * TILE_SIZE;
  unsigned warpId = threadIdx.x / 32;

  for (int square = warpId; square < 256; square += 8) {

    int row = tileRowStart + 8 * (square / 16);
    int col = tileColStart + 8 * (square % 16);

    // skip squares that do not contain samples
    if (row >= paddedSamples || col >= paddedSamples)
      continue;

    // skip repeat squares (0,8) == (8,0)
    if (row > col)
      continue;

    wmma::fragment<wmma::matrix_a, 8, 8, 128, wmma::experimental::precision::b1, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 8, 8, 128, wmma::experimental::precision::b1, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 8, 8, 128, int> sum;

    wmma::fill_fragment(sum, 0);

    for (int w = 0; w < wordsPerSample; w += WORDS_PER_MMA) {
      // mixed is array of all samples, row * wordsPerSample is same as row * width, w moves along each samples words
      uint64_t *stepA = mixed + row * wordsPerSample + w;
      uint64_t *stepB = mixed + col * wordsPerSample + w;
      wmma::load_matrix_sync(a, stepA, BITS_PER_WORD * wordsPerSample);
      wmma::load_matrix_sync(b, stepB, BITS_PER_WORD * wordsPerSample);
      wmma::bmma_sync(sum, a, b, sum, wmma::experimental::bmmaBitOpAND, wmma::experimental::bmmaAccumulateOpPOPC);
    }

    wmma::store_matrix_sync(counts + paddedSamples * row + col, sum, paddedSamples, wmma::mem_row_major);
  }
}

__host__ std::vector<int> callKernel(uint64_t *hom, uint64_t *hasA2, size_t paddedSamples,
                                     size_t wordsPerSample) {

  size_t numWords = paddedSamples * wordsPerSample;
  std::vector<uint64_t> mixed(numWords);
  for (size_t i = 0; i < numWords; i++) {
    // need hasA2 as hom is 0 when sample is unknown as well
    mixed[i] = hasA2[i] & ~hom[i];
  }

  // allocate memory
  size_t homBytes = sizeof(uint64_t) * paddedSamples * wordsPerSample;
  size_t hasA2Bytes = sizeof(uint64_t) * paddedSamples * wordsPerSample;
  size_t mixedBytes = sizeof(uint64_t) * mixed.size();
  size_t countsBytes = sizeof(int) * paddedSamples * paddedSamples;

  uint64_t *hom_d, *hasA2_d, *mixed_d;
  int *counts_d;

  CK(cudaMalloc(&hom_d, homBytes));
  CK(cudaMalloc(&hasA2_d, hasA2Bytes));
  CK(cudaMalloc(&mixed_d, mixedBytes));
  CK(cudaMalloc(&counts_d, countsBytes));

  // copy to gpu
  CK(cudaMemcpy(hom_d, hom, homBytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(hasA2_d, hasA2, hasA2Bytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(mixed_d, mixed.data(), mixedBytes, cudaMemcpyHostToDevice));

  size_t tilesPerSide = (paddedSamples + TILE_SIZE - 1) / TILE_SIZE;

  std::vector<uint2> tiles;
  for (size_t tileRow = 0; tileRow < tilesPerSide; ++tileRow) {
    for (size_t tileCol = tileRow; tileCol < tilesPerSide; ++tileCol) {
      tiles.push_back(make_uint2(tileRow, tileCol));
    }
  }

  uint2 *tiles_d;
  size_t tilesBytes = sizeof(uint2) * tiles.size();
  CK(cudaMalloc(&tiles_d, tilesBytes));
  CK(cudaMemcpy(tiles_d, tiles.data(), tilesBytes, cudaMemcpyHostToDevice));

  // call kernel

  dim3 block(THREADS_PER_BLOCK);
  dim3 grid(tiles.size());

  kernel<<<grid, block>>>(mixed_d, tiles_d, counts_d, paddedSamples, wordsPerSample);

  // copy back counts_d
  std::vector<int> counts(paddedSamples * paddedSamples);
  CK(cudaMemcpy(counts.data(), counts_d, countsBytes, cudaMemcpyDeviceToHost));

  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    std::cerr << "Error: " << cudaGetErrorString(e);
    std::exit(1);
  }

  // free memory
  CK(cudaFree(hom_d));
  CK(cudaFree(hasA2_d));
  CK(cudaFree(tiles_d));
  CK(cudaFree(mixed_d));
  CK(cudaFree(counts_d));

  return counts;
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
  const size_t numSamples = samples.size();
  auto raw = readBed(prefix + ".bed", bim, numSamples);
  auto g = buildPlanes(raw, bim, numSamples);

  std::vector<int> counts = callKernel(g.hom.data(), g.hasA2.data(), g.paddedSamples, g.wordsPerSample);

  printHeader();
}
