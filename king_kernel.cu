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

constexpr size_t TILE_SIZE = 128;         // samples per side of the output tile
constexpr size_t THREADS_PER_BLOCK = 256; // 8 warps
constexpr size_t WORDS_PER_STAGE = 4;     // words per sample in shared memory

__host__ void callKernel(uint64_t *hom, uint64_t *hasA2, size_t numSamples,
                         size_t wordsPerSample) {

  // allocate memory
  size_t homBytes = sizeof(uint64_t) * numSamples * wordsPerSample;
  size_t hasA2Bytes = sizeof(uint64_t) * numSamples * wordsPerSample;

  uint64_t *hom_d, *hasA2_d;

  CK(cudaMalloc(&hom_d, homBytes));
  CK(cudaMalloc(&hasA2_d, hasA2Bytes));

  // copy to gpu
  CK(cudaMemcpy(hom_d, hom, homBytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(hasA2_d, hasA2, hasA2Bytes, cudaMemcpyHostToDevice));

  size_t tilesPerSide = (numSamples + TILE_SIZE - 1) / TILE_SIZE;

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

  kernel<<<grid, block>>>(hom_d, hasA2_d, tiles_d, numSamples, wordsPerSample);

  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    std::cerr << "Error: " << cudaGetErrorString(e);
    std::exit(1);
  }

  // free memory
  CK(cudaFree(hom_d));
  CK(cudaFree(hasA2_d));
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
  const size_t numSamples = samples.size();
  auto raw = readBed(prefix + ".bed", bim, numSamples);
  auto g = buildPlanes(raw, bim, numSamples);

  callKernel(g.hom.data(), g.hasA2.data(), numSamples, g.wordsPerSample);

  printHeader();
}
