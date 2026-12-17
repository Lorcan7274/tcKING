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

constexpr size_t THREADS_PER_SIDE = 16; // the block is 16 x 16 threads
constexpr size_t PAIRS_PER_SIDE = 2;    // side of the register tile
constexpr size_t WORDS_PER_STAGE = 4;   // words per sample in shared memory

constexpr size_t THREADS_PER_BLOCK = THREADS_PER_SIDE * THREADS_PER_SIDE;
// samples per side of the output tile that one block computes
constexpr size_t TILE_SIZE = THREADS_PER_SIDE * PAIRS_PER_SIDE;

__global__ void kernel(const uint64_t *hom, const uint64_t *hasA2,
                       const uint2 *tiles, PairCounts *pairCounts,
                       const size_t numSamples, const size_t wordsPerSample) {

  // rows 0 to TILE_SIZE - 1 hold the A panel, the other rows hold the B panel
  constexpr size_t PANEL_ROWS = 2 * TILE_SIZE;
  constexpr size_t WORDS_PER_PLANE = PANEL_ROWS * WORDS_PER_STAGE;
  __shared__ uint64_t homShared[PANEL_ROWS][WORDS_PER_STAGE];
  __shared__ uint64_t hasA2Shared[PANEL_ROWS][WORDS_PER_STAGE];

  uint2 tile = tiles[blockIdx.x];
  size_t firstSampleA = tile.x * TILE_SIZE;
  size_t firstSampleB = tile.y * TILE_SIZE;

  // first pair of this thread's register tile, in the output tile
  size_t firstRow = (threadIdx.x / THREADS_PER_SIDE) * PAIRS_PER_SIDE;
  size_t firstCol = (threadIdx.x % THREADS_PER_SIDE) * PAIRS_PER_SIDE;

  // one set of accumulators for each pair of the register tile
  PairCounts counts[PAIRS_PER_SIDE][PAIRS_PER_SIDE];

  for (size_t w = 0; w < wordsPerSample; w += WORDS_PER_STAGE) {

    // staging: the threads divide the words of the two planes between them
    for (size_t load = threadIdx.x; load < 2 * WORDS_PER_PLANE;
         load += THREADS_PER_BLOCK) {
      size_t loadRow = (load % WORDS_PER_PLANE) / WORDS_PER_STAGE;
      size_t loadWord = load % WORDS_PER_STAGE;
      size_t loadSample = (loadRow < TILE_SIZE)
                              ? firstSampleA + loadRow
                              : firstSampleB + (loadRow - TILE_SIZE);

      // load zero if the sample or the word does not exist
      bool inRange = loadSample < numSamples && w + loadWord < wordsPerSample;
      size_t globalIndex = loadSample * wordsPerSample + w + loadWord;
      if (load < WORDS_PER_PLANE)
        homShared[loadRow][loadWord] = inRange ? hom[globalIndex] : 0;
      else
        hasA2Shared[loadRow][loadWord] = inRange ? hasA2[globalIndex] : 0;
    }
    __syncthreads(); // wait until all words are in shared memory

    for (size_t word = 0; word < WORDS_PER_STAGE; ++word) {

      // load the samples of the register tile one time
      uint64_t homA[PAIRS_PER_SIDE], hasA2A[PAIRS_PER_SIDE];
      uint64_t homB[PAIRS_PER_SIDE], hasA2B[PAIRS_PER_SIDE];
      for (size_t i = 0; i < PAIRS_PER_SIDE; ++i) {
        homA[i] = homShared[firstRow + i][word];
        hasA2A[i] = hasA2Shared[firstRow + i][word];
        homB[i] = homShared[TILE_SIZE + firstCol + i][word];
        hasA2B[i] = hasA2Shared[TILE_SIZE + firstCol + i][word];
      }

      // use them again for each pair (i, j)
      for (size_t i = 0; i < PAIRS_PER_SIDE; ++i) {
        for (size_t j = 0; j < PAIRS_PER_SIDE; ++j) {
          PairCounts &c = counts[i][j];

          // het = has the second allele, but is not homozygous
          uint64_t hetA = hasA2A[i] & ~homA[i];
          uint64_t hetB = hasA2B[j] & ~homB[j];

          // a genotype is present if either of its two bits is set
          c.nsnp += __popcll((homA[i] | hasA2A[i]) & (homB[j] | hasA2B[j]));
          // both homozygous, for different alleles
          c.ibs0 += __popcll(homA[i] & homB[j] & (hasA2A[i] ^ hasA2B[j]));
          c.hethet += __popcll(hetA & hetB);
          c.het1hom2 += __popcll(hetA & homB[j]);
          c.het2hom1 += __popcll(hetB & homA[i]);
        }
      }
    }
    __syncthreads(); // wait before the next stage overwrites shared memory
  }

  for (size_t i = 0; i < PAIRS_PER_SIDE; ++i) {
    for (size_t j = 0; j < PAIRS_PER_SIDE; ++j) {
      size_t sampleA = firstSampleA + firstRow + i;
      size_t sampleB = firstSampleB + firstCol + j;
      // write each pair one time only, and ignore samples past the end
      if (sampleA < sampleB && sampleB < numSamples)
        pairCounts[sampleA * numSamples + sampleB] = counts[i][j];
    }
  }
}

__host__ void callKernel(uint64_t *hom, uint64_t *hasA2, PairCounts *pairCounts,
                         size_t numSamples, size_t wordsPerSample) {

  // allocate memory
  size_t homBytes = sizeof(uint64_t) * numSamples * wordsPerSample;
  size_t hasA2Bytes = sizeof(uint64_t) * numSamples * wordsPerSample;
  size_t pairCountsBytes = sizeof(PairCounts) * numSamples * numSamples;

  uint64_t *hom_d, *hasA2_d;
  PairCounts *pairCounts_d;

  CK(cudaMalloc(&hom_d, homBytes));
  CK(cudaMalloc(&hasA2_d, hasA2Bytes));
  CK(cudaMalloc(&pairCounts_d, pairCountsBytes));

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

  kernel<<<grid, block>>>(hom_d, hasA2_d, tiles_d, pairCounts_d, numSamples,
                          wordsPerSample);

  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    std::cerr << "Error: " << cudaGetErrorString(e);
    std::exit(1);
  }
  // copy the results back

  CK(cudaMemcpy(pairCounts, pairCounts_d, pairCountsBytes,
                cudaMemcpyDeviceToHost));

  // free memory
  CK(cudaFree(hom_d));
  CK(cudaFree(hasA2_d));
  CK(cudaFree(pairCounts_d));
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

  // one result slot per (sampleA, sampleB), filled in by the GPU
  std::vector<PairCounts> pairCounts(numSamples * numSamples);
  callKernel(g.hom.data(), g.hasA2.data(), pairCounts.data(), numSamples,
             g.wordsPerSample);

  printHeader();
  for (size_t sampleA = 0; sampleA < numSamples; ++sampleA) {
    for (size_t sampleB = sampleA + 1; sampleB < numSamples; ++sampleB) {
      printPair(samples[sampleA], samples[sampleB],
                pairCounts[sampleA * numSamples + sampleB]);
    }
  }
}
