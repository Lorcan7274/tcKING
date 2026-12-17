#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "king_common.h"

PairCounts countPair(const Genotypes &g, size_t a, size_t b) {
  PairCounts c;
  for (size_t w = 0; w < g.wordsPerSample; ++w) {
    uint64_t homA = g.hom[a * g.wordsPerSample + w];
    uint64_t hasA2A = g.hasA2[a * g.wordsPerSample + w];
    uint64_t homB = g.hom[b * g.wordsPerSample + w];
    uint64_t hasA2B = g.hasA2[b * g.wordsPerSample + w];

    // het = has the second allele, but is not homozygous
    uint64_t hetA = hasA2A & ~homA;
    uint64_t hetB = hasA2B & ~homB;

    // a genotype is present if either of its two bits is set
    c.nsnp += __builtin_popcountll((homA | hasA2A) & (homB | hasA2B));
    // both homozygous, for different alleles
    c.ibs0 += __builtin_popcountll(homA & homB & (hasA2A ^ hasA2B));
    c.hethet += __builtin_popcountll(hetA & hetB);
    c.het1hom2 += __builtin_popcountll(hetA & homB);
    c.het2hom1 += __builtin_popcountll(hetB & homA);
  }
  return c;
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

  printHeader();
  for (size_t a = 0; a < numSamples; ++a) {
    for (size_t b = a + 1; b < numSamples; ++b) {
      printPair(samples[a], samples[b], countPair(g, a, b));
    }
  }
}
