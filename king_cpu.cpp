#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "king_common.h"

PairCounts countPair(const Genotypes &g, size_t a, size_t b) {
  PairCounts c;
  for (size_t w = 0; w < g.W; ++w) {
    uint64_t hom_a = g.hom[a * g.W + w];
    uint64_t r2h_a = g.r2h[a * g.W + w];
    uint64_t hom_b = g.hom[b * g.W + w];
    uint64_t r2h_b = g.r2h[b * g.W + w];

    // het = has the second allele, but is not homozygous
    uint64_t het_a = r2h_a & ~hom_a;
    uint64_t het_b = r2h_b & ~hom_b;

    // a genotype is present if either of its two bits is set
    c.nsnp += __builtin_popcountll((hom_a | r2h_a) & (hom_b | r2h_b));
    // both homozygous, for different alleles
    c.ibs0 += __builtin_popcountll(hom_a & hom_b & (r2h_a ^ r2h_b));
    c.hethet += __builtin_popcountll(het_a & het_b);
    c.het1hom2 += __builtin_popcountll(het_a & hom_b);
    c.het2hom1 += __builtin_popcountll(het_b & hom_a);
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
  const size_t N = samples.size();
  auto raw = readBed(prefix + ".bed", bim, N);
  auto g = buildPlanes(raw, bim, N);

  printHeader();
  for (size_t a = 0; a < N; ++a) {
    for (size_t b = a + 1; b < N; ++b) {
      printPair(samples[a], samples[b], countPair(g, a, b));
    }
  }
}
