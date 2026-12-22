#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

constexpr size_t BITS_PER_WORD = 64;                                  // one uint64_t
constexpr size_t MMA_SAMPLES = 8;                                     // rows (and columns) per bmma_sync
constexpr size_t MMA_BITS_PER_SAMPLE = 128;                           // bits per sample per bmma_sync
constexpr size_t WORDS_PER_MMA = MMA_BITS_PER_SAMPLE / BITS_PER_WORD; // how many uint64s are taken per sample for one bmma_sync

struct BimInfo {
  size_t count{0};
  std::vector<size_t> keep{};
};

struct Genotypes {

  size_t numSamples{0};
  size_t wordsPerSample{0};
  size_t paddedSamples{0};

  std::vector<uint64_t> hom{};
  std::vector<uint64_t> hasA2{};
};

struct PairCounts {
  uint32_t nsnp{0};     // SNPs where neither is missing
  uint32_t ibs0{0};     // opposite homo
  uint32_t hethet{0};   // both het
  uint32_t het1hom2{0}; // first is het, second is homo
  uint32_t het2hom1{0}; // second is het, first is homo
};

struct Sample {
  std::string fid{};
  std::string iid{};
};

constexpr size_t roundUp(size_t n, size_t multiple) {
  return (n + multiple - 1) / multiple * multiple;
}

inline std::vector<Sample> readFam(const std::string &p) {
  std::ifstream in(p);
  // check if open
  if (!in.is_open()) {
    std::cerr << "could not open file: " << p << '\n';
    std::exit(1);
  }
  std::vector<Sample> samples;
  std::string line;
  while (std::getline(in, line)) {
    // make input stream
    std::istringstream s(line);
    Sample sample;
    if (!(s >> sample.fid >> sample.iid))
      continue;

    samples.push_back(sample);
  }
  return samples;
}

inline bool isAutosome(std::string chrom) {
  if (chrom.rfind("chr", 0) == 0)
    chrom = chrom.substr(3);

  for (unsigned char c : chrom) {
    if (!std::isdigit(c))
      return false;
  }

  // check size before stoi
  if (chrom.empty() || chrom.size() > 2)
    return false;

  int n = std::stoi(chrom);
  return !((n > 22) || (n < 1));
}

inline BimInfo readBim(const std::string &p) {
  std::ifstream in(p);
  // check if open
  if (!in.is_open()) {
    std::cerr << "could not open file: " << p << '\n';
    std::exit(1);
  }
  BimInfo out;
  std::string line;
  while (std::getline(in, line)) {
    // count non empty lines
    if (!line.empty()) {
      std::string chrom;
      std::istringstream s(line);
      s >> chrom;
      if (isAutosome(chrom))
        out.keep.push_back(out.count);
      out.count++;
    }
  }
  return out;
}

inline std::vector<uint8_t> readBed(const std::string &p, const BimInfo &b,
                                    size_t numSamples) {
  std::ifstream in(p, std::ios::binary);
  // check if open
  if (!in.is_open()) {
    std::cerr << "could not open file: " << p << '\n';
    std::exit(1);
  }

  size_t bytes_per_snp = (numSamples + 3) / 4;
  size_t total_bytes = 3 + bytes_per_snp * b.count;
  std::vector<uint8_t> raw(total_bytes);

  in.read(reinterpret_cast<char *>(raw.data()), total_bytes);

  // check size is right
  size_t bytes_got = static_cast<size_t>(in.gcount());
  if (bytes_got != total_bytes) {
    std::cerr << "file is wrong size. Got: " << bytes_got
              << " Expected: " << total_bytes;
    std::exit(1);
  }

  // check first bytes
  if (raw[0] != 0x6c || raw[1] != 0x1b || raw[2] != 0x01) {
    std::cerr << "magic bytes don't match\n";
    std::exit(1);
  }

  return raw;
}

inline int genotypeCode(const std::vector<uint8_t> &raw, size_t bytes_per_snp,
                        size_t v, size_t s) {
  uint8_t byte = raw[3 + v * bytes_per_snp + s / 4];
  // sample 0 of each byte sits in the lowest two bits
  return (byte >> ((s % 4) * 2)) & 3;
}

inline Genotypes buildPlanes(const std::vector<uint8_t> &raw, const BimInfo &b,
                             size_t numSamples) {

  size_t bytes_per_snp = (numSamples + 3) / 4;
  size_t numSnps = b.keep.size();

  Genotypes g;
  g.numSamples = numSamples;
  g.wordsPerSample = roundUp(numSnps, MMA_BITS_PER_SAMPLE) / BITS_PER_WORD;
  g.paddedSamples = roundUp(numSamples, MMA_SAMPLES);

  g.hom.assign(g.paddedSamples * g.wordsPerSample, 0);
  g.hasA2.assign(g.paddedSamples * g.wordsPerSample, 0);

  for (size_t v = 0; v < numSnps; ++v) {
    size_t word = v / 64;
    uint64_t bit = uint64_t(1) << (v % 64);

    for (size_t s = 0; s < numSamples; ++s) {
      int code = genotypeCode(raw, bytes_per_snp, b.keep[v], s);
      if (code == 0 || code == 3)
        g.hom[s * g.wordsPerSample + word] |= bit;
      if (code == 2 || code == 3)
        g.hasA2[s * g.wordsPerSample + word] |= bit;
    }
  }

  return g;
}

inline double calculateKinship(const PairCounts &pc) {
  double het_a = pc.hethet + pc.het1hom2;
  double het_b = pc.hethet + pc.het2hom1;
  double kinship = NAN;

  if (!(het_a == 0 || het_b == 0)) {
    kinship = 0.5 - (4.0 * pc.ibs0 + pc.het1hom2 + pc.het2hom1) /
                        (4.0 * std::min(het_a, het_b));
  }

  return kinship;
}

inline void printHeader() {
  std::cout << "#FID1\tIID1\tFID2\tIID2\tNSNP\tHETHET\tIBS0\tKINSHIP\n";
}

inline void printPair(const Sample &a, const Sample &b, const PairCounts &c) {
  double n = static_cast<double>(c.nsnp);
  std::cout << a.fid << '\t' << a.iid << '\t' << b.fid << '\t' << b.iid << '\t'
            << c.nsnp << '\t' << c.hethet / n << '\t' << c.ibs0 / n << '\t'
            << calculateKinship(c) << '\n';
}
