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

struct BimInfo {
  size_t count{0};
  std::vector<size_t> keep{};
};

struct Genotypes {

  size_t N{0};
  size_t W{0};

  std::vector<uint64_t> hom{};
  std::vector<uint64_t> r2h{};
};

struct PairCounts {
  size_t nsnp{0};     // SNPs where neither is missing
  size_t ibs0{0};     // opposite homo
  size_t hethet{0};   // both het
  size_t het1hom2{0}; // first is het, second is homo
  size_t het2hom1{0}; // second is het, first is homo
};

struct Sample {
  std::string fid{};
  std::string iid{};
};

std::vector<Sample> readFam(const std::string &p) {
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

bool isAutosome(std::string chrom) {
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

BimInfo readBim(const std::string &p) {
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

std::vector<uint8_t> readBed(const std::string &p, const BimInfo &b, size_t N) {
  std::ifstream in(p, std::ios::binary);
  // check if open
  if (!in.is_open()) {
    std::cerr << "could not open file: " << p << '\n';
    std::exit(1);
  }

  size_t bytes_per_snp = (N + 3) / 4;
  size_t total_bytes = 3 + bytes_per_snp * b.count;
  std::vector<uint8_t> raw(total_bytes);

  in.read(reinterpret_cast<char *>(raw.data()), total_bytes);

  // check size is right
  size_t bytes_got = static_cast<size_t>(in.gcount());
  if (bytes_got != total_bytes) {
    std::cerr << "file is wrong size. Got: " << bytes_got << " Expected: " << total_bytes;
    std::exit(1);
  }

  // check first bytes
  if (raw[0] != 0x6c || raw[1] != 0x1b || raw[2] != 0x01) {
    std::cerr << "magic bytes don't match\n";
    std::exit(1);
  }

  return raw;
}

int genotypeCode(const std::vector<uint8_t> &raw, size_t bytes_per_snp,
                 size_t v, size_t s) {
  uint8_t byte = raw[3 + v * bytes_per_snp + s / 4];
  // sample 0 of each byte sits in the lowest two bits
  return (byte >> ((s % 4) * 2)) & 3;
}

Genotypes buildPlanes(const std::vector<uint8_t> &raw, const BimInfo &b,
                      size_t N) {

  size_t bytes_per_snp = (N + 3) / 4;
  size_t M = b.keep.size();

  Genotypes g;
  g.N = N;
  g.W = (M + 63) / 64;

  g.hom.assign(g.N * g.W, 0);
  g.r2h.assign(g.N * g.W, 0);

  for (size_t v = 0; v < M; ++v) {
    size_t word = v / 64;
    uint64_t bit = uint64_t(1) << (v % 64);

    for (size_t s = 0; s < N; ++s) {
      int code = genotypeCode(raw, bytes_per_snp, b.keep[v], s);
      if (code == 0 || code == 3)
        g.hom[s * g.W + word] |= bit;
      if (code == 2 || code == 3)
        g.r2h[s * g.W + word] |= bit;
    }
  }

  return g;
}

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

double calculateKinship(const PairCounts &pc) {
  double het_a = pc.hethet + pc.het1hom2;
  double het_b = pc.hethet + pc.het2hom1;
  double kinship = NAN;

  if (!(het_a == 0 || het_b == 0)) {
    kinship = 0.5 - (4.0 * pc.ibs0 + pc.het1hom2 + pc.het2hom1) / (4.0 * std::min(het_a, het_b));
  }

  return kinship;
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

  std::cout << "#FID1\tIID1\tFID2\tIID2\tNSNP\tHETHET\tIBS0\tKINSHIP\n";
  for (size_t a = 0; a < N; ++a) {
    for (size_t b = a + 1; b < N; ++b) {
      PairCounts c = countPair(g, a, b);
      double n = static_cast<double>(c.nsnp);
      std::cout << samples[a].fid << '\t' << samples[a].iid << '\t'
                << samples[b].fid << '\t' << samples[b].iid << '\t' << c.nsnp
                << '\t'
                << c.hethet / n << '\t' << c.ibs0 / n << '\t'
                << calculateKinship(c) << '\n';
    }
  }
}
