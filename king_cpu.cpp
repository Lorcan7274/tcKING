#include <cctype>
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

std::vector<std::string> readFam(const std::string &p) {
  std::ifstream in(p);
  // check if open
  if (!in.is_open()) {
    std::cerr << "could not open file: " << p << '\n';
    std::exit(1);
  }
  std::vector<std::string> iids;
  std::string line;
  while (std::getline(in, line)) {
    // make input stream
    std::istringstream s(line);
    std::string fid, iid;
    if (!(s >> fid >> iid))
      continue;

    iids.push_back(iid);
  }
  return iids;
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

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <bfile prefix>\n";
    return 1;
  }
  const std::string prefix{argv[1]};

  auto iids = readFam(prefix + ".fam");
  if (iids.empty()) {
    std::cerr << "no samples in " << prefix << ".fam\n";
    return 1;
  }
  auto bim = readBim(prefix + ".bim");
  auto raw = readBed(prefix + ".bed", bim, iids.size());

  const size_t N = iids.size();
  const size_t bytes_per_snp = (N + 3) / 4;

  // Dump the genotype matrix, one row per sample, in the same format as
  // test/expected.txt. PLINK code -> character:
  //   0 (00) hom A1 -> '0'    1 (01) missing -> '.'
  //   2 (10) het    -> '1'    3 (11) hom A2  -> '2'
  const char symbol[4] = {'0', '.', '1', '2'};

  std::cout << N << " samples, " << bim.count << " SNPs\n";
  for (size_t s = 0; s < N; ++s) {
    std::cout << iids[s] << '\t';
    for (size_t v = 0; v < bim.count; ++v)
      std::cout << symbol[genotypeCode(raw, bytes_per_snp, v, s)];
    std::cout << '\n';
  }
}
