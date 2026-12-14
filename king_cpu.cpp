#include <cctype>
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

  std::cout << iids.size() << " samples, first = " << iids[0]
            << '\n';
  std::cout << bim.count << " SNPs, " << bim.keep.size()
            << " autosomal\n";
}
