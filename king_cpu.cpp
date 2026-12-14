#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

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

std::size_t countBimLines(const std::string &p) {
  std::ifstream in(p);
  // check if open
  if (!in.is_open()) {
    std::cerr << "could not open file: " << p << '\n';
    std::exit(1);
  }
  std::size_t count{0};
  std::string line;
  while (std::getline(in, line)) {
    // count non empty lines
    if (!line.empty())
      count++;
  }
  return count;
}

int main(int argc, char **argv) {
  auto iids = readFam(std::string(argv[1]) + ".fam");
  auto nsnp = countBimLines(std::string(argv[1]) + ".bim");
  std::cout << iids.size() << " samples, first = " << iids[0]
            << '\n';
  std::cout << nsnp << " SNPs\n";
}
