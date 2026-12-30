#include "dotori/gpu.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
int main(int argc, char** argv) {
    try {
        std::ostringstream source;
        for (int i = 1; i < argc; ++i) {
            std::ifstream f(argv[i]);
            if (!f) throw std::runtime_error(argv[i]);
            source << f.rdbuf() << "\n";
        }
        dotori::GPU gpu(source.str());
        std::cout << gpu.name() << " compiled shaders\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
