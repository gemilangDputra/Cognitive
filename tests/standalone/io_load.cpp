// Standalone check: `<cognitive/io/load.hpp>` is the only cognitive header included here, and it must be
// enough to read a tensor (the program has to link). The bytes are a saved tensor<std::int32_t> {7}.
#include <cstddef>
#include <sstream>
#include <string>
#include <cognitive/io/load.hpp>

int main() {
    const unsigned char file[] = {
        0x43, 0x54, 0x45, 0x4E,                           // magic "CTEN"
        0x01, 0x00, 0x00, 0x00,                           // version 1, flags 0
        0x05, 0x00, 0x00, 0x00, 'i', 'n', 't', '3', '2',  // element type "int32"
        0x01, 0x00, 0x00, 0x00,                           // rank 1
        0x01, 0, 0, 0, 0, 0, 0, 0,                        // shape {1}
        0x04, 0, 0, 0, 0, 0, 0, 0,                        // 4 bytes of data
        0x07, 0x00, 0x00, 0x00};                          // the element: 7
    std::istringstream in(std::string(reinterpret_cast<const char*>(file), sizeof file), std::ios::binary);
    auto t = cognitive::load<int>(in);
    return t.size() == 1 && t.at({0}) == 7 ? 0 : 1;
}
