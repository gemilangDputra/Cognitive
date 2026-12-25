#include <cognitive_wave/codec/decoder.hpp>

int main() {
    try { cognitive::wave::load_audio("missing.wav"); } catch (const std::exception&) { return 0; }
    return 1;
}
