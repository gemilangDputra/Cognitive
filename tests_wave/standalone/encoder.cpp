#include <cognitive_wave/codec/encoder.hpp>

int main() {
    cognitive::wave::signal s(4);
    cognitive::wave::save_audio(s, "standalone.wav");
    return 0;
}
