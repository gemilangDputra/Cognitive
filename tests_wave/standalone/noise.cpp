#include <cognitive_wave/generation/noise.hpp>

int main() {
    return cognitive::wave::white_noises(0.01).frames() > 0 ? 0 : 1;
}
