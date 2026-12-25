#include <cognitive_wave/generation/periodic.hpp>

int main() {
    return cognitive::wave::sine_wave(10.0, 0.1).frames() > 0 ? 0 : 1;
}
