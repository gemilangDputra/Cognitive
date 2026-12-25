#include <cognitive_wave/generation/discrete.hpp>

int main() {
    return cognitive::wave::impulse(0.01).frames() > 0 ? 0 : 1;
}
