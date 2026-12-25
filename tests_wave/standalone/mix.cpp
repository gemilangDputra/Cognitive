#include <cognitive_wave/processing/mix.hpp>

int main() {
    cognitive::wave::signal s(4);
    return cognitive::wave::mix(s, s).frames() == 4 ? 0 : 1;
}
