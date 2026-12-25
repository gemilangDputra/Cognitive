#include <cognitive_wave/processing/amplitude.hpp>

int main() {
    cognitive::wave::signal s(4);
    return cognitive::wave::rescale(s, 0.0f, 1.0f).frames() == 4 ? 0 : 1;
}
