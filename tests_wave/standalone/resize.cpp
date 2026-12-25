#include <cognitive_wave/processing/resize.hpp>

int main() {
    cognitive::wave::signal s(4);
    return cognitive::wave::pad(s, 1, 1).frames() == 6 ? 0 : 1;
}
