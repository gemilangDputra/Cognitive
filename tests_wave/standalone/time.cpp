#include <cognitive_wave/processing/time.hpp>

int main() {
    cognitive::wave::signal s(4);
    return cognitive::wave::reverse(s).frames() == 4 ? 0 : 1;
}
