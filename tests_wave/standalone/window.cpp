#include <cognitive_wave/processing/window.hpp>

int main() {
    cognitive::wave::signal s(4);
    return cognitive::wave::window(s).frames() == 4 ? 0 : 1;
}
