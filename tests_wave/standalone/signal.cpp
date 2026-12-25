#include <cognitive_wave/signal/signal.hpp>

int main() {
    return cognitive::wave::signal(4).frames() == 4 ? 0 : 1;
}
