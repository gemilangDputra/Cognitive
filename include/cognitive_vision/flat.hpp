#pragma once

#include <cognitive_vision/cognitive_vision.hpp>

/**
 * @file flat.hpp
 * @brief The flat names of the old API: every family namespace is brought into `cognitive::vision`.
 *
 * Before the namespaces were split, `vision::resize`, `vision::canny`, `vision::gaussian_blur`... were all
 * in `cognitive::vision`. Including this header makes that spelling work again (and `using namespace
 * cognitive::vision;` brings everything, as before):
 *
 *     #include <cognitive_vision/flat.hpp>
 *     using namespace cognitive::vision;
 *     image small = resize(img, 120, 160);        // same as geometry::resize
 *
 * It includes the whole module, so prefer the family namespaces in new code.
 */

namespace cognitive::vision {
    using namespace color;
    using namespace geometry;
    using namespace filter;
    using namespace edge;
    using namespace feature;
    using namespace segmentation;
    using namespace morphology;
    using namespace video;
}
