#include <stdexcept>

#include "vision_check.hpp"
#include <cognitive_vision/flat.hpp>

using namespace vt;
namespace v = cognitive::vision;

int main() {
    const image img = pattern(12, 14);
    const image gray = v::color::to_grayscale(img);

    // ---- members are the free functions ------------------------------------------------------------------
    CHECK_NEAR(max_diff(img.gaussian_blur(3, 1.0), v::filter::gaussian_blur(img, 3, 1.0)), 0.0, 0.0);
    CHECK_NEAR(max_diff(img.box_blur(3), v::filter::box_blur(img, 3)), 0.0, 0.0);
    CHECK_NEAR(max_diff(img.median_blur(3), v::filter::median_blur(img, 3)), 0.0, 0.0);
    CHECK_NEAR(max_diff(img.sobel(), v::edge::sobel(img)), 0.0, 0.0);
    CHECK_NEAR(max_diff(img.laplacian(v::edge::laplacian_kernel::eight_neighbour),
                        v::edge::laplacian(img, v::edge::laplacian_kernel::eight_neighbour)), 0.0, 0.0);
    CHECK_NEAR(max_diff(gray.canny(50, 150), v::edge::canny(gray, 50, 150)), 0.0, 0.0);
    CHECK_NEAR(max_diff(img.resize(6, 7), v::geometry::resize(img, 6, 7)), 0.0, 0.0);
    CHECK_NEAR(max_diff(img.rotate(30.0, true), v::geometry::rotate(img, 30.0, true)), 0.0, 0.0);
    CHECK_NEAR(max_diff(img.crop(1, 2, 5, 6), v::geometry::crop(img, 1, 2, 5, 6)), 0.0, 0.0);
    CHECK_NEAR(max_diff(img.threshold(100), v::segmentation::threshold(img, 100)), 0.0, 0.0);
    CHECK_NEAR(max_diff(img.erode(), v::morphology::erode(img)), 0.0, 0.0);
    CHECK_NEAR(max_diff(img.pad(2), v::pad(img, 2)), 0.0, 0.0);
    CHECK_EQ(img.to_grayscale().channels(), std::size_t{1});
    CHECK_EQ(img.harris_corners().size(), v::feature::harris_corners(img).size());
    CHECK_EQ(gray.otsu_threshold(), v::segmentation::otsu_threshold(gray));
    CHECK_NEAR(max_diff(img.segment_hsv({.hue_min = 0, .hue_max = 90}),
                        v::segmentation::segment_hsv(img, {.hue_min = 0, .hue_max = 90})), 0.0, 0.0);

    // ---- in place: the pixels of the handle become the result, copies of the handle see it ---------------
    {
        image work = img.clone();
        image alias = work;
        work.gaussian_blur_inplace(3, 1.0);
        CHECK_NEAR(max_diff(work, img.gaussian_blur(3, 1.0)), 0.0, 0.0);
        CHECK_NEAR(max_diff(alias, work), 0.0, 0.0);

        image inv = img.clone();
        inv.invert_inplace();
        CHECK_NEAR(max_diff(inv, img.invert()), 0.0, 0.0);
        inv.invert_inplace();
        CHECK_NEAR(max_diff(inv, img), 0.0, 0.0);

        image bc = img.clone();
        bc.adjust_brightness_contrast_inplace(1.5f, -20.0f);
        CHECK_NEAR(max_diff(bc, img.adjust_brightness_contrast(1.5f, -20.0f)), 0.0, 0.0);
        image cl = img.clone();
        cl.clamp_pixels_inplace(50.0f, 100.0f);
        CHECK_NEAR(max_diff(cl, img.clamp_pixels(50.0f, 100.0f)), 0.0, 0.0);
        CHECK_THROWS(cl.clamp_pixels_inplace(10.0f, 5.0f), std::invalid_argument);

        image th = img.clone();
        th.threshold_inplace(100, 255, v::segmentation::threshold_type::trunc);
        CHECK_NEAR(max_diff(th, img.threshold(100, 255, v::segmentation::threshold_type::trunc)), 0.0, 0.0);

        image fl = img.clone();
        fl.flip_horizontal_inplace().flip_horizontal_inplace();   // chaining
        CHECK_NEAR(max_diff(fl, img), 0.0, 0.0);
        image fv = img.clone();
        fv.flip_vertical_inplace();
        CHECK_NEAR(max_diff(fv, img.flip_vertical()), 0.0, 0.0);

        image rot = img.clone();
        rot.rotate_inplace(20.0);
        CHECK_NEAR(max_diff(rot, img.rotate(20.0)), 0.0, 0.0);
        image tr = img.clone();
        tr.translate_inplace(2.0, 1.0);
        CHECK_NEAR(max_diff(tr, img.translate(2.0, 1.0)), 0.0, 0.0);

        image edges = img.clone();
        edges.sobel_x_inplace();
        CHECK_NEAR(max_diff(edges, img.sobel_x()), 0.0, 0.0);
        image lap = img.clone();
        lap.laplacian_inplace(v::edge::laplacian_kernel::eight_neighbour);
        CHECK_NEAR(max_diff(lap, img.laplacian(v::edge::laplacian_kernel::eight_neighbour)), 0.0, 0.0);

        image morph = img.clone();
        morph.dilate_inplace(3).erode_inplace(3);
        CHECK_NEAR(max_diff(morph, img.morphology_close(3)), 0.0, 0.0);

        image hsv = img.clone();
        hsv.rgb_to_hsv_inplace();
        CHECK_NEAR(max_diff(hsv, img.rgb_to_hsv()), 0.0, 0.0);

        image masked = img.clone();
        masked.apply_mask_inplace(image::full(12, 14, 1, 0.0f));
        CHECK_NEAR(max_diff(masked, image::full(12, 14, 3, 0.0f)), 0.0, 0.0);
        CHECK_THROWS(masked.apply_mask_inplace(image(3, 3, 1)), std::invalid_argument);

        image conv = img.clone();
        conv.filter_2d_inplace(tensor<float>({{0.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 0.f}}));   // identity kernel
        CHECK_NEAR(max_diff(conv, img), 0.0, 1e-4);
    }

    // ---- the flat names of the old API ---------------------------------------------------------------------
    {
        using namespace cognitive::vision;
        const image small = resize(img, 6, 7);
        CHECK_EQ(small.height(), std::size_t{6});
        CHECK_EQ(canny(to_grayscale(small), 50, 150).channels(), std::size_t{1});
        CHECK_EQ(gaussian_blur(small, 3).width(), std::size_t{7});
    }
    return test::exit_code();
}
