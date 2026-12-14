#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include <cognitive/log/severity.hpp>

/**
 * @file codes.hpp
 * @brief The log archive: every report the library can make, as data.
 *
 * Each entry has a stable code, a severity, the exception type used when it
 * is thrown, and the message text with `{}` placeholders for the details.
 * Code blocks: 1xx shape & views, 2xx indexing, 3xx tensor state, 4xx
 * operations, 5xx autograd, 6xx factories, 7xx backends, 8xx memory, 9xx vision.
 *
 * Reports are made with `log::raise<code::x>(where, args...)`,
 * `log::warn<code::x>(...)` and `log::info<code::x>(...)` (see report.hpp);
 * the number and kind of arguments are checked against the text at compile
 * time, and the severity of the code decides which function may be used.
 *
 * Final text: `Cognitive <Level> in <where> due to <reason> [<Letter><code>]`.
 */

namespace cognitive::log {
    enum class code : std::uint16_t {
        // ---- 1xx: shape and views -------------------------------------
        dim_out_of_range       = 101,
        broadcast_rank         = 102,
        broadcast_size         = 103,
        broadcast_shapes       = 104,
        slice_step             = 105,
        slice_range            = 106,
        reshape_size           = 107,
        reshape_infer_multiple = 108,
        reshape_bad_size       = 109,
        reshape_infer_divide   = 110,
        reshape_not_view       = 111,
        permute_count          = 112,
        permute_repeat         = 113,
        unsqueeze_range        = 114,
        flatten_order          = 115,
        zero_dim_index         = 116,
        shape_overflow         = 117,
        geometry_rank          = 118,
        // ---- 2xx: indexing --------------------------------------------
        index_out_of_range     = 201,
        index_empty_dim        = 202,
        index_count            = 203,
        too_many_indices       = 204,
        at_out_of_range        = 205,
        // ---- 3xx: tensor state ----------------------------------------
        no_storage             = 301,
        read_only_write        = 302,
        item_count             = 303,
        value_count            = 304,
        ragged_list            = 305,
        view_out_of_storage    = 306,
        grad_needs_float       = 307,
        broadcast_write        = 308,
        inplace_requires_grad  = 309,
        lock_self_deadlock     = 310,
        // ---- 4xx: operations ------------------------------------------
        matmul_ndim            = 401,
        matmul_inner           = 402,
        dot_ndim               = 403,
        dot_inner              = 404,
        reduce_empty           = 405,
        inplace_shape          = 406,
        diagonal_ndim          = 407,
        diag_ndim              = 408,
        linalg_ndim            = 409,
        linalg_not_square      = 410,
        linalg_rhs_shape       = 411,
        linalg_singular        = 412,
        svd_no_convergence     = 413,
        linalg_non_finite      = 414,
        linalg_result_not_finite = 415,
        det_out_of_range       = 416,
        // ---- 5xx: autograd --------------------------------------------
        backward_no_grad       = 501,
        backward_non_scalar    = 502,
        backward_shape         = 503,
        graph_released         = 504,
        requires_grad_nonleaf  = 505,
        // ---- 6xx: factories -------------------------------------------
        arange_step_zero       = 601,
        range_empty            = 602,
        stddev_negative        = 603,
        linspace_truncates     = 604,
        // ---- 7xx: backends --------------------------------------------
        blas_fallback          = 701,
        backend_not_compiled   = 702,
        backend_unsupported    = 703,
        onednn_fallback        = 704,
        // ---- 8xx: memory ----------------------------------------------
        alignment_not_pow2     = 801,
        alignment_too_small    = 802,
        storage_overflow       = 803,
        // ---- 9xx: vision (images and video, module cognitive_vision) --
        image_empty            = 901,
        image_tensor_shape     = 902,
        image_channels         = 903,
        image_size_mismatch    = 904,
        image_region           = 905,
        kernel_size            = 906,
        sigma_invalid          = 907,
        target_size            = 908,
        scale_invalid          = 909,
        transform_shape        = 910,
        transform_singular     = 911,
        points_degenerate      = 912,
        threshold_range        = 913,
        canny_thresholds       = 914,
        range_channels         = 915,
        kmeans_clusters        = 916,
        frame_data_size        = 917,
        image_load_failed      = 918,
        image_save_failed      = 919,
        image_format           = 920,
        video_open_failed      = 921,
        video_decode_failed    = 922,
        video_frame_index      = 923,
        kernel_exceeds_image   = 924,
        kmeans_few_pixels      = 925,
        kernel_shape           = 926,
        image_layout_shape     = 927,
        tensor_options_size    = 928,
        radius_range           = 929,
        image_inplace_shape    = 930,
        batch_empty            = 931,
        video_options_invalid  = 932,
        video_frames_empty     = 933,
        video_frame_size       = 934,
        video_encode_failed    = 935,
        video_codec_unknown    = 936,
        video_option_ignored   = 937,

        // ---- 10xx: learn (neural networks, losses, optimisers) ---------
        loss_shape_mismatch     = 1001,
        reduction_unknown      = 1002,
        softmax_dim_range      = 1003,
        class_index_range      = 1004,
        linear_features        = 1005,
        learning_rate_invalid  = 1006,
        parameter_no_grad      = 1007,
        loss_non_finite        = 1008,
        text_n_invalid         = 1009,
        text_delimiters_empty  = 1010,
        text_joiner_empty      = 1011,
        text_id_overflow       = 1012,
        text_value_invalid     = 1013,
        text_value_not_whole   = 1014,
        text_id_unknown        = 1015,
        text_not_fitted        = 1016,
        text_values_rounded    = 1017,
        text_tokens_unknown    = 1018,
        text_min_frequency_invalid = 1019
    };

    /// Exception thrown for an `error` entry.
    enum class fail_kind { none, invalid_argument, out_of_range, length_error, logic_error, runtime_error };

    struct entry {
        code id;
        severity level;
        fail_kind kind;
        std::string_view text;
    };

    inline constexpr auto catalog = [] {
        using enum severity;
        using enum fail_kind;
        using enum code;
        return std::to_array<entry>({
            {dim_out_of_range, error, out_of_range,
             "dimension {} is out of range for a tensor with {} dimension(s) (valid range: [{}, {}])"},
            {broadcast_rank, error, invalid_argument,
             "shape mismatch: cannot broadcast {} to {} because it has more dimensions ({} vs {})"},
            {broadcast_size, error, invalid_argument,
             "shape mismatch: cannot broadcast {} to {} (size {} vs {} at dimension {})"},
            {broadcast_shapes, error, invalid_argument,
             "shape mismatch: {} and {} cannot be broadcast together (size {} vs {} at dimension -{})"},
            {slice_step, error, invalid_argument,
             "slice step must be >= 1 (got {}); reversed views are not supported"},
            {slice_range, error, out_of_range,
             "range [{}, {}) is not valid for dimension {} with size {}"},
            {reshape_size, error, invalid_argument,
             "shape mismatch: cannot reshape {} ({} element(s)) to {} ({} element(s))"},
            {reshape_infer_multiple, error, invalid_argument,
             "only one dimension can be -1 (inferred), got {} of them in {}"},
            {reshape_bad_size, error, invalid_argument,
             "size {} at position {} of {} is not valid (use -1 to infer one dimension)"},
            {reshape_infer_divide, error, invalid_argument,
             "cannot infer the -1 dimension of {}: {} element(s) are not divisible by {}"},
            {reshape_not_view, error, invalid_argument,
             "cannot view shape {} with stride {} as {} without copying; call copy() first"},
            {permute_count, error, invalid_argument,
             "the permutation has {} entries but the tensor has {} dimension(s)"},
            {permute_repeat, error, invalid_argument,
             "dimension {} appears more than once in the permutation"},
            {unsqueeze_range, error, out_of_range,
             "dimension {} is out of range for a tensor with {} dimension(s) (valid range: [{}, {}])"},
            {flatten_order, error, invalid_argument,
             "start_dim ({}) must not come after end_dim ({})"},
            {zero_dim_index, error, out_of_range,
             "a 0-d tensor has no dimensions to index or slice"},
            {shape_overflow, error, length_error,
             "shape {} has more elements than fit in std::size_t"},
            {geometry_rank, error, invalid_argument,
             "shape {} and stride {} must have the same length"},

            {index_out_of_range, error, out_of_range,
             "index {} is out of range for dimension {} with size {} (valid range: [-{}, {}])"},
            {index_empty_dim, error, out_of_range,
             "index {} cannot be used: dimension {} is empty (size 0)"},
            {index_count, error, invalid_argument,
             "expected {} index(es) for a tensor of shape {}, got {}"},
            {too_many_indices, error, invalid_argument,
             "{} index(es) given for a tensor of shape {} which has only {} dimension(s)"},
            {at_out_of_range, error, out_of_range,
             "index {} is out of range for dimension {} with size {}"},

            {no_storage, error, logic_error,
             "the tensor has no storage (it was moved from)"},
            {read_only_write, error, logic_error,
             "the tensor is a const view, its elements cannot be written"},
            {item_count, error, invalid_argument,
             "the tensor has {} element(s) (shape {}), item() needs exactly one"},
            {value_count, error, invalid_argument,
             "shape {} needs {} value(s) but {} were given"},
            {ragged_list, error, invalid_argument,
             "nested initializer list is ragged: expected {} element(s) at nesting depth {} but found {}"},
            {view_out_of_storage, critical, runtime_error,
             "view with shape {}, stride {}, offset {} reaches element {} but the storage holds only {}"},
            {grad_needs_float, error, invalid_argument,
             "only floating point tensors can require gradients"},
            {broadcast_write, warning, none,
             "this tensor is a broadcast view (dimension {} repeats one element {} times), "
             "writing to it changes the shared element for every repetition"},
            {inplace_requires_grad, warning, none,
             "writing in place to a tensor that requires grad can make its gradients wrong"},
            {lock_self_deadlock, critical, runtime_error,
             "read and write access to the same storage was requested together, which would deadlock"},

            {matmul_ndim, error, invalid_argument,
             "matmul needs at least 1 dimension per operand, got shapes {} and {}"},
            {matmul_inner, error, invalid_argument,
             "shape mismatch: inner dimensions do not match, {} x {} needs {} == {}"},

            {dot_ndim, error, invalid_argument,
             "dot supports operands with at most 2 dimensions, got shapes {} and {}; use matmul for batches"},
            {dot_inner, error, invalid_argument,
             "shape mismatch: dot of {} and {} needs {} == {}"},
            {reduce_empty, error, invalid_argument,
             "cannot reduce an empty dimension (shape {}): there is no first element to start from"},
            {diagonal_ndim, error, invalid_argument,
             "diagonal needs a 2-d tensor, got shape {}"},
            {diag_ndim, error, invalid_argument,
             "diag needs a 1-d tensor (builds a matrix) or a 2-d tensor (takes a diagonal), got shape {}"},
            {linalg_ndim, error, invalid_argument,
             "a matrix is needed in the last two dimensions, got shape {}"},
            {linalg_not_square, error, invalid_argument,
             "a square matrix is needed, got shape {}"},
            {linalg_rhs_shape, error, invalid_argument,
             "the right-hand side of shape {} does not fit the matrix of shape {}"},
            {linalg_singular, error, runtime_error,
             "the matrix is singular (exactly zero pivot at row {} of matrix {} in the batch), "
             "the system has no unique solution"},
            {svd_no_convergence, error, runtime_error,
             "the singular value decomposition did not converge (matrix {} in the batch)"},
            {linalg_non_finite, error, invalid_argument,
             "the input of matrix {} in the batch contains NaN or Inf, so no reliable result exists"},
            {linalg_result_not_finite, error, runtime_error,
             "the result for matrix {} in the batch is not finite (NaN or Inf) although the input is: the problem "
             "overflows the element type or is too badly conditioned"},
            {det_out_of_range, error, runtime_error,
             "the determinant of matrix {} in the batch {} the element type, so it cannot be represented"},
            {inplace_shape, error, invalid_argument,
             "in-place operation: the result of broadcasting {} with {} has shape {}, which cannot be stored in a tensor of shape {}"},

            {backward_no_grad, error, logic_error,
             "the tensor does not require grad, there is nothing to differentiate"},
            {backward_non_scalar, error, invalid_argument,
             "the gradient can only be implied for a single-element tensor, got shape {}; pass it explicitly"},
            {backward_shape, error, invalid_argument,
             "gradient shape {} does not match the tensor shape {}"},
            {graph_released, error, runtime_error,
             "the graph was freed by an earlier backward(); pass retain_graph=true to run it again"},
            {requires_grad_nonleaf, error, logic_error,
             "only leaf tensors can change requires_grad"},

            {arange_step_zero, error, invalid_argument, "step must not be zero"},
            {range_empty, error, invalid_argument,
             "the range is empty: low ({}) must be less than high ({})"},
            {stddev_negative, error, invalid_argument, "stddev must be >= 0 (got {})"},
            {linspace_truncates, warning, none,
             "the element type is an integer type, so the computed values are truncated"},

            {blas_fallback, info, none,
             "BLAS cannot use these operand layouts ({}), using the native kernel"},
            {backend_not_compiled, error, logic_error,
             "backend '{}' is not compiled in (reconfigure with -DCOGNITIVE_USE_{}=ON)"},
            {backend_unsupported, error, invalid_argument,
             "backend '{}' cannot run {} for this call: {}; pick another backend or use the default"},
            {onednn_fallback, info, none,
             "oneDNN cannot run {} ({}), using the native kernel"},

            {alignment_not_pow2, error, invalid_argument, "alignment {} is not a power of two"},
            {alignment_too_small, error, invalid_argument,
             "alignment {} is smaller than the alignment of the element type ({})"},
            {storage_overflow, error, length_error,
             "{} elements of {} byte(s) overflow std::size_t"},

            {image_empty, error, invalid_argument,
             "the image is empty (0 pixels), there is nothing to process"},
            {image_tensor_shape, error, invalid_argument,
             "an image needs a tensor of shape (height, width) or (height, width, channels), got {}"},
            {image_channels, error, invalid_argument,
             "the image has {} channel(s) but {} needs {}"},
            {image_size_mismatch, error, invalid_argument,
             "the images must have the same size, got {}x{} and {}x{} (height x width)"},
            {image_region, error, out_of_range,
             "the region (y={}, x={}, height={}, width={}) does not fit in an image of {}x{} (height x width)"},
            {kernel_size, error, invalid_argument,
             "the kernel size {} must be a positive odd number"},
            {sigma_invalid, error, invalid_argument,
             "{} must be greater than 0 (got {})"},
            {target_size, error, invalid_argument,
             "the target size {}x{} (height x width) must be at least 1x1"},
            {scale_invalid, error, invalid_argument,
             "the scale factors ({}, {}) must be greater than 0 and give a target of at least 1x1 (got {}x{})"},
            {transform_shape, error, invalid_argument,
             "a transform matrix must have shape (2, 3) or (3, 3), got {}"},
            {transform_singular, error, invalid_argument,
             "the transform matrix is singular, so it cannot be inverted and the image cannot be warped"},
            {points_degenerate, error, invalid_argument,
             "the {} point pairs do not define a unique transform (some points are repeated or lie on one line)"},
            {threshold_range, error, invalid_argument,
             "the lower bound {} must not be greater than the upper bound {}"},
            {canny_thresholds, error, invalid_argument,
             "Canny thresholds must satisfy 0 <= low <= high, got low={} and high={}"},
            {range_channels, error, invalid_argument,
             "the bounds have {} and {} value(s) but the image has {} channel(s)"},
            {kmeans_clusters, error, invalid_argument,
             "the number of clusters ({}) and iterations ({}) must both be at least 1"},
            {frame_data_size, error, invalid_argument,
             "the frame data has {} byte(s), but a {}x{} frame in format {} needs {}"},
            {image_load_failed, error, runtime_error,
             "cannot read the image file '{}': {}"},
            {image_save_failed, error, runtime_error,
             "cannot write the image file '{}': {}"},
            {image_format, error, invalid_argument,
             "the file extension '{}' is not supported (use .png, .jpg, .jpeg, .bmp or .tga)"},
            {video_open_failed, error, runtime_error,
             "cannot open the video '{}': {}"},
            {video_decode_failed, error, runtime_error,
             "cannot decode the video '{}': {}"},
            {video_frame_index, error, out_of_range,
             "frame {} does not exist in '{}' (the video ended after {} frame(s))"},
            {kernel_exceeds_image, warning, none,
             "the kernel size {} is larger than the image ({}x{}), the border mode decides most of the result"},
            {kmeans_few_pixels, warning, none,
             "the image has {} pixel(s) but {} clusters were asked for, so only {} cluster(s) are used"},
            {kernel_shape, error, invalid_argument,
             "the kernel must be {} but has shape {}"},
            {image_layout_shape, error, invalid_argument,
             "a tensor in {} layout must have shape {}, got {}"},
            {tensor_options_size, error, invalid_argument,
             "the {} list has {} value(s) but the image has {} channel(s)"},
            {radius_range, error, invalid_argument,
             "the radius range [{}, {}] is not valid: it needs 1 <= min <= max"},
            {image_inplace_shape, error, invalid_argument,
             "an in-place operation cannot change the image from {}x{}x{} to {}x{}x{} (height x width x channels)"},
            {batch_empty, error, invalid_argument,
             "the batch is empty: at least one image is needed"},
            {video_options_invalid, error, invalid_argument,
             "the video option '{}' is not valid: {}"},
            {video_frames_empty, error, invalid_argument,
             "there is no frame to write to '{}': a video needs at least one frame"},
            {video_frame_size, error, invalid_argument,
             "frame {} is {}x{} but the video '{}' is {}x{}: every frame must have the same size (or set video_options::width and height to scale them)"},
            {video_encode_failed, error, runtime_error,
             "cannot write the video '{}': {}"},
            {video_codec_unknown, error, invalid_argument,
             "the encoder '{}' is not available in this FFmpeg build (needed to write '{}')"},
            {video_option_ignored, warning, none,
             "the video codec or container '{}' does not use the option '{}', it is ignored"},
            
            {loss_shape_mismatch, error, invalid_argument,
             "prediction and target must have the same shape, got {} and {}"},
            {reduction_unknown, error, invalid_argument,
             "the reduction '{}' is not known (use mean, sum or none)"},
            {softmax_dim_range, error, out_of_range,
             "softmax dimension {} is out of range for a tensor with {} dimension(s)"},
            {class_index_range, error, out_of_range,
             "class index {} is out of range for {} class(es)"},
            {linear_features, error, invalid_argument,
             "linear layer expects {} input feature(s) but the input has {}"},
            {learning_rate_invalid, error, invalid_argument,
             "the learning rate must be greater than 0 (got {})"},
            {parameter_no_grad, warning, none,
             "parameter {} has no gradient, it is skipped by the optimiser step"},
            {loss_non_finite, warning, none,
             "the loss is NaN or Inf at step {}, the parameters may be corrupted"},
            {text_n_invalid, error, invalid_argument,
             "n must be at least 1 (got {})"},
            {text_delimiters_empty, error, invalid_argument,
             "cutting text into words needs at least one delimiter, so the text cannot be cut"},
            {text_joiner_empty, error, invalid_argument,
             "n > 1 needs a joiner, otherwise \"ab\" + \"c\" and \"a\" + \"bc\" look the same"},
            {text_id_overflow, error, out_of_range,
             "the vocabulary has {} token(s), which do not fit in the id type (max {})"},
            {text_value_invalid, error, invalid_argument,
             "the value {} cannot be a token id (NaN, Inf or outside the int64 range)"},
            {text_value_not_whole, error, invalid_argument,
             "the value {} is not a whole number, so it is not a token id (rounding is off)"},
            {text_id_unknown, error, out_of_range,
             "token id {} is not in the vocabulary (it has {} token(s))"},
            {text_not_fitted, warning, none,
             "the vocabulary has no tokens besides the unknown token, so every token becomes the unknown token; call fit() first"},
            {text_values_rounded, warning, none,
             "{} value(s) were not whole numbers and were rounded to the nearest token id (first: {} became {})"},
            {text_tokens_unknown, warning, none,
             "{} of {} token(s) are not in the vocabulary and became the unknown token"},
            {text_min_frequency_invalid, error, invalid_argument,
             "the minimum pair frequency must be at least 1 (got {})"},
        });
    }();

    /// The catalog entry of `id` (compile-time lookup).
    consteval const entry& find(code id) {
        for (const entry& e : catalog) {
            if (e.id == id) return e;
        }
        throw "log code is not in the catalog";   // compile error if reached
    }

    /// Codes are unique (a duplicate would make `find` ambiguous).
    consteval bool codes_are_unique() {
        for (std::size_t i = 0; i < catalog.size(); ++i)
            for (std::size_t j = i + 1; j < catalog.size(); ++j)
                if (catalog[i].id == catalog[j].id) return false;
        return true;
    }
    static_assert(codes_are_unique(), "duplicate code in the log catalog");
}
