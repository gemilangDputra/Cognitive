#pragma once

/**
 * @file cognitive_wave.hpp
 * @brief Convenience header of the cognitive_wave module: includes every part of it.
 *
 *     cmake -B build -DCOGNITIVE_USE_WAVE=ON
 *     target_link_libraries(my_app PRIVATE cognitive::wave)
 *
 * No other header depends on this one. Everything lives under `cognitive::wave`:
 *
 *   signal/       signal, signal_metadata
 *   generation/   periodic, discrete and noise generators
 *   processing/   normalize, rescale, shift, reverse, pad, crop, window, mix
 *   codec/        audio_decoder / audio_encoder, load_audio / save_audio (libsndfile)
 */

#include <cognitive_wave/module.hpp>

#include <cognitive_wave/signal/metadata.hpp>
#include <cognitive_wave/signal/signal.hpp>

#include <cognitive_wave/generation/discrete.hpp>
#include <cognitive_wave/generation/noise.hpp>
#include <cognitive_wave/generation/periodic.hpp>

#include <cognitive_wave/processing/amplitude.hpp>
#include <cognitive_wave/processing/mix.hpp>
#include <cognitive_wave/processing/resize.hpp>
#include <cognitive_wave/processing/time.hpp>
#include <cognitive_wave/processing/window.hpp>
#include <cognitive_wave/processing/window_type.hpp>

#include <cognitive_wave/codec/decoder.hpp>
#include <cognitive_wave/codec/encoder.hpp>
#include <cognitive_wave/codec/options.hpp>
