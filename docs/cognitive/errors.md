# Errors, Warnings and Logging

Every report of the library has a stable code. The text looks like this:

```text
Cognitive Error in transpose() due to dimension 5 is out of range for a tensor with 2 dimension(s) (valid range: [-2, 1]) [E0101]
```

The letter is the severity and the number identifies the report. Search this page for the number.

| Letter | Severity | What happens |
| --- | --- | --- |
| `I` | Info | Logged only. Hidden by default. |
| `W` | Warning | Logged, and the operation goes ahead. |
| `E` | Error | Logged, then an exception is thrown. |
| `C` | Critical | An invariant of the library is broken. Throws `cognitive::critical_error`, or aborts if you ask for it. |

## Handling errors

```cpp
#include <cognitive/cognitive.hpp>
#include <iostream>
#include <stdexcept>

int main() {
    auto a = cognitive::tensor<float>::zeros({2, 3});
    try {
        auto b = a.matmul(a);          // 3 != 2
    } catch (const std::invalid_argument& e) {
        std::cerr << e.what() << '\n';
    }
}
```

The exception types are the standard ones, listed per code below. Catch `std::exception` to handle all of them.

## Controlling the output

Reports go to `stderr` through an [spdlog](https://github.com/gabime/spdlog) logger. Warnings and worse are shown.

| Call (namespace `cognitive::log`) | Effect |
| --- | --- |
| `set_level(spdlog::level::info)` | Also show info reports, such as backend fallbacks |
| `set_level(spdlog::level::off)` | Silence the log. Errors still throw. |
| `set_logger(my_logger)` | Send reports to your own logger. `nullptr` restores the default. |
| `set_abort_on_critical(true)` | Call `std::abort()` on a critical report instead of throwing |

## Common problems

| Code | What to check |
| --- | --- |
| `E0102`–`E0104` | The shapes cannot be broadcast. Compare them from the last dimension backwards. |
| `E0111` | The view cannot be reshaped without copying. Call `copy()` first. |
| `E0301` | The tensor was moved from. Do not use it until you assign a new value. |
| `E0302` | You are writing through a const view. Use a non-const tensor, or `copy()`. |
| `E0309` | Autograd cannot record this in-place operation. Use `y = x + z` instead of `x += z`, or a `no_grad_guard`. |
| `E0402` | For `matmul`, the columns of the left operand must equal the rows of the right one. |
| `E0504` | `backward()` ran twice on one graph. Pass `retain_graph=true` to the first call. |
| `E0506` | A value needed for the gradient was changed after the forward pass. Change a copy, or change it earlier. |
| `E0702` | The backend is not part of this build. Reconfigure with the option named in the message, or drop `<backend::...>`. |
| `E0703` | The named backend cannot run this call. See [Backends](backends.md). |
| `E0918`, `E0921`, `E1209` | Check the file path, permissions and format. |
| `E0936` | Your FFmpeg build lacks that encoder. Pick another codec, for example `mpeg4`. |

## All codes

`…` stands for a value filled in at run time.

### Shape and views

| Code | Exception | Message |
| --- | --- | --- |
| `E0101` | `std::out_of_range` | dimension … is out of range for a tensor with … dimension(s) (valid range: […, …]) |
| `E0102` | `std::invalid_argument` | shape mismatch: cannot broadcast … to … because it has more dimensions (… vs …) |
| `E0103` | `std::invalid_argument` | shape mismatch: cannot broadcast … to … (size … vs … at dimension …) |
| `E0104` | `std::invalid_argument` | shape mismatch: … and … cannot be broadcast together (size … vs … at dimension -…) |
| `E0105` | `std::invalid_argument` | slice step must be >= 1 (got …); reversed views are not supported |
| `E0106` | `std::out_of_range` | range […, …) is not valid for dimension … with size … |
| `E0107` | `std::invalid_argument` | shape mismatch: cannot reshape … (… element(s)) to … (… element(s)) |
| `E0108` | `std::invalid_argument` | only one dimension can be -1 (inferred), got … of them in … |
| `E0109` | `std::invalid_argument` | size … at position … of … is not valid (use -1 to infer one dimension) |
| `E0110` | `std::invalid_argument` | cannot infer the -1 dimension of …: … element(s) are not divisible by … |
| `E0111` | `std::invalid_argument` | cannot view shape … with stride … as … without copying; call copy() first |
| `E0112` | `std::invalid_argument` | the permutation has … entries but the tensor has … dimension(s) |
| `E0113` | `std::invalid_argument` | dimension … appears more than once in the permutation |
| `E0114` | `std::out_of_range` | dimension … is out of range for a tensor with … dimension(s) (valid range: […, …]) |
| `E0115` | `std::invalid_argument` | start_dim (…) must not come after end_dim (…) |
| `E0116` | `std::out_of_range` | a 0-d tensor has no dimensions to index or slice |
| `E0117` | `std::length_error` | shape … has more elements than fit in std::size_t |
| `E0118` | `std::invalid_argument` | shape … and stride … must have the same length |
| `E0119` | `std::invalid_argument` | there is nothing to join: the list of tensors is empty |
| `E0120` | `std::invalid_argument` | a 0-d tensor has no dimension to join along (stack() can build a 1-d tensor from 0-d tensors) |
| `E0121` | `std::invalid_argument` | tensor … has … dimension(s), but the first tensor has … |
| `E0122` | `std::invalid_argument` | tensor … has shape …, but the first tensor has shape … (the shapes must match …) |

### Indexing

| Code | Exception | Message |
| --- | --- | --- |
| `E0201` | `std::out_of_range` | index … is out of range for dimension … with size … (valid range: [-…, …]) |
| `E0202` | `std::out_of_range` | index … cannot be used: dimension … is empty (size 0) |
| `E0203` | `std::invalid_argument` | expected … index(es) for a tensor of shape …, got … |
| `E0204` | `std::invalid_argument` | … index(es) given for a tensor of shape … which has only … dimension(s) |
| `E0205` | `std::out_of_range` | index … is out of range for dimension … with size … |

### Tensor state

| Code | Exception | Message |
| --- | --- | --- |
| `E0301` | `std::logic_error` | the tensor has no storage (it was moved from) |
| `E0302` | `std::logic_error` | the tensor is a const view, its elements cannot be written |
| `E0303` | `std::invalid_argument` | the tensor has … element(s) (shape …), item() needs exactly one |
| `E0304` | `std::invalid_argument` | shape … needs … value(s) but … were given |
| `E0305` | `std::invalid_argument` | nested initializer list is ragged: expected … element(s) at nesting depth … but found … |
| `C0306` | `critical_error` | view with shape …, stride …, offset … reaches element … but the storage holds only … |
| `E0307` | `std::invalid_argument` | only floating point tensors can require gradients |
| `W0308` | — | this tensor is a broadcast view (dimension … repeats one element … times), writing to it changes the shared element for every repetition |
| `E0309` | `std::logic_error` | autograd cannot record this in-place operation (leaf, view of a leaf, shared storage or no gradient rule): use the out-of-place form, or no_grad_guard |
| `C0310` | `critical_error` | read and write access to the same storage was requested together, which would deadlock |

### Operations

| Code | Exception | Message |
| --- | --- | --- |
| `E0401` | `std::invalid_argument` | matmul needs at least 1 dimension per operand, got shapes … and … |
| `E0402` | `std::invalid_argument` | shape mismatch: inner dimensions do not match, … x … needs … == … |
| `E0403` | `std::invalid_argument` | dot supports operands with at most 2 dimensions, got shapes … and …; use matmul for batches |
| `E0404` | `std::invalid_argument` | shape mismatch: dot of … and … needs … == … |
| `E0405` | `std::invalid_argument` | cannot reduce an empty dimension (shape …): there is no first element to start from |
| `E0406` | `std::invalid_argument` | in-place operation: the result of broadcasting … with … has shape …, which cannot be stored in a tensor of shape … |
| `E0407` | `std::invalid_argument` | diagonal needs a 2-d tensor, got shape … |
| `E0408` | `std::invalid_argument` | diag needs a 1-d tensor (builds a matrix) or a 2-d tensor (takes a diagonal), got shape … |
| `E0409` | `std::invalid_argument` | a matrix is needed in the last two dimensions, got shape … |
| `E0410` | `std::invalid_argument` | a square matrix is needed, got shape … |
| `E0411` | `std::invalid_argument` | the right-hand side of shape … does not fit the matrix of shape … |
| `E0412` | `std::runtime_error` | the matrix is singular (exactly zero pivot at row … of matrix … in the batch), the system has no unique solution |
| `E0413` | `std::runtime_error` | the singular value decomposition did not converge (matrix … in the batch) |
| `E0414` | `std::invalid_argument` | the input of matrix … in the batch contains NaN or Inf, so no reliable result exists |
| `E0415` | `std::runtime_error` | the result for matrix … in the batch is not finite (NaN or Inf) although the input is: the problem overflows the element type or is too badly conditioned |
| `E0416` | `std::runtime_error` | the determinant of matrix … in the batch … the element type, so it cannot be represented |
| `E0417` | `std::overflow_error` | signed integer overflow: … does not fit in a …-bit integer |
| `E0418` | `std::domain_error` | integer division by zero: … / 0 |
| `E0419` | `std::invalid_argument` | the scalar cannot be used with this element type: … |
| `E0420` | `std::invalid_argument` | the input needs … dimensions (channels, ...) or … (batch, channels, ...), but it has … |
| `E0421` | `std::invalid_argument` | the weight needs … dimensions (out_channels, in_channels / groups, kernel...) with no empty kernel dimension, got … |
| `E0422` | `std::invalid_argument` | groups (…) must be at least 1 and divide the input channels (…) and the output channels (…) |
| `E0423` | `std::invalid_argument` | the input has … channel(s) but the weight expects … (… per group x … group(s)) |
| `E0424` | `std::invalid_argument` | the … must be at least 1 in every spatial dimension, got … |
| `E0425` | `std::invalid_argument` | the bias must have shape (…,) (one value per output channel), got … |
| `E0426` | `std::invalid_argument` | the padded input extent … is smaller than the dilated kernel extent … in spatial dimension … |
| `E0427` | `std::invalid_argument` | matrix … in the batch is not symmetric |
| `E0428` | `std::runtime_error` | matrix … in the batch is not positive definite |
| `E0429` | `std::runtime_error` | the decomposition did not converge (matrix … in the batch) |
| `E0430` | `std::invalid_argument` | an empty matrix has no condition number, got shape … |
| `E0431` | `std::runtime_error` | the gradient of lstsq needs a matrix of full rank |

### Autograd

| Code | Exception | Message |
| --- | --- | --- |
| `E0501` | `std::logic_error` | the tensor does not require grad, there is nothing to differentiate |
| `E0502` | `std::invalid_argument` | the gradient can only be implied for a single-element tensor, got shape …; pass it explicitly |
| `E0503` | `std::invalid_argument` | gradient shape … does not match the tensor shape … |
| `E0504` | `std::runtime_error` | the graph was freed by an earlier backward(); pass retain_graph=true to run it again |
| `E0505` | `std::logic_error` | only leaf tensors can change requires_grad |
| `E0506` | `std::runtime_error` | a tensor needed by the backward of … was modified in place after the forward pass (version … when saved, … now), so the gradient would be wrong; do the in-place change on a copy, or before the operation |

### Factories

| Code | Exception | Message |
| --- | --- | --- |
| `E0601` | `std::invalid_argument` | step must not be zero |
| `E0602` | `std::invalid_argument` | the range is empty: low (…) must be less than high (…) |
| `E0603` | `std::invalid_argument` | stddev must be >= 0 (got …) |
| `W0604` | — | the element type is an integer type, so the computed values are truncated |

### Backends

| Code | Exception | Message |
| --- | --- | --- |
| `I0701` | — | BLAS cannot use these operand layouts (…), using the native kernel |
| `E0702` | `std::logic_error` | backend '…' is not compiled in (reconfigure with -DCOGNITIVE_USE_…=ON) |
| `E0703` | `std::invalid_argument` | backend '…' cannot run … for this call: …; pick another backend or use the default |
| `I0704` | — | oneDNN cannot run … (…), using the native kernel |

### Memory

| Code | Exception | Message |
| --- | --- | --- |
| `E0801` | `std::invalid_argument` | alignment … is not a power of two |
| `E0802` | `std::invalid_argument` | alignment … is smaller than the alignment of the element type (…) |
| `E0803` | `std::length_error` | … elements of … byte(s) overflow std::size_t |

### Vision

| Code | Exception | Message |
| --- | --- | --- |
| `E0901` | `std::invalid_argument` | the image is empty (0 pixels), there is nothing to process |
| `E0902` | `std::invalid_argument` | an image needs a tensor of shape (height, width) or (height, width, channels), got … |
| `E0903` | `std::invalid_argument` | the image has … channel(s) but … needs … |
| `E0904` | `std::invalid_argument` | the images must have the same size, got …x… and …x… (height x width) |
| `E0905` | `std::out_of_range` | the region (y=…, x=…, height=…, width=…) does not fit in an image of …x… (height x width) |
| `E0906` | `std::invalid_argument` | the kernel size … must be a positive odd number |
| `E0907` | `std::invalid_argument` | … must be greater than 0 (got …) |
| `E0908` | `std::invalid_argument` | the target size …x… (height x width) must be at least 1x1 |
| `E0909` | `std::invalid_argument` | the scale factors (…, …) must be greater than 0 and give a target of at least 1x1 (got …x…) |
| `E0910` | `std::invalid_argument` | a transform matrix must have shape (2, 3) or (3, 3), got … |
| `E0911` | `std::invalid_argument` | the transform matrix is singular, so it cannot be inverted and the image cannot be warped |
| `E0912` | `std::invalid_argument` | the … point pairs do not define a unique transform (some points are repeated or lie on one line) |
| `E0913` | `std::invalid_argument` | the lower bound … must not be greater than the upper bound … |
| `E0914` | `std::invalid_argument` | Canny thresholds must satisfy 0 <= low <= high, got low=… and high=… |
| `E0915` | `std::invalid_argument` | the bounds have … and … value(s) but the image has … channel(s) |
| `E0916` | `std::invalid_argument` | the number of clusters (…) and iterations (…) must both be at least 1 |
| `E0917` | `std::invalid_argument` | the frame data has … byte(s), but a …x… frame in format … needs … |
| `E0918` | `std::runtime_error` | cannot read the image file '…': … |
| `E0919` | `std::runtime_error` | cannot write the image file '…': … |
| `E0920` | `std::invalid_argument` | the file extension '…' is not supported (use .png, .jpg, .jpeg, .bmp or .tga) |
| `E0921` | `std::runtime_error` | cannot open the video '…': … |
| `E0922` | `std::runtime_error` | cannot decode the video '…': … |
| `E0923` | `std::out_of_range` | frame … does not exist in '…' (the video ended after … frame(s)) |
| `W0924` | — | the kernel size … is larger than the image (…x…), the border mode decides most of the result |
| `W0925` | — | the image has … pixel(s) but … clusters were asked for, so only … cluster(s) are used |
| `E0926` | `std::invalid_argument` | the kernel must be … but has shape … |
| `E0927` | `std::invalid_argument` | a tensor in … layout must have shape …, got … |
| `E0928` | `std::invalid_argument` | the … list has … value(s) but the image has … channel(s) |
| `E0929` | `std::invalid_argument` | the radius range […, …] is not valid: it needs 1 <= min <= max |
| `E0930` | `std::invalid_argument` | an in-place operation cannot change the image from …x…x… to …x…x… (height x width x channels) |
| `E0931` | `std::invalid_argument` | the batch is empty: at least one image is needed |
| `E0932` | `std::invalid_argument` | the video option '…' is not valid: … |
| `E0933` | `std::invalid_argument` | there is no frame to write to '…': a video needs at least one frame |
| `E0934` | `std::invalid_argument` | frame … is …x… but the video '…' is …x…: every frame must have the same size (or set video_options::width and height to scale them) |
| `E0935` | `std::runtime_error` | cannot write the video '…': … |
| `E0936` | `std::invalid_argument` | the encoder '…' is not available in this FFmpeg build (needed to write '…') |
| `W0937` | — | the video codec or container '…' does not use the option '…', it is ignored |

### Learn

| Code | Exception | Message |
| --- | --- | --- |
| `E1001` | `std::invalid_argument` | prediction and target must have the same shape, got … and … |
| `E1002` | `std::invalid_argument` | the reduction '…' is not known (use mean, sum or none) |
| `E1003` | `std::out_of_range` | softmax dimension … is out of range for a tensor with … dimension(s) |
| `E1004` | `std::out_of_range` | class index … is out of range for … class(es) |
| `E1005` | `std::invalid_argument` | linear layer expects … input feature(s) but the input has … |
| `E1006` | `std::invalid_argument` | the learning rate must be greater than 0 (got …) |
| `W1007` | — | parameter … has no gradient, it is skipped by the optimiser step |
| `W1008` | — | the loss is NaN or Inf at step …, the parameters may be corrupted |
| `E1009` | `std::invalid_argument` | n must be at least 1 (got …) |
| `E1010` | `std::invalid_argument` | cutting text into words needs at least one delimiter, so the text cannot be cut |
| `E1011` | `std::invalid_argument` | n > 1 needs a joiner, otherwise "ab" + "c" and "a" + "bc" look the same |
| `E1012` | `std::out_of_range` | the vocabulary has … token(s), which do not fit in the id type (max …) |
| `E1013` | `std::invalid_argument` | the value … cannot be a token id (NaN, Inf or outside the int64 range) |
| `E1014` | `std::invalid_argument` | the value … is not a whole number, so it is not a token id (rounding is off) |
| `E1015` | `std::out_of_range` | token id … is not in the vocabulary (it has … token(s)) |
| `W1016` | — | the vocabulary has no tokens besides the unknown token, so every token becomes the unknown token; call fit() first |
| `W1017` | — | … value(s) were not whole numbers and were rounded to the nearest token id (first: … became …) |
| `W1018` | — | … of … token(s) are not in the vocabulary and became the unknown token |
| `E1019` | `std::invalid_argument` | the minimum pair frequency must be at least 1 (got …) |
| `E1020` | `std::invalid_argument` | the data is empty, so there is no sample to use |
| `E1021` | `std::invalid_argument` | the batch size must be at least 1 (got …) |
| `E1022` | `std::invalid_argument` | sample … has input shape … and target shape …, but the expected shapes are … and … |
| `E1023` | `std::invalid_argument` | the kernel size must be at least 1 (got …) |
| `E1024` | `std::invalid_argument` | the padded input length … is shorter than the kernel size … |
| `E1025` | `std::invalid_argument` | conv1d expects … input channel(s) but the input has … |
| `E1026` | `std::invalid_argument` | conv1d expects a 2-d input (channels, length) or a 3-d input (batch, channels, length), but the input has … dimension(s) |
| `E1027` | `std::invalid_argument` | the stride must be at least 1 (got …) |
| `E1028` | `std::invalid_argument` | the batch must contain at least one sample (got …) |
| `E1029` | `std::invalid_argument` | the embedding weight must be 2-d {rows, dim}, but it has shape … |
| `E1030` | `std::out_of_range` | embedding index … is out of range for … row(s) |
| `E1031` | `std::invalid_argument` | the value … cannot be an embedding index (NaN, Inf or not a whole number) |
| `E1032` | `std::invalid_argument` | the dropout probability must be in [0, 1] (got …) |
| `E1033` | `std::invalid_argument` | the last dimension(s) of the input (shape …) must match the normalized shape … |
| `E1034` | `std::invalid_argument` | … must have shape … but has shape … |
| `E1035` | `std::invalid_argument` | eps must be 0 or greater (got …) |
| `E1036` | `std::invalid_argument` | the momentum must be in [0, 1] (got …) |
| `E1037` | `std::invalid_argument` | batch_norm needs an input with at least 2 dimensions but the input has … |
| `E1038` | `std::invalid_argument` | batch_norm expects … channel(s) in dimension … but the input has … |
| `E1039` | `std::invalid_argument` | batch_norm in training mode needs more than one value per channel (got …) |
| `E1040` | `std::invalid_argument` | layer_norm in the columns layout normalizes one dimension (the features), but the normalized shape is … |
| `E1041` | `std::invalid_argument` | the gradient clipping limit must be a finite number greater than 0 (got …) |
| `W1042` | — | the gradient norm is NaN or Inf, this optimiser step is skipped |
| `E1043` | `std::invalid_argument` | weight decay must be a finite number, 0 or greater (got …) |
| `E1044` | `std::invalid_argument` | Nesterov momentum needs a momentum greater than 0 (got …) |
| `E1045` | `std::invalid_argument` | the Huber delta must be a finite number greater than 0 (got …) |
| `E1046` | `std::invalid_argument` | the value … is not a whole number, so it is not a class index |
| `E1047` | `std::invalid_argument` | the input must have … to … dimensions but it has … |
| `E1048` | `std::invalid_argument` | invalid pooling: kernel …, stride …, padding …, dilation … for length … |
| `E1049` | `std::invalid_argument` | bad shapes: … |
| `E1050` | `std::invalid_argument` | the width … cannot be split into … heads |
| `E1051` | `std::invalid_argument` | invalid convolution: … |
| `E1052` | `std::invalid_argument` | the residual body gives shape … but the shortcut gives … |
| `E1053` | `std::invalid_argument` | invalid recurrent layer: … |
| `E1054` | `std::invalid_argument` | invalid transformer: … |
| `E1055` | `std::invalid_argument` | invalid unfold / fold: … |

### Save and load

| Code | Exception | Message |
| --- | --- | --- |
| `E1101` | `std::runtime_error` | cannot open '…' for … |
| `E1102` | `std::runtime_error` | writing to … failed |
| `E1103` | `std::runtime_error` | … is not a … file: it starts with the bytes … instead of … |
| `E1104` | `std::runtime_error` | … uses format version …, but this library reads versions up to … |
| `E1105` | `std::runtime_error` | … ends too early: … more byte(s) are needed but only … remain |
| `E1106` | `std::runtime_error` | … is damaged: … |
| `E1107` | `std::invalid_argument` | … holds elements of type '…', but '…' was requested |
| `E1108` | `std::invalid_argument` | … holds the state of the optimizer '…', but this optimizer is '…' |
| `E1109` | `std::invalid_argument` | … does not fit this optimizer: … |

### Wave

| Code | Exception | Message |
| --- | --- | --- |
| `E1201` | `std::invalid_argument` | the signal is empty (… frame(s), … channel(s)), both must be at least 1 |
| `E1202` | `std::invalid_argument` | the sample rate must be at least 1 Hz |
| `E1203` | `std::invalid_argument` | a signal needs a tensor of shape (frames) or (frames, channels), got … |
| `E1204` | `std::invalid_argument` | invalid …: … |
| `E1205` | `std::out_of_range` | the region starting at frame … with … frame(s) is not inside the signal of … frame(s) |
| `E1206` | `std::invalid_argument` | the sample rates differ: … Hz and … Hz |
| `E1207` | `std::invalid_argument` | … channel(s) and … channel(s) do not fit together |
| `E1208` | `std::invalid_argument` | sample … is NaN or infinite |
| `E1209` | `std::runtime_error` | cannot open '…' for …: … |
| `E1210` | `std::invalid_argument` | unsupported audio format: … |
| `E1211` | `std::runtime_error` | decoding '…' failed: … |
| `E1212` | `std::runtime_error` | encoding '…' failed: … |
| `W1251` | — | frequency … Hz is at or above half the sample rate (… Hz), so the result aliases |
| `W1252` | — | the signal is …, so its shape cannot be scaled |
| `W1253` | — | the peak … is beyond full scale [-1, 1] and is clipped |
