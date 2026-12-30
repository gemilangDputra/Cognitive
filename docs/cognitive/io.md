# Tensor Input and Output

Headers: `<cognitive/io/save.hpp>`, `<cognitive/io/load.hpp>` (included by `cognitive.hpp`).

## Syntax

```cpp
void save(const tensor<T>& t, const std::filesystem::path& file);
void save(const tensor<T>& t, std::ostream& os);

tensor<T> load<T>(const std::filesystem::path& file, layout lay = layout::row_major);
tensor<T> load<T>(const std::filesystem::path& file, autograd::requires_grad_t, layout lay = layout::row_major);
tensor<T> load<T>(std::istream& in, layout lay = layout::row_major);
```

The `.cten` extension is added if missing. Existing files are replaced. Open streams in binary mode.

## Example

```cpp
cognitive::save(t, "weights");                       // weights.cten
auto w = cognitive::load<float>("weights");
auto info = cognitive::io::inspect("weights");       // header only: info.dtype
```

## Errors

A damaged or unsupported file raises `std::runtime_error`; loading with the wrong element type raises `std::invalid_argument`. Types are never converted.

## Custom element types

Numbers and `bool` are supported. Specialize `cognitive::io::codec<T>` for others:

```cpp
struct point { std::uint32_t x, y; };

template<>
struct cognitive::io::codec<point> {
    static constexpr std::string_view name = "point.v1";
    static void encode(const point& p, cognitive::io::writer& out) {
        out.put<std::uint32_t>(p.x);
        out.put<std::uint32_t>(p.y);
    }
    static point decode(cognitive::io::reader& in) {
        auto x = in.get<std::uint32_t>();
        auto y = in.get<std::uint32_t>();
        return {x, y};
    }
    static constexpr std::size_t fixed_size = 8;   // optional
};
```

Printing is described in [Tensor](tensor.md#printing). Optimizer state uses `.copt` files ([Optimizers](../learn/optimizer/index.md)).
