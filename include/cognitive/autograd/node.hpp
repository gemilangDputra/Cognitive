#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cognitive/tensor/definition.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/memory/storage.hpp>

/**
 * @file node.hpp
 * @brief Graph nodes: what a tensor remembers about how it was made.
 *
 *  - `function_node`  : the result of an operation. Holds the backward
 *                       function and one edge per input.
 *  - `accumulate_node`: a leaf (a tensor the user made with `requires_grad`).
 *                       Owns the accumulated gradient.
 *
 * A tensor points at the node that produced it (`grad_fn`), a node points at
 * the nodes of its inputs (`next`, null for inputs that need no gradient).
 *
 * Saved tensors: an operation whose backward reads the *values* of a tensor (`a * b` reads `a` and `b`) tells
 * the node which tensors those are. The node remembers the version of their storage (memory/storage.hpp) and
 * `apply` refuses to run when one of them was written to in the meantime (`saved_tensor_modified`).
 * An in-place change to something the backward does not read (`a + b`) is harmless and not reported.
 */

namespace cognitive::autograd {
    /// One optional gradient per input of a node.
    template<typename T>
    using grad_list = std::vector<std::optional<tensor<T>>>;

    template<typename T>
    class node {
    public:
        node() = default;
        node(const node&) = delete;
        node& operator=(const node&) = delete;

        /// Tears the graph down with an explicit stack: letting `next` destroy itself
        /// recurses once per operation and overflows the call stack on long chains.
        virtual ~node() {
            std::vector<std::shared_ptr<node>> doomed = std::move(next);
            while (!doomed.empty()) {
                const std::shared_ptr<node> n = std::move(doomed.back());
                doomed.pop_back();
                if (!n || n.use_count() != 1) continue;   // still used elsewhere
                for (auto& child : n->next) doomed.push_back(std::move(child));
                n->next.clear();
            }
        }

        /// Maps the gradient of this node's output to one gradient per input.
        virtual grad_list<T> apply(const tensor<T>& grad_output) = 0;

        virtual std::string_view name() const noexcept = 0;
        virtual bool is_leaf() const noexcept { return false; }

        /// Frees what the backward function captured (saved tensors).
        virtual void release() noexcept {}

        std::vector<std::shared_ptr<node>> next;

        /// Version of the output storage when this node was made (unused for leaves).
        std::uint64_t output_version = 0;
    };

    template<typename T>
    class accumulate_node final : public node<T> {
    public:
        grad_list<T> apply(const tensor<T>& grad_output) override {
            accumulate(grad_output);
            return {};
        }

        std::string_view name() const noexcept override { return "AccumulateGrad"; }
        bool is_leaf() const noexcept override { return true; }

        /// `grad += g` (the first gradient is copied so it owns its memory).
        void accumulate(const tensor<T>& g) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (grad_) {
                grad_ = *grad_ + g;
            } else {
                grad_.emplace(g.copy());
            }
        }

        std::optional<tensor<T>> grad() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return grad_;
        }

        void reset() {
            std::lock_guard<std::mutex> lock(mutex_);
            grad_.reset();
        }

    private:
        mutable std::mutex mutex_;
        std::optional<tensor<T>> grad_;
    };

    template<typename T>
    class function_node final : public node<T> {
    public:
        using backward_fn = std::function<grad_list<T>(const tensor<T>&)>;

        function_node(std::string name, backward_fn backward)
            : name_(std::move(name)), backward_(std::move(backward)) {}

        /// Remembers the version of a storage the backward function will read (null is ignored).
        void save(std::shared_ptr<memory::storage<T>> storage) {
            if (!storage) return;
            const std::uint64_t version = storage->version();
            saved_.push_back({std::move(storage), version});
        }

        grad_list<T> apply(const tensor<T>& grad_output) override {
            if (!backward_) log::raise<log::code::graph_released>("backward()");
            // A saved tensor that was written to since the forward pass would give a silently wrong gradient.
            for (const saved_version& s : saved_) {
                const std::uint64_t now = s.storage->version();
                if (now != s.version) log::raise<log::code::saved_tensor_modified>("backward()", name_, s.version, now);
            }
            return backward_(grad_output);
        }

        std::string_view name() const noexcept override { return name_; }
        void release() noexcept override {
            backward_ = nullptr;
            saved_.clear();
        }

    private:
        struct saved_version {
            std::shared_ptr<memory::storage<T>> storage;
            std::uint64_t version;
        };

        std::string name_;
        backward_fn backward_;
        std::vector<saved_version> saved_;
    };
}
