#pragma once

#include <memory>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <cognitive/autograd/mode.hpp>
#include <cognitive/autograd/node.hpp>
#include <cognitive/tensor/definition.hpp>

/**
 * @file engine.hpp
 * @brief Reverse-mode traversal of the graph: `backward()`.
 *
 * Gradients flow from the root to the leaves in dependency order: a node runs
 * once all nodes that consume its output have delivered their gradient, so a
 * value used several times receives the sum of its gradients. Backward
 * itself is not recorded (it runs with grad mode off).
 */

namespace cognitive::autograd {
    template<typename T, device::kind D>
    void run_backward(const std::type_identity_t<std::shared_ptr<node<T, D>>>& root, const tensor<T, D>& seed,
                      bool retain_graph) {
        const no_grad_guard guard;

        // 1. Count, for every node, how many consumers still have to deliver.
        std::unordered_map<node<T, D>*, std::size_t> pending;
        std::vector<node<T, D>*> all;
        std::vector<node<T, D>*> stack{root.get()};
        pending[root.get()] = 0;
        while (!stack.empty()) {
            node<T, D>* n = stack.back();
            stack.pop_back();
            all.push_back(n);
            for (const auto& child : n->next) {
                if (!child) continue;
                if (pending[child.get()]++ == 0) stack.push_back(child.get());
            }
        }

        // 2. Run nodes whose consumers are all done, accumulating gradients.
        std::unordered_map<node<T, D>*, tensor<T, D>> incoming;
        incoming.emplace(root.get(), seed);
        std::vector<node<T, D>*> ready{root.get()};

        while (!ready.empty()) {
            node<T, D>* n = ready.back();
            ready.pop_back();

            // A node that no gradient reached is not applied, but it must still count down its
            // children below, or a child shared with another path never becomes ready.
            if (auto found = incoming.find(n); found != incoming.end()) {
                tensor<T, D> grad = std::move(found->second);
                incoming.erase(found);

                grad_list<T, D> produced = n->apply(grad);
                for (std::size_t i = 0; i < n->next.size() && i < produced.size(); ++i) {
                    node<T, D>* child = n->next[i].get();
                    if (!child) continue;
                    if (produced[i]) {
                        auto slot = incoming.find(child);
                        if (slot == incoming.end()) incoming.emplace(child, std::move(*produced[i]));
                        else slot->second = slot->second + *produced[i];
                    }
                }
            }

            for (const auto& child : n->next) {
                if (child && --pending[child.get()] == 0) ready.push_back(child.get());
            }
        }

        // 3. Free the saved tensors unless the graph is kept for another pass.
        if (!retain_graph) {
            for (node<T, D>* n : all) n->release();
        }
    }
}
