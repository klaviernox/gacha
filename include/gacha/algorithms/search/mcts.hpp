#pragma once

#include "../../core/concepts.hpp"
#include "../../core/observer.hpp"
#include "../../core/stop.hpp"
#include "../../core/validation.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

namespace gacha {

namespace concepts {

template <typename Model, typename State>
using MCTSActionOf = std::decay_t<
    decltype(*std::begin(std::declval<const Model &>().legal_actions(std::declval<const State &>())))>;

template <typename Model, typename State>
concept MCTSHasCurrentPlayer = requires(const Model &m, const State &s) {
    { m.current_player(s) } -> std::convertible_to<int>;
};

template <typename Model, typename State>
concept MCTSHasPerspectiveEval = requires(const Model &m, const State &s, int player) {
    { m.evaluate(s, player) } -> std::convertible_to<double>;
};

template <typename Model, typename State>
concept MCTSHasScalarEval = requires(const Model &m, const State &s) {
    { m.evaluate(s) } -> std::convertible_to<double>;
};

template <typename Model, typename State, typename Action>
concept MCTSHasPrior = requires(const Model &m, const State &s, const Action &a) {
    { m.prior(s, a) } -> std::convertible_to<double>;
};

template <typename Model, typename State, typename Action>
concept MCTSHasRolloutPolicy = requires(const Model &m, const State &s, std::mt19937 &rng) {
    { m.rollout_action(s, rng) } -> std::convertible_to<Action>;
};

/**
 * @brief Concept satisfied by any sequential decision / game model for MCTS.
 *
 * Required member functions:
 *  - `bool is_terminal(const State &) const`
 *  - `Range<Action> legal_actions(const State &) const`
 *  - `State apply_action(const State &, const Action &) const`
 *  - `double evaluate(const State &) const` or `double evaluate(const State &, int player) const`
 *
 * Optional member functions (automatically detected at compile time):
 *  - `int current_player(const State &) const`
 *  - `double prior(const State &, const Action &) const`
 *  - `Action rollout_action(const State &, std::mt19937 &) const`
 */
template <typename Model, typename State>
concept MCTSModel = requires(const Model &m, const State &s) {
    { m.is_terminal(s) } -> std::convertible_to<bool>;
    std::begin(m.legal_actions(s));
    std::end(m.legal_actions(s));
    requires requires(const MCTSActionOf<Model, State> &a) {
        { m.apply_action(s, a) } -> std::convertible_to<State>;
    };
    requires(MCTSHasScalarEval<Model, State> || MCTSHasPerspectiveEval<Model, State>);
};

/**
 * @brief Child-selection scoring policy for MCTS tree descent:
 *        `(q_value, child_visits, parent_visits, prior) -> score`.
 */
template <typename Fn>
concept MCTSChildScorer =
    std::invocable<const Fn &, double, std::size_t, std::size_t, double> &&
    std::convertible_to<std::invoke_result_t<const Fn &, double, std::size_t, std::size_t, double>,
                        double>;

} // namespace concepts

namespace mcts_policy {

/**
 * @brief Upper Confidence Bound for Trees (UCT) child-selection policy.
 */
struct UCT {
    static constexpr bool eager_expansion = false;
    double exploration_c = 1.4142135623730951;

    [[nodiscard]] double prepare_parent(std::size_t parent_visits) const noexcept {
        return std::log(static_cast<double>(std::max<std::size_t>(1, parent_visits)));
    }

    [[nodiscard]] double score_prepared(double log_parent_n,
                                        double q_value,
                                        std::size_t child_visits,
                                        double) const noexcept {
        if (child_visits == 0) {
            return std::numeric_limits<double>::infinity();
        }
        return q_value + exploration_c * std::sqrt(log_parent_n / static_cast<double>(child_visits));
    }

    [[nodiscard]] double operator()(double q_value,
                                    std::size_t child_visits,
                                    std::size_t parent_visits,
                                    double prior) const noexcept {
        return score_prepared(prepare_parent(parent_visits), q_value, child_visits, prior);
    }
};

/**
 * @brief Predictor + UCT (PUCT) child-selection policy using prior probabilities and FPU.
 */
struct PUCT {
    static constexpr bool eager_expansion = true;
    double exploration_c = 1.4142135623730951;
    double fpu_value = 0.0;

    [[nodiscard]] double prepare_parent(std::size_t parent_visits) const noexcept {
        return std::sqrt(static_cast<double>(std::max<std::size_t>(1, parent_visits)));
    }

    [[nodiscard]] double score_prepared(double sqrt_parent_n,
                                        double q_value,
                                        std::size_t child_visits,
                                        double prior) const noexcept {
        const double q = (child_visits > 0) ? q_value : fpu_value;
        return q + exploration_c * prior * (sqrt_parent_n / (1.0 + static_cast<double>(child_visits)));
    }

    [[nodiscard]] double operator()(double q_value,
                                    std::size_t child_visits,
                                    std::size_t parent_visits,
                                    double prior) const noexcept {
        return score_prepared(prepare_parent(parent_visits), q_value, child_visits, prior);
    }
};

[[nodiscard]] constexpr UCT uct(double exploration_c = 1.4142135623730951) noexcept {
    return {exploration_c};
}

[[nodiscard]] constexpr PUCT puct(double exploration_c = 1.4142135623730951,
                                  double fpu_value = 0.0) noexcept {
    return {exploration_c, fpu_value};
}

} // namespace mcts_policy

enum class MCTSMode {
    SinglePlayer,
    TwoPlayerZeroSum,
};

enum class MCTSSelectionPolicy {
    UCT,
    PUCT,
};

enum class MCTSActionSelection {
    MostVisited,
    HighestValue,
};

struct MCTSConfig : RunOptions {
    MCTSMode mode = MCTSMode::SinglePlayer;
    MCTSSelectionPolicy selection = MCTSSelectionPolicy::UCT;
    MCTSActionSelection action_selection = MCTSActionSelection::MostVisited;
    bool maximize = true;           // SinglePlayer mode: maximize (true) or minimize (false) evaluate()
    double exploration_c = 1.4142135623730951; // sqrt(2)
    double fpu_value = 0.0;         // First-play urgency Q value for unvisited children in PUCT
    bool normalize_rewards = false; // Normalize Q to [0, 1] using observed [min, max] utility range
    int max_rollout_depth = 256;    // Maximum simulation rollout steps from a leaf (<= 0 = unlimited)
    int observer_interval = 1;      // Emit observer snapshot every N simulations

    MCTSConfig() noexcept {
        max_epochs = 500; // Number of MCTS simulations
        patience = 0;     // Typically disabled for tree search
    }
};

template <typename Action>
struct MCTSActionStats {
    Action action{};
    std::size_t visits = 0;
    double mean_value = 0.0;
    double prior = 1.0;
};

template <typename Action>
struct MCTSSnapshot {
    int simulation = 0;
    std::size_t eval_count = 0;
    std::size_t tree_nodes = 0;
    std::optional<Action> best_action{};
    double best_value = 0.0;
};

template <typename Action, typename State>
struct MCTSResult {
    std::optional<Action> best_action{};
    std::vector<MCTSActionStats<Action>> root_stats{};
    std::vector<Action> principal_variation{};
    std::optional<State> best_terminal_state{};
    double best_terminal_score = 0.0;
    std::vector<Action> best_trajectory{};
    int simulations = 0;
    std::size_t tree_nodes = 0;
    std::size_t eval_count = 0;
    double elapsed_ms = 0.0;
    StopReason stop_reason = StopReason::MaxEpochs;
    std::vector<double> history{};
    std::vector<std::size_t> history_evals{};
};

/**
 * @brief Lambda-backed MCTS model adapter for quick prototyping without defining a custom struct.
 */
template <typename TerminalFn, typename ActionsFn, typename ApplyFn, typename EvalFn>
struct LambdaMCTSModel {
    TerminalFn terminal_fn;
    ActionsFn actions_fn;
    ApplyFn apply_fn;
    EvalFn eval_fn;

    template <typename State>
    [[nodiscard]] bool is_terminal(const State &s) const {
        return static_cast<bool>(terminal_fn(s));
    }

    template <typename State>
    [[nodiscard]] auto legal_actions(const State &s) const {
        return actions_fn(s);
    }

    template <typename State, typename Action>
    [[nodiscard]] State apply_action(const State &s, const Action &a) const {
        return apply_fn(s, a);
    }

    template <typename State>
        requires std::invocable<const EvalFn &, const State &>
    [[nodiscard]] double evaluate(const State &s) const {
        return static_cast<double>(eval_fn(s));
    }

    template <typename State>
        requires std::invocable<const EvalFn &, const State &, int>
    [[nodiscard]] double evaluate(const State &s, int player) const {
        return static_cast<double>(eval_fn(s, player));
    }
};

template <typename TerminalFn, typename ActionsFn, typename ApplyFn, typename EvalFn>
[[nodiscard]] inline auto make_mcts_model(TerminalFn &&is_terminal,
                                          ActionsFn &&legal_actions,
                                          ApplyFn &&apply_action,
                                          EvalFn &&evaluate) {
    return LambdaMCTSModel<std::decay_t<TerminalFn>, std::decay_t<ActionsFn>,
                           std::decay_t<ApplyFn>, std::decay_t<EvalFn>>{
        std::forward<TerminalFn>(is_terminal),
        std::forward<ActionsFn>(legal_actions),
        std::forward<ApplyFn>(apply_action),
        std::forward<EvalFn>(evaluate),
    };
}

namespace detail::mcts {

inline constexpr std::size_t kNoParent = std::numeric_limits<std::size_t>::max();

inline void validate_config(const MCTSConfig &cfg) {
    detail::require(cfg.exploration_c >= 0.0 && std::isfinite(cfg.exploration_c),
                    "MCTSConfig: exploration_c must be finite and >= 0");
    detail::require(std::isfinite(cfg.fpu_value), "MCTSConfig: fpu_value must be finite");
    detail::require(cfg.observer_interval >= 1, "MCTSConfig: observer_interval must be >= 1");
}

template <typename Model, typename State>
[[nodiscard]] inline int state_player(const Model &model, const State &state, int depth) {
    if constexpr (concepts::MCTSHasCurrentPlayer<Model, State>) {
        return static_cast<int>(model.current_player(state));
    } else {
        return depth & 1;
    }
}

template <typename Model, typename State, typename Action>
[[nodiscard]] inline std::vector<double> compute_normalized_priors(
    const Model &model,
    const State &state,
    const std::vector<Action> &actions) {
    const std::size_t k = actions.size();
    std::vector<double> priors(k, k > 0 ? (1.0 / static_cast<double>(k)) : 0.0);
    if constexpr (concepts::MCTSHasPrior<Model, State, Action>) {
        double sum = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            const double p = static_cast<double>(model.prior(state, actions[i]));
            priors[i] = (std::isfinite(p) && p > 0.0) ? p : 0.0;
            sum += priors[i];
        }
        if (sum > 0.0) {
            for (double &p : priors) {
                p /= sum;
            }
        } else if (k > 0) {
            std::fill(priors.begin(), priors.end(), 1.0 / static_cast<double>(k));
        }
    }
    return priors;
}

template <typename Model, typename State, typename Action>
[[nodiscard]] inline std::vector<Action> collect_actions(const Model &model, const State &state) {
    auto range = model.legal_actions(state);
    return std::vector<Action>(std::begin(range), std::end(range));
}

} // namespace detail::mcts

/**
 * @brief General-purpose Monte Carlo Tree Search (MCTS) supporting UCT/PUCT selection,
 *        custom child-scoring policies (`mcts_policy::uct()`, `mcts_policy::puct()`, or lambdas),
 *        single-player optimization, and two-player zero-sum games.
 */
class MCTS {
  public:
    /**
     * @brief Runs MCTS with a compile-time child-selection scoring policy functor.
     */
    template <typename State, typename Model, typename ScorerFn, typename ObserverFn = NoopObserver>
        requires concepts::MCTSModel<Model, State> &&
                 concepts::MCTSChildScorer<ScorerFn> &&
                 concepts::EpochObserver<ObserverFn,
                                         MCTSSnapshot<concepts::MCTSActionOf<Model, State>>>
    static MCTSResult<concepts::MCTSActionOf<Model, State>, State> search(
        const State &root_state,
        const Model &model,
        ScorerFn &&scorer,
        const MCTSConfig &config = {},
        ObserverFn &&observer = {}) {
        return search_impl(root_state, model, std::forward<ScorerFn>(scorer), config,
                           std::forward<ObserverFn>(observer));
    }

    /**
     * @brief Runs MCTS using `config.selection` (`UCT` or `PUCT`), dispatched once at entry.
     */
    template <typename State, typename Model, typename ObserverFn = NoopObserver>
        requires concepts::MCTSModel<Model, State> &&
                 concepts::EpochObserver<ObserverFn,
                                         MCTSSnapshot<concepts::MCTSActionOf<Model, State>>>
    static MCTSResult<concepts::MCTSActionOf<Model, State>, State> search(
        const State &root_state,
        const Model &model,
        const MCTSConfig &config = {},
        ObserverFn &&observer = {}) {
        if (config.selection == MCTSSelectionPolicy::PUCT) {
            return search_impl(root_state, model,
                               mcts_policy::puct(config.exploration_c, config.fpu_value), config,
                               std::forward<ObserverFn>(observer));
        }
        return search_impl(root_state, model, mcts_policy::uct(config.exploration_c), config,
                           std::forward<ObserverFn>(observer));
    }

  private:
    template <typename ScorerFn>
    static constexpr bool has_prepared_scorer_v =
        requires(const ScorerFn &s, std::size_t n, double q, double p) {
            { s.prepare_parent(n) };
            { s.score_prepared(s.prepare_parent(n), q, n, p) } -> std::convertible_to<double>;
        };

    template <typename ScorerFn>
    static constexpr bool has_eager_trait_v = requires {
        { std::decay_t<ScorerFn>::eager_expansion } -> std::convertible_to<bool>;
    };

    template <typename State, typename Model, typename ScorerFn, typename ObserverFn>
    static MCTSResult<concepts::MCTSActionOf<Model, State>, State> search_impl(
        const State &root_state,
        const Model &model,
        const ScorerFn &scorer,
        const MCTSConfig &config,
        ObserverFn &&observer) {
        using Action = concepts::MCTSActionOf<Model, State>;

        detail::mcts::validate_config(config);
        detail::StopTracker tracker(config);

        if constexpr (!concepts::MCTSHasScalarEval<Model, State>) {
            detail::require(config.mode == MCTSMode::TwoPlayerZeroSum,
                            "MCTS: SinglePlayer mode requires model.evaluate(state)");
        }

        const bool use_eager_expansion = [&]() noexcept -> bool {
            if constexpr (has_eager_trait_v<ScorerFn>) {
                return std::decay_t<ScorerFn>::eager_expansion;
            } else {
                return config.selection == MCTSSelectionPolicy::PUCT;
            }
        }();

        struct Node {
            State state;
            Action incoming_action{};
            std::size_t parent = detail::mcts::kNoParent;
            int player = 0;
            int actor_player = 0;
            int depth = 0;
            bool terminal = false;
            bool expanded = false;
            double prior = 1.0;
            std::size_t visits = 0;
            double value_sum = 0.0;
            std::vector<Action> untried_actions{};
            std::vector<std::size_t> children{};
        };

        std::mt19937 rng(config.seed);
        std::vector<Node> nodes;
        nodes.reserve(static_cast<std::size_t>(std::max(16, config.max_epochs + 1)));

        auto make_node = [&](State s,
                             Action incoming,
                             std::size_t parent_idx,
                             int actor_p,
                             int depth,
                             double prior_prob) -> std::size_t {
            Node node{std::move(s)};
            node.incoming_action = std::move(incoming);
            node.parent = parent_idx;
            node.player = detail::mcts::state_player(model, node.state, depth);
            node.actor_player = actor_p;
            node.depth = depth;
            node.terminal = static_cast<bool>(model.is_terminal(node.state));
            node.prior = prior_prob;
            if (!node.terminal && !use_eager_expansion) {
                node.untried_actions =
                    detail::mcts::collect_actions<Model, State, Action>(model, node.state);
                if (node.untried_actions.empty()) {
                    node.terminal = true;
                } else {
                    std::shuffle(node.untried_actions.begin(), node.untried_actions.end(), rng);
                }
            }
            const std::size_t idx = nodes.size();
            nodes.push_back(std::move(node));
            return idx;
        };

        const std::size_t root_idx =
            make_node(root_state, Action{}, detail::mcts::kNoParent, 0, 0, 1.0);

        MCTSResult<Action, State> result;

        // Early exit if root is already terminal or has no legal actions.
        if (nodes[root_idx].terminal) {
            result.tree_nodes = nodes.size();
            result.elapsed_ms = tracker.elapsed_ms();
            result.stop_reason = StopReason::ConditionMet;
            return result;
        }
        if (use_eager_expansion) {
            auto root_actions =
                detail::mcts::collect_actions<Model, State, Action>(model, nodes[root_idx].state);
            if (root_actions.empty()) {
                nodes[root_idx].terminal = true;
                result.tree_nodes = nodes.size();
                result.elapsed_ms = tracker.elapsed_ms();
                result.stop_reason = StopReason::ConditionMet;
                return result;
            }
        }

        double min_u = std::numeric_limits<double>::infinity();
        double max_u = -std::numeric_limits<double>::infinity();
        auto normalize_q = [&](double q) noexcept -> double {
            if (!config.normalize_rewards || !(max_u > min_u)) {
                return q;
            }
            return (q - min_u) / (max_u - min_u);
        };

        auto expand_all_puct = [&](std::size_t idx) {
            if (nodes[idx].expanded || nodes[idx].terminal) {
                return;
            }
            auto actions =
                detail::mcts::collect_actions<Model, State, Action>(model, nodes[idx].state);
            if (actions.empty()) {
                nodes[idx].terminal = true;
                nodes[idx].expanded = true;
                return;
            }
            const auto priors = detail::mcts::compute_normalized_priors(model, nodes[idx].state, actions);
            const int actor = nodes[idx].player;
            const int child_depth = nodes[idx].depth + 1;
            nodes[idx].children.reserve(actions.size());
            for (std::size_t i = 0; i < actions.size(); ++i) {
                State next_s = model.apply_action(nodes[idx].state, actions[i]);
                const std::size_t child_idx =
                    make_node(std::move(next_s), std::move(actions[i]), idx, actor, child_depth, priors[i]);
                nodes[idx].children.push_back(child_idx);
            }
            nodes[idx].expanded = true;
        };

        auto select_child = [&](std::size_t idx) -> std::size_t {
            const auto &parent = nodes[idx];
            const std::size_t parent_visits = parent.visits;

            std::size_t best_child = parent.children[0];
            double best_score = -std::numeric_limits<double>::infinity();

            if constexpr (has_prepared_scorer_v<ScorerFn>) {
                const auto parent_cache = scorer.prepare_parent(parent_visits);
                for (std::size_t c_idx : parent.children) {
                    const auto &child = nodes[c_idx];
                    const double q = (child.visits > 0)
                                         ? normalize_q(child.value_sum /
                                                       static_cast<double>(child.visits))
                                         : config.fpu_value;
                    const double score = static_cast<double>(
                        scorer.score_prepared(parent_cache, q, child.visits, child.prior));
                    if (score > best_score) {
                        best_score = score;
                        best_child = c_idx;
                    }
                }
            } else {
                for (std::size_t c_idx : parent.children) {
                    const auto &child = nodes[c_idx];
                    const double q = (child.visits > 0)
                                         ? normalize_q(child.value_sum /
                                                       static_cast<double>(child.visits))
                                         : config.fpu_value;
                    const double score =
                        static_cast<double>(scorer(q, child.visits, parent_visits, child.prior));
                    if (score > best_score) {
                        best_score = score;
                        best_child = c_idx;
                    }
                }
            }
            return best_child;
        };

        auto pick_best_root_child = [&]() -> std::optional<std::size_t> {
            const auto &root = nodes[root_idx];
            if (root.children.empty()) {
                return std::nullopt;
            }
            std::size_t best_c = root.children[0];
            for (std::size_t i = 1; i < root.children.size(); ++i) {
                const std::size_t c = root.children[i];
                if (config.action_selection == MCTSActionSelection::MostVisited) {
                    if (nodes[c].visits > nodes[best_c].visits ||
                        (nodes[c].visits == nodes[best_c].visits &&
                         nodes[c].visits > 0 &&
                         (nodes[c].value_sum / static_cast<double>(nodes[c].visits)) >
                             (nodes[best_c].value_sum / static_cast<double>(nodes[best_c].visits)))) {
                        best_c = c;
                    }
                } else {
                    const double qc = nodes[c].visits > 0
                                          ? (nodes[c].value_sum / static_cast<double>(nodes[c].visits))
                                          : -std::numeric_limits<double>::infinity();
                    const double qb = nodes[best_c].visits > 0
                                          ? (nodes[best_c].value_sum /
                                             static_cast<double>(nodes[best_c].visits))
                                          : -std::numeric_limits<double>::infinity();
                    if (qc > qb || (qc == qb && nodes[c].visits > nodes[best_c].visits)) {
                        best_c = c;
                    }
                }
            }
            return best_c;
        };

        bool has_best_terminal = false;
        double best_terminal_raw =
            config.maximize ? -std::numeric_limits<double>::infinity()
                            : std::numeric_limits<double>::infinity();
        double prev_best_tracked = -std::numeric_limits<double>::infinity();

        int sim = 0;
        while (true) {
            if (tracker.epoch_limit_reached(sim)) {
                tracker.set_stop_reason(StopReason::MaxEpochs);
                break;
            }
            if (tracker.budget_exhausted()) {
                tracker.set_stop_reason(StopReason::MaxEvals);
                break;
            }
            ++sim;

            // 1. Selection & 2. Expansion
            std::size_t curr = root_idx;
            if (!use_eager_expansion) {
                while (!nodes[curr].terminal) {
                    if (!nodes[curr].untried_actions.empty()) {
                        Action act = std::move(nodes[curr].untried_actions.back());
                        nodes[curr].untried_actions.pop_back();
                        State next_s = model.apply_action(nodes[curr].state, act);
                        const int actor = nodes[curr].player;
                        const int next_depth = nodes[curr].depth + 1;
                        const std::size_t child_idx =
                            make_node(std::move(next_s), std::move(act), curr, actor, next_depth, 1.0);
                        nodes[curr].children.push_back(child_idx);
                        curr = child_idx;
                        break;
                    }
                    curr = select_child(curr);
                }
            } else {
                // PUCT: descend through expanded nodes; expand a visited leaf before simulating.
                while (!nodes[curr].terminal) {
                    if (!nodes[curr].expanded) {
                        if (curr == root_idx || nodes[curr].visits > 0) {
                            expand_all_puct(curr);
                            if (nodes[curr].terminal || nodes[curr].children.empty()) {
                                break;
                            }
                            curr = select_child(curr);
                        }
                        break;
                    }
                    if (nodes[curr].children.empty()) {
                        break;
                    }
                    curr = select_child(curr);
                }
            }

            // 3. Simulation (Rollout)
            State sim_state = nodes[curr].state;
            int sim_depth = nodes[curr].depth;
            int rollout_steps = 0;
            std::vector<Action> rollout_actions;

            while (!model.is_terminal(sim_state) &&
                   (config.max_rollout_depth <= 0 || rollout_steps < config.max_rollout_depth)) {
                Action act{};
                if constexpr (concepts::MCTSHasRolloutPolicy<Model, State, Action>) {
                    act = model.rollout_action(sim_state, rng);
                } else {
                    auto acts = detail::mcts::collect_actions<Model, State, Action>(model, sim_state);
                    if (acts.empty()) {
                        break;
                    }
                    std::uniform_int_distribution<std::size_t> pick(0, acts.size() - 1);
                    act = std::move(acts[pick(rng)]);
                }
                sim_state = model.apply_action(sim_state, act);
                if (config.mode == MCTSMode::SinglePlayer) {
                    rollout_actions.push_back(std::move(act));
                }
                ++rollout_steps;
                ++sim_depth;
            }

            // 4. Evaluation & Backpropagation
            const bool had_best_terminal_before = has_best_terminal;
            tracker.count_eval();
            if (config.mode == MCTSMode::SinglePlayer) {
                double raw_score = 0.0;
                if constexpr (concepts::MCTSHasScalarEval<Model, State>) {
                    raw_score = static_cast<double>(model.evaluate(sim_state));
                }
                detail::require(std::isfinite(raw_score),
                                "MCTS: model.evaluate returned non-finite value");

                const bool reached_terminal = static_cast<bool>(model.is_terminal(sim_state));
                if (reached_terminal) {
                    const bool is_new_best =
                        !has_best_terminal ||
                        (config.maximize ? (raw_score > best_terminal_raw)
                                         : (raw_score < best_terminal_raw));
                    if (is_new_best) {
                        has_best_terminal = true;
                        best_terminal_raw = raw_score;
                        result.best_terminal_score = raw_score;
                        result.best_terminal_state = sim_state;

                        // Reconstruct full trajectory from root to leaf + rollout actions.
                        std::vector<Action> traj;
                        for (std::size_t p = curr; p != root_idx; p = nodes[p].parent) {
                            traj.push_back(nodes[p].incoming_action);
                        }
                        std::reverse(traj.begin(), traj.end());
                        traj.insert(traj.end(), rollout_actions.begin(), rollout_actions.end());
                        result.best_trajectory = std::move(traj);
                    }
                }

                const double utility = config.maximize ? raw_score : -raw_score;
                min_u = std::min(min_u, utility);
                max_u = std::max(max_u, utility);

                for (std::size_t p = curr; p != detail::mcts::kNoParent; p = nodes[p].parent) {
                    nodes[p].visits += 1;
                    nodes[p].value_sum += utility;
                }
            } else {
                // TwoPlayerZeroSum mode:
                // - If 2-arg evaluate(state, player) exists: evaluate from root player's perspective.
                // - Else 1-arg evaluate(state) is interpreted from the player-to-move at sim_state.
                int ref_player = 0;
                double ref_value = 0.0;
                if constexpr (concepts::MCTSHasPerspectiveEval<Model, State>) {
                    ref_player = nodes[root_idx].player;
                    ref_value = static_cast<double>(model.evaluate(sim_state, ref_player));
                } else {
                    ref_player = detail::mcts::state_player(model, sim_state, sim_depth);
                    ref_value = static_cast<double>(model.evaluate(sim_state));
                }
                detail::require(std::isfinite(ref_value),
                                "MCTS: model.evaluate returned non-finite value");

                min_u = std::min({min_u, ref_value, -ref_value});
                max_u = std::max({max_u, ref_value, -ref_value});

                for (std::size_t p = curr; p != detail::mcts::kNoParent; p = nodes[p].parent) {
                    nodes[p].visits += 1;
                    if (p == root_idx) {
                        nodes[p].value_sum +=
                            (nodes[p].player == ref_player) ? ref_value : -ref_value;
                    } else {
                        const double reward =
                            (nodes[p].actor_player == ref_player) ? ref_value : -ref_value;
                        nodes[p].value_sum += reward;
                    }
                }
            }

            // Track history, observer, and stop conditions.
            const auto best_c_opt = pick_best_root_child();
            double tracked_val = 0.0;
            if (config.mode == MCTSMode::SinglePlayer) {
                if (has_best_terminal) {
                    tracked_val = best_terminal_raw;
                } else if (best_c_opt.has_value() && nodes[*best_c_opt].visits > 0) {
                    const double mean_u =
                        nodes[*best_c_opt].value_sum / static_cast<double>(nodes[*best_c_opt].visits);
                    tracked_val = config.maximize ? mean_u : -mean_u;
                }
            } else if (best_c_opt.has_value() && nodes[*best_c_opt].visits > 0) {
                tracked_val =
                    nodes[*best_c_opt].value_sum / static_cast<double>(nodes[*best_c_opt].visits);
            }

            if (config.record_history) {
                result.history.push_back(tracked_val);
                result.history_evals.push_back(tracker.eval_count());
            }

            if constexpr (!is_noop_observer_v<ObserverFn>) {
                if (sim % config.observer_interval == 0) {
                    std::optional<Action> best_act;
                    if (best_c_opt.has_value()) {
                        best_act = nodes[*best_c_opt].incoming_action;
                    }
                    observer(MCTSSnapshot<Action>{
                        sim, tracker.eval_count(), nodes.size(), best_act, tracked_val});
                }
            }

            // Check target_score / patience / max_evals / max_epochs cleanly.
            // In SinglePlayer mode, target_score is only checked once a true terminal state
            // has been reached so truncated heuristic rollouts cannot trigger TargetReached.
            bool should_stop = false;
            if (config.mode == MCTSMode::SinglePlayer && !has_best_terminal) {
                tracker.mark_stagnant();
                if (tracker.budget_exhausted()) {
                    tracker.set_stop_reason(StopReason::MaxEvals);
                    should_stop = true;
                } else if (config.patience > 0 && tracker.stagnation() >= config.patience) {
                    tracker.set_stop_reason(StopReason::Patience);
                    should_stop = true;
                } else if (tracker.epoch_limit_reached(sim)) {
                    tracker.set_stop_reason(StopReason::MaxEpochs);
                    should_stop = true;
                }
            } else if (config.mode == MCTSMode::SinglePlayer && !config.maximize) {
                const double prev_for_cmp =
                    !had_best_terminal_before ? std::numeric_limits<double>::infinity()
                                              : prev_best_tracked;
                should_stop = tracker.update_epoch(sim, tracked_val, prev_for_cmp,
                                                   concepts::LessComparator{});
                prev_best_tracked = tracked_val;
            } else {
                const double prev_for_cmp =
                    ((config.mode == MCTSMode::SinglePlayer && !had_best_terminal_before) ||
                     (config.mode != MCTSMode::SinglePlayer && sim == 1))
                        ? -std::numeric_limits<double>::infinity()
                        : prev_best_tracked;
                should_stop = tracker.update_epoch(sim, tracked_val, prev_for_cmp,
                                                   concepts::GreaterComparator{});
                prev_best_tracked = tracked_val;
            }
            if (should_stop) {
                break;
            }
        }

        // Populate root action statistics and principal variation.
        const auto &root = nodes[root_idx];
        result.root_stats.reserve(root.children.size());
        for (std::size_t c : root.children) {
            const auto &child = nodes[c];
            const double mean_v =
                child.visits > 0 ? (child.value_sum / static_cast<double>(child.visits)) : 0.0;
            result.root_stats.push_back(
                MCTSActionStats<Action>{child.incoming_action, child.visits, mean_v, child.prior});
        }
        std::sort(result.root_stats.begin(), result.root_stats.end(),
                  [](const MCTSActionStats<Action> &a, const MCTSActionStats<Action> &b) {
                      if (a.visits != b.visits) {
                          return a.visits > b.visits;
                      }
                      return a.mean_value > b.mean_value;
                  });

        if (const auto best_c = pick_best_root_child(); best_c.has_value()) {
            result.best_action = nodes[*best_c].incoming_action;
        }

        // Extract principal variation by following most-visited children down the tree.
        std::size_t pv_node = root_idx;
        while (!nodes[pv_node].children.empty()) {
            std::size_t best_c = nodes[pv_node].children[0];
            for (std::size_t c : nodes[pv_node].children) {
                if (nodes[c].visits > nodes[best_c].visits ||
                    (nodes[c].visits == nodes[best_c].visits &&
                     nodes[c].visits > 0 &&
                     (nodes[c].value_sum / static_cast<double>(nodes[c].visits)) >
                         (nodes[best_c].value_sum / static_cast<double>(nodes[best_c].visits)))) {
                    best_c = c;
                }
            }
            if (nodes[best_c].visits == 0) {
                break;
            }
            result.principal_variation.push_back(nodes[best_c].incoming_action);
            pv_node = best_c;
        }

        result.simulations = sim;
        result.tree_nodes = nodes.size();
        result.eval_count = tracker.eval_count();
        result.elapsed_ms = tracker.elapsed_ms();
        result.stop_reason = tracker.stop_reason();
        return result;
    }
};

} // namespace gacha
