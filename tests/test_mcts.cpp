#include "gacha/algorithms/search/mcts.hpp"
#include "test_common.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// 1. Single-player sequential decision model: choose 4 moves on a binary tree
//    where a unique target bitstring yields maximum reward.
// ---------------------------------------------------------------------------
struct BitChoiceState {
    int depth = 0;
    int code = 0;
};

struct BitChoiceModel {
    int horizon = 4;
    int target_code = 0b1011; // actions: 1, 0, 1, 1

    [[nodiscard]] bool is_terminal(const BitChoiceState &s) const noexcept {
        return s.depth >= horizon;
    }

    [[nodiscard]] std::vector<int> legal_actions(const BitChoiceState &s) const {
        if (is_terminal(s)) {
            return {};
        }
        return {0, 1};
    }

    [[nodiscard]] BitChoiceState apply_action(const BitChoiceState &s, int a) const noexcept {
        return BitChoiceState{s.depth + 1, (s.code << 1) | (a & 1)};
    }

    [[nodiscard]] double evaluate(const BitChoiceState &s) const noexcept {
        const int diff = s.code ^ target_code;
        int mismatches = 0;
        for (int i = 0; i < horizon; ++i) {
            mismatches += (diff >> i) & 1;
        }
        return static_cast<double>(horizon - mismatches) / static_cast<double>(horizon);
    }
};

// ---------------------------------------------------------------------------
// 2. Two-player zero-sum game: Tic-Tac-Toe with 2-arg evaluate(state, player).
// ---------------------------------------------------------------------------
struct TicTacToeState {
    std::array<int, 9> board{}; // 0 = empty, +1 = X, -1 = O
    int turn = 1;               // +1 or -1
};

struct TicTacToeModel {
    [[nodiscard]] static int winner(const TicTacToeState &s) noexcept {
        static constexpr int kLines[8][3] = {
            {0, 1, 2}, {3, 4, 5}, {6, 7, 8},
            {0, 3, 6}, {1, 4, 7}, {2, 5, 8},
            {0, 4, 8}, {2, 4, 6},
        };
        for (const auto &line : kLines) {
            const int sum = s.board[static_cast<std::size_t>(line[0])] +
                            s.board[static_cast<std::size_t>(line[1])] +
                            s.board[static_cast<std::size_t>(line[2])];
            if (sum == 3) {
                return 1;
            }
            if (sum == -3) {
                return -1;
            }
        }
        return 0;
    }

    [[nodiscard]] bool is_terminal(const TicTacToeState &s) const noexcept {
        if (winner(s) != 0) {
            return true;
        }
        for (int cell : s.board) {
            if (cell == 0) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] std::vector<int> legal_actions(const TicTacToeState &s) const {
        std::vector<int> acts;
        if (is_terminal(s)) {
            return acts;
        }
        for (int i = 0; i < 9; ++i) {
            if (s.board[static_cast<std::size_t>(i)] == 0) {
                acts.push_back(i);
            }
        }
        return acts;
    }

    [[nodiscard]] TicTacToeState apply_action(const TicTacToeState &s, int a) const noexcept {
        TicTacToeState next = s;
        next.board[static_cast<std::size_t>(a)] = s.turn;
        next.turn = -s.turn;
        return next;
    }

    [[nodiscard]] int current_player(const TicTacToeState &s) const noexcept { return s.turn; }

    [[nodiscard]] double evaluate(const TicTacToeState &s, int perspective_player) const noexcept {
        const int w = winner(s);
        if (w == 0) {
            return 0.0;
        }
        return (w == perspective_player) ? 1.0 : -1.0;
    }
};

// ---------------------------------------------------------------------------
// 3. Two-player zero-sum Subtraction Game (1-arg evaluate: player-to-move).
//    Take 1, 2, or 3 stones; player taking the last stone wins (so at 0 stones,
//    the player-to-move has already lost => evaluate == -1.0).
// ---------------------------------------------------------------------------
struct SubtractionModel {
    [[nodiscard]] bool is_terminal(int stones) const noexcept { return stones <= 0; }

    [[nodiscard]] std::vector<int> legal_actions(int stones) const {
        std::vector<int> acts;
        for (int take = 1; take <= 3 && take <= stones; ++take) {
            acts.push_back(take);
        }
        return acts;
    }

    [[nodiscard]] int apply_action(int stones, int take) const noexcept { return stones - take; }

    [[nodiscard]] double evaluate(int stones) const noexcept {
        return (stones <= 0) ? -1.0 : 0.0;
    }
};

// ---------------------------------------------------------------------------
// 4. PUCT model with prior + custom rollout policy.
// ---------------------------------------------------------------------------
struct PriorChoiceModel {
    [[nodiscard]] bool is_terminal(const BitChoiceState &s) const noexcept {
        return s.depth >= 3;
    }

    [[nodiscard]] std::vector<int> legal_actions(const BitChoiceState &s) const {
        return is_terminal(s) ? std::vector<int>{} : std::vector<int>{0, 1, 2};
    }

    [[nodiscard]] BitChoiceState apply_action(const BitChoiceState &s, int a) const noexcept {
        return BitChoiceState{s.depth + 1, s.code * 3 + a};
    }

    [[nodiscard]] double evaluate(const BitChoiceState &s) const noexcept {
        // Optimal path is (2, 1, 2) -> code = 2*9 + 1*3 + 2 = 23
        return (s.code == 23) ? 1.0 : 0.1 * static_cast<double>(s.code % 5);
    }

    [[nodiscard]] double prior(const BitChoiceState &s, int a) const noexcept {
        const int hinted = (s.depth == 1) ? 1 : 2;
        return (a == hinted) ? 0.7 : 0.15;
    }

    [[nodiscard]] int rollout_action(const BitChoiceState &s, std::mt19937 &rng) const {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        if (u(rng) < 0.6) {
            return (s.depth == 1) ? 1 : 2;
        }
        std::uniform_int_distribution<int> d(0, 2);
        return d(rng);
    }
};

void test_single_player_maximization_and_minimization() {
    BitChoiceModel model;
    gacha::MCTSConfig cfg;
    cfg.mode = gacha::MCTSMode::SinglePlayer;
    cfg.maximize = true;
    cfg.max_epochs = 400;
    cfg.record_history = true;
    cfg.seed = 42;

    const auto res = gacha::MCTS::search(BitChoiceState{}, model, cfg);
    GACHA_CHECK(res.best_action.has_value());
    GACHA_CHECK(*res.best_action == 1);
    GACHA_CHECK(res.best_terminal_state.has_value());
    GACHA_CHECK(res.best_terminal_state->code == model.target_code);
    GACHA_CHECK(std::abs(res.best_terminal_score - 1.0) < 1e-12);
    GACHA_CHECK(res.best_trajectory == (std::vector<int>{1, 0, 1, 1}));
    GACHA_CHECK(res.simulations == 400);
    GACHA_CHECK(res.eval_count == 400);
    GACHA_CHECK(res.history.size() == 400);

    // Minimization with large cost scale + reward normalization via make_mcts_model
    auto cost_model = gacha::make_mcts_model(
        [](const BitChoiceState &s) { return s.depth >= 4; },
        [](const BitChoiceState &s) {
            return s.depth >= 4 ? std::vector<int>{} : std::vector<int>{0, 1};
        },
        [](const BitChoiceState &s, int a) {
            return BitChoiceState{s.depth + 1, (s.code << 1) | (a & 1)};
        },
        [](const BitChoiceState &s) {
            // Minimum cost (100.0) at code == 0b0101 (5); others cost 100 + 50 * |code - 5|
            return 100.0 + 50.0 * std::abs(s.code - 5);
        });

    gacha::MCTSConfig min_cfg;
    min_cfg.mode = gacha::MCTSMode::SinglePlayer;
    min_cfg.maximize = false;
    min_cfg.normalize_rewards = true;
    min_cfg.max_epochs = 400;
    min_cfg.seed = 7;

    const auto min_res = gacha::MCTS::search(BitChoiceState{}, cost_model, min_cfg);
    GACHA_CHECK(min_res.best_action.has_value());
    GACHA_CHECK(*min_res.best_action == 0);
    GACHA_CHECK(min_res.best_terminal_state.has_value());
    GACHA_CHECK(min_res.best_terminal_state->code == 5);
    GACHA_CHECK(std::abs(min_res.best_terminal_score - 100.0) < 1e-12);
    GACHA_CHECK(min_res.best_trajectory == (std::vector<int>{0, 1, 0, 1}));
}

void test_two_player_tictactoe() {
    TicTacToeModel model;
    gacha::MCTSConfig cfg;
    cfg.mode = gacha::MCTSMode::TwoPlayerZeroSum;
    cfg.max_epochs = 600;
    cfg.seed = 42;

    // Case 1: X has an immediate winning move at cell 2:
    // X X .
    // O O .
    // . . .
    TicTacToeState win_state;
    win_state.board = {1, 1, 0, -1, -1, 0, 0, 0, 0};
    win_state.turn = 1;
    const auto r_win = gacha::MCTS::search(win_state, model, cfg);
    GACHA_CHECK(r_win.best_action.has_value());
    GACHA_CHECK(*r_win.best_action == 2);

    // Case 2: O threatens immediate win at cell 2; X must block at cell 2:
    // O O .
    // X . .
    // . . X
    TicTacToeState block_state;
    block_state.board = {-1, -1, 0, 1, 0, 0, 0, 0, 1};
    block_state.turn = 1;
    const auto r_block = gacha::MCTS::search(block_state, model, cfg);
    GACHA_CHECK(r_block.best_action.has_value());
    GACHA_CHECK(*r_block.best_action == 2);
}

void test_two_player_subtraction_1arg_eval() {
    SubtractionModel model;
    gacha::MCTSConfig cfg;
    cfg.mode = gacha::MCTSMode::TwoPlayerZeroSum;
    cfg.max_epochs = 800;
    cfg.seed = 123;

    // From 6 stones, taking 2 leaves 4 (a losing position for the opponent).
    const auto res = gacha::MCTS::search(6, model, cfg);
    GACHA_CHECK(res.best_action.has_value());
    GACHA_CHECK(*res.best_action == 2);
    GACHA_CHECK(!res.principal_variation.empty());
    GACHA_CHECK(res.principal_variation[0] == 2);
}

void test_puct_prior_and_rollout() {
    PriorChoiceModel model;
    gacha::MCTSConfig cfg;
    cfg.mode = gacha::MCTSMode::SinglePlayer;
    cfg.selection = gacha::MCTSSelectionPolicy::PUCT;
    cfg.maximize = true;
    cfg.max_epochs = 250;
    cfg.seed = 99;

    const auto res = gacha::MCTS::search(BitChoiceState{}, model, cfg);
    GACHA_CHECK(res.best_action.has_value());
    GACHA_CHECK(*res.best_action == 2);
    GACHA_CHECK(res.best_terminal_state.has_value());
    GACHA_CHECK(res.best_terminal_state->code == 23);

    // Root stats visits must sum to total simulations and priors must sum to 1.
    std::size_t total_visits = 0;
    double prior_sum = 0.0;
    for (const auto &st : res.root_stats) {
        total_visits += st.visits;
        prior_sum += st.prior;
    }
    GACHA_CHECK(total_visits == static_cast<std::size_t>(res.simulations));
    GACHA_CHECK(std::abs(prior_sum - 1.0) < 1e-12);
}

void test_determinism_observer_and_edge_cases() {
    BitChoiceModel model;
    gacha::MCTSConfig cfg;
    cfg.mode = gacha::MCTSMode::SinglePlayer;
    cfg.max_epochs = 0;
    cfg.max_evals = 120;
    cfg.observer_interval = 20;
    cfg.record_history = true;
    cfg.seed = 2026;

    int snapshots = 0;
    const auto r1 = gacha::MCTS::search(
        BitChoiceState{}, model, cfg,
        [&](const gacha::MCTSSnapshot<int> &snap) {
            ++snapshots;
            GACHA_CHECK(snap.simulation % 20 == 0);
            GACHA_CHECK(snap.tree_nodes >= 1);
        });
    const auto r2 = gacha::MCTS::search(BitChoiceState{}, model, cfg);

    GACHA_CHECK(snapshots == 6);
    GACHA_CHECK(r1.stop_reason == gacha::StopReason::MaxEvals);
    GACHA_CHECK(r1.eval_count == 120);
    GACHA_CHECK(r1.best_action == r2.best_action);
    GACHA_CHECK(r1.principal_variation == r2.principal_variation);
    GACHA_CHECK(r1.history == r2.history);

    // Terminal root state returns cleanly with no action.
    const auto r_term = gacha::MCTS::search(BitChoiceState{4, 0}, model, cfg);
    GACHA_CHECK(!r_term.best_action.has_value());
    GACHA_CHECK(r_term.simulations == 0);
    GACHA_CHECK(r_term.stop_reason == gacha::StopReason::ConditionMet);

    // Invalid configs
    gacha::MCTSConfig bad_cfg;
    bad_cfg.exploration_c = -0.5;
    GACHA_EXPECT_INVALID((void)gacha::MCTS::search(BitChoiceState{}, model, bad_cfg));

    // Passing a 2-arg-only model into SinglePlayer mode must throw invalid_argument.
    TicTacToeModel ttt;
    gacha::MCTSConfig wrong_mode;
    wrong_mode.mode = gacha::MCTSMode::SinglePlayer;
    GACHA_EXPECT_INVALID((void)gacha::MCTS::search(TicTacToeState{}, ttt, wrong_mode));
}

void test_policy_functors_and_custom_scorer() {
    static_assert(gacha::concepts::MCTSChildScorer<gacha::mcts_policy::UCT>);
    static_assert(gacha::concepts::MCTSChildScorer<gacha::mcts_policy::PUCT>);

    // Built-in policy functor matches MCTSConfig::selection bit-for-bit.
    PriorChoiceModel model;
    gacha::MCTSConfig cfg;
    cfg.mode = gacha::MCTSMode::SinglePlayer;
    cfg.selection = gacha::MCTSSelectionPolicy::PUCT;
    cfg.exploration_c = 1.6;
    cfg.fpu_value = 0.05;
    cfg.max_epochs = 200;
    cfg.seed = 55;

    const auto r_enum = gacha::MCTS::search(BitChoiceState{}, model, cfg);
    const auto r_policy =
        gacha::MCTS::search(BitChoiceState{}, model, gacha::mcts_policy::puct(1.6, 0.05), cfg);
    GACHA_CHECK(r_enum.best_action == r_policy.best_action);
    GACHA_CHECK(r_enum.best_terminal_score == r_policy.best_terminal_score);
    GACHA_CHECK(r_enum.principal_variation == r_policy.principal_variation);

    // Custom child-scoring lambda (e.g., UCB-like with custom exploration exponent)
    BitChoiceModel bit_model;
    gacha::MCTSConfig custom_cfg;
    custom_cfg.mode = gacha::MCTSMode::SinglePlayer;
    custom_cfg.selection = gacha::MCTSSelectionPolicy::UCT;
    custom_cfg.max_epochs = 300;
    custom_cfg.seed = 123;

    auto custom_scorer = [](double q, std::size_t child_visits, std::size_t parent_visits, double) {
        if (child_visits == 0) {
            return std::numeric_limits<double>::infinity();
        }
        return q + 1.2 * std::sqrt(std::log(static_cast<double>(std::max<std::size_t>(1, parent_visits))) /
                                   static_cast<double>(child_visits));
    };
    const auto r_custom = gacha::MCTS::search(BitChoiceState{}, bit_model, custom_scorer, custom_cfg);
    GACHA_CHECK(r_custom.best_action.has_value());
    GACHA_CHECK(*r_custom.best_action == 1);
    GACHA_CHECK(r_custom.best_terminal_state.has_value());
    GACHA_CHECK(r_custom.best_terminal_state->code == bit_model.target_code);
}

void test_rollout_truncation_does_not_pollute_best_terminal() {
    // Non-terminal states return an artificially low heuristic cost (1.0), while true terminal
    // states have real cost (100.0). Truncated rollouts must NOT overwrite best_terminal_* or
    // trigger target_score prematurely.
    auto make_depth_cost_model = [](int horizon) {
        return gacha::make_mcts_model(
            [horizon](const BitChoiceState &s) { return s.depth >= horizon; },
            [horizon](const BitChoiceState &s) {
                return s.depth >= horizon ? std::vector<int>{} : std::vector<int>{0, 1};
            },
            [](const BitChoiceState &s, int a) {
                return BitChoiceState{s.depth + 1, (s.code << 1) | (a & 1)};
            },
            [horizon](const BitChoiceState &s) {
                return (s.depth >= horizon) ? 100.0 : 1.0;
            });
    };

    // Case 1: Deep horizon where max_rollout_depth prevents reaching any terminal state.
    {
        const auto deep_model = make_depth_cost_model(20);
        gacha::MCTSConfig cfg;
        cfg.mode = gacha::MCTSMode::SinglePlayer;
        cfg.maximize = false;
        cfg.max_rollout_depth = 2;
        cfg.max_epochs = 12;
        cfg.target_score = 10.0; // Partial heuristic 1.0 <= 10.0 must NOT trigger TargetReached
        cfg.record_history = true;
        cfg.seed = 42;

        const auto res = gacha::MCTS::search(BitChoiceState{}, deep_model, cfg);
        GACHA_CHECK(!res.best_terminal_state.has_value());
        GACHA_CHECK(res.best_trajectory.empty());
        GACHA_CHECK(res.stop_reason == gacha::StopReason::MaxEpochs);
        GACHA_CHECK(res.simulations == 12);
        GACHA_CHECK(res.history.size() == 12);
        for (double v : res.history) {
            GACHA_CHECK(v > 0.0); // Consistent raw cost scale (not negated internal utility)
        }
    }

    // Case 2: Early rollouts are truncated (heuristic 1.0), later ones reach true terminal (100.0).
    {
        const auto mid_model = make_depth_cost_model(4);
        gacha::MCTSConfig cfg;
        cfg.mode = gacha::MCTSMode::SinglePlayer;
        cfg.maximize = false;
        cfg.max_rollout_depth = 2;
        cfg.max_epochs = 120;
        cfg.target_score = 100.0;
        cfg.seed = 42;

        const auto res = gacha::MCTS::search(BitChoiceState{}, mid_model, cfg);
        GACHA_CHECK(res.best_terminal_state.has_value());
        GACHA_CHECK(mid_model.is_terminal(*res.best_terminal_state));
        GACHA_CHECK(std::abs(res.best_terminal_score - 100.0) < 1e-12);
        GACHA_CHECK(res.best_trajectory.size() == 4);
        GACHA_CHECK(res.stop_reason == gacha::StopReason::TargetReached);
    }
}

} // namespace

int main() {
    test_single_player_maximization_and_minimization();
    test_two_player_tictactoe();
    test_two_player_subtraction_1arg_eval();
    test_puct_prior_and_rollout();
    test_determinism_observer_and_edge_cases();
    test_policy_functors_and_custom_scorer();
    test_rollout_truncation_does_not_pollute_best_terminal();
    std::cout << "test_mcts passed.\n";
    return 0;
}
