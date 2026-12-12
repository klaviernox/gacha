#include "gene_gym/metaheuristics/coeas.hpp"
#include "gene_gym/metaheuristics/ga.hpp"
#include "gene_gym/metaheuristics/woa.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

struct SchedulingTask {
    int leo_index;
    int start_time;
    int data_amount;
};

struct SchedulingInstance {
    int max_slot;
    int leo_count;
    int executor_count;
    std::vector<SchedulingTask> tasks;
    // accessible[leo][exec][t] == 1 if link is available at slot t
    std::vector<std::vector<std::vector<int>>> accessible;
    // Transmission rate multiplier per (leo, exec)
    std::vector<std::vector<double>> coef;
};

SchedulingInstance generate_instance(int leo_count,
                                     int relay_count,
                                     int antenna_per_relay,
                                     int task_count,
                                     int max_slot,
                                     std::uint32_t seed) {
    std::mt19937 rng(seed);
    SchedulingInstance inst;
    inst.max_slot = max_slot;
    inst.leo_count = leo_count;
    inst.executor_count = relay_count * antenna_per_relay;

    // Generate contiguous visibility windows for each (leo, exec) pair.
    inst.accessible.assign(
        leo_count,
        std::vector<std::vector<int>>(inst.executor_count, std::vector<int>(max_slot, 0)));
    std::uniform_int_distribution<int> win_start_dist(0, max_slot / 2);
    std::uniform_int_distribution<int> win_len_dist(max_slot / 3, max_slot);

    for (int leo = 0; leo < leo_count; ++leo) {
        for (int r = 0; r < relay_count; ++r) {
            const int s = win_start_dist(rng);
            const int len = win_len_dist(rng);
            const int e = std::min(max_slot, s + len);
            for (int a = 0; a < antenna_per_relay; ++a) {
                const int exec = r * antenna_per_relay + a;
                for (int t = s; t < e; ++t) {
                    inst.accessible[leo][exec][t] = 1;
                }
            }
        }
    }

    inst.coef.assign(leo_count, std::vector<double>(inst.executor_count, 1.0));
    std::uniform_real_distribution<double> coef_dist(0.8, 1.6);
    for (int leo = 0; leo < leo_count; ++leo) {
        for (int exec = 0; exec < inst.executor_count; ++exec) {
            inst.coef[leo][exec] = coef_dist(rng);
        }
    }

    std::uniform_int_distribution<int> leo_dist(0, leo_count - 1);
    std::uniform_int_distribution<int> start_dist(0, max_slot / 3);
    std::uniform_int_distribution<int> data_dist(3, 10);
    inst.tasks.resize(task_count);
    for (auto &task : inst.tasks) {
        task.leo_index = leo_dist(rng);
        task.start_time = start_dist(rng);
        task.data_amount = data_dist(rng);
    }
    std::sort(inst.tasks.begin(), inst.tasks.end(), [](const SchedulingTask &a, const SchedulingTask &b) {
        return a.start_time < b.start_time;
    });

    return inst;
}

// Evaluates schedule: returns the maximum completion delay across all tasks (smaller is better).
int evaluate_schedule(const SchedulingInstance &inst, const std::vector<int> &schedule) {
    std::vector<std::vector<int>> leo_busy(inst.leo_count, std::vector<int>(inst.max_slot, 0));
    std::vector<std::vector<int>> exec_busy(inst.executor_count, std::vector<int>(inst.max_slot, 0));

    int max_delay = 0;
    const int task_count = static_cast<int>(inst.tasks.size());
    for (int idx = 0; idx < task_count; ++idx) {
        const auto &task = inst.tasks[idx];
        const int leo = task.leo_index;
        const int exec = schedule[idx];
        const int needed_slots =
            std::max(1, static_cast<int>(task.data_amount * inst.coef[leo][exec]));

        int finished_delay = inst.max_slot + 1;
        int slots = 0;
        for (int t = task.start_time; t < inst.max_slot; ++t) {
            if (inst.accessible[leo][exec][t] == 1 && !leo_busy[leo][t] && !exec_busy[exec][t]) {
                leo_busy[leo][t] = 1;
                exec_busy[exec][t] = 1;
                ++slots;
                if (slots >= needed_slots) {
                    finished_delay = t - task.start_time + 1;
                    break;
                }
            }
        }
        max_delay = std::max(max_delay, finished_delay);
    }
    return max_delay;
}

// Relaxed helper objective: ignores LEO/executor mutual-exclusion conflicts (same as COEAS calc_fitness_h).
int evaluate_schedule_relaxed(const SchedulingInstance &inst, const std::vector<int> &schedule) {
    int max_delay = 0;
    const int task_count = static_cast<int>(inst.tasks.size());
    for (int idx = 0; idx < task_count; ++idx) {
        const auto &task = inst.tasks[idx];
        const int leo = task.leo_index;
        const int exec = schedule[idx];
        const int needed_slots =
            std::max(1, static_cast<int>(task.data_amount * inst.coef[leo][exec]));

        int finished_delay = inst.max_slot + 1;
        int slots = 0;
        for (int t = task.start_time; t < inst.max_slot; ++t) {
            if (inst.accessible[leo][exec][t] == 1) {
                ++slots;
                if (slots >= needed_slots) {
                    finished_delay = t - task.start_time + 1;
                    break;
                }
            }
        }
        max_delay = std::max(max_delay, finished_delay);
    }
    return max_delay;
}

} // namespace

int main(int argc, char **argv) {
    int max_slot = 120;
    std::uint32_t seed = 42;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seed" && i + 1 < argc) {
            seed = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--slots" && i + 1 < argc) {
            max_slot = std::stoi(argv[++i]);
        }
    }

    std::cout << "Satellite-Relay Task Scheduling Demo (GA vs WOA vs HGWA vs COEAS)\n";
    std::cout << std::left << std::setw(7) << "Tasks" << std::setw(7) << "Execs" << std::setw(10)
              << "GA" << std::setw(10) << "WOA" << std::setw(10) << "HGWA" << std::setw(10)
              << "COEAS" << std::setw(9) << "GA(ms)" << std::setw(9) << "WOA(ms)" << std::setw(10)
              << "HGWA(ms)" << std::setw(10) << "COEAS(ms)" << "\n";
    std::cout << std::string(92, '-') << "\n";

    std::mt19937 rng(seed);
    for (int task_count = 20; task_count <= 50; task_count += 5) {
        const int leo_count = 12;
        const int relay_count = 4;
        const int antenna_per_relay = 2;
        auto inst = generate_instance(
            leo_count, relay_count, antenna_per_relay, task_count, max_slot, rng());

        auto eval = [&](const std::vector<int> &sched) { return evaluate_schedule(inst, sched); };
        auto better = [](int a, int b) { return a < b; };

        gene_gym::GAConfig ga_cfg;
        ga_cfg.population_size = 50;
        ga_cfg.max_epochs = 250;
        ga_cfg.patience = 20;
        ga_cfg.seed = rng();

        auto t1 = std::chrono::steady_clock::now();
        auto ga_res = gene_gym::GeneticAlgorithm::solve_discrete<int>(
            task_count, 0, inst.executor_count - 1, eval, better, ga_cfg);
        auto t2 = std::chrono::steady_clock::now();
        const auto ga_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();

        gene_gym::WOAConfig woa_cfg;
        woa_cfg.population_size = 50;
        woa_cfg.max_epochs = 250;
        woa_cfg.patience = 20;
        woa_cfg.seed = rng();

        auto t3 = std::chrono::steady_clock::now();
        auto woa_res = gene_gym::WhaleOptimization::solve_discrete<int>(
            task_count, 0, inst.executor_count - 1, eval, better, woa_cfg);
        auto t4 = std::chrono::steady_clock::now();
        const auto woa_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t4 - t3).count();

        gene_gym::HybridGAWOAConfig hgwa_cfg;
        hgwa_cfg.population_size = 50;
        hgwa_cfg.max_epochs = 250;
        hgwa_cfg.switch_patience = 15;
        hgwa_cfg.stop_patience = 35;
        hgwa_cfg.seed = rng();

        auto t5 = std::chrono::steady_clock::now();
        auto hgwa_res = gene_gym::HybridGAWOA::solve_discrete<int>(
            task_count, 0, inst.executor_count - 1, eval, better, hgwa_cfg);
        auto t6 = std::chrono::steady_clock::now();
        const auto hgwa_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t6 - t5).count();

        gene_gym::COEASConfig coeas_cfg;
        coeas_cfg.population_size = 50;
        coeas_cfg.max_epochs = 150;
        coeas_cfg.patience = 20;
        coeas_cfg.seed = rng();

        auto t7 = std::chrono::steady_clock::now();
        auto coeas_res = gene_gym::COEAS::solve_discrete(
            task_count,
            0,
            inst.executor_count - 1,
            [&](const std::vector<int> &sched) {
                return 1.0 / static_cast<double>(std::max(1, evaluate_schedule(inst, sched)));
            },
            [&](const std::vector<int> &sched) {
                return 1.0 / static_cast<double>(std::max(1, evaluate_schedule_relaxed(inst, sched)));
            },
            coeas_cfg);
        auto t8 = std::chrono::steady_clock::now();
        const auto coeas_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t8 - t7).count();
        const int coeas_delay = evaluate_schedule(inst, coeas_res.best_genome);

        std::cout << std::left << std::setw(7) << task_count << std::setw(7) << inst.executor_count
                  << std::setw(10) << ga_res.best_score << std::setw(10) << woa_res.best_score
                  << std::setw(10) << hgwa_res.best_score << std::setw(10) << coeas_delay
                  << std::setw(9) << ga_ms << std::setw(9) << woa_ms << std::setw(10) << hgwa_ms
                  << std::setw(10) << coeas_ms << "\n";
    }

    return 0;
}
