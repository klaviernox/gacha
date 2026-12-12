#include "mini_json.hpp"
#include "playground_api.hpp"
#include "test_common.hpp"

#include <string>

namespace {

void test_mini_json_roundtrip() {
    const auto parsed = gene_gym::web_json::parse(
        R"({"flag":true,"empty":null,"num":-3.5e1,"text":"hi \"wasm\"\n","arr":[1,2,3]})");
    GGYM_CHECK(parsed.is_object());
    GGYM_CHECK(parsed.get("flag").as_bool() == true);
    GGYM_CHECK(parsed.get("empty").is_null());
    GGYM_CHECK(parsed.get("num").as_double() == -35.0);
    GGYM_CHECK(parsed.get("text").as_string() == "hi \"wasm\"\n");
    GGYM_CHECK(parsed.get("arr").arr_val.size() == 3);

    const std::string dumped = gene_gym::web_json::dump(parsed);
    const auto reparsed = gene_gym::web_json::parse(dumped);
    GGYM_CHECK(reparsed.get("arr").arr_val[2].as_int() == 3);
}

void test_grid_api_and_svg() {
    const std::string req = R"({
        "rows": 5,
        "cols": 5,
        "grid": [
            ".....",
            ".##..",
            "..H..",
            ".##..",
            "....."
        ],
        "start": [0, 0],
        "goal": [4, 4],
        "keypoints": [[0, 4], [4, 0]],
        "multi_objective": true,
        "compare_heuristics": true,
        "epochs": 40,
        "seed": 42
    })";
    int progress_calls = 0;
    const std::string raw = gene_gym::web::solve_grid(req, [&](const std::string &, double, double) {
        ++progress_calls;
    });
    const auto res = gene_gym::web_json::parse(raw);
    GGYM_CHECK(res.get("ok").as_bool());
    GGYM_CHECK(res.get("solvable").as_bool());
    GGYM_CHECK(!res.get("solutions").arr_val.empty());
    GGYM_CHECK(!res.get("comparisons").arr_val.empty());
    GGYM_CHECK(progress_calls >= 2);

    const std::string svg_raw = gene_gym::web::export_svg(R"({
        "kind": "grid",
        "rows": 5,
        "cols": 5,
        "grid": [".....",".##..","..H..",".##..","....."],
        "start": [0, 0],
        "goal": [4, 4],
        "keypoints": [[0, 4]],
        "paths": [{"label": "len=13", "color": "#2563eb", "cells": [[0,0],[0,1],[0,2],[0,3],[0,4]]}]
    })");
    const auto svg_res = gene_gym::web_json::parse(svg_raw);
    GGYM_CHECK(svg_res.get("ok").as_bool());
    GGYM_CHECK(svg_res.get("svg").as_string().find("<svg ") != std::string::npos);
}

void test_tsp_api_and_replay() {
    const std::string req = R"({
        "cities": [[10,10],[80,15],[85,80],[20,75],[50,45],[35,20]],
        "solvers": ["aco", "hlns", "ga", "sa", "tabu"],
        "population_size": 16,
        "epochs": 25,
        "seed": 42
    })";
    int progress_calls = 0;
    const std::string raw = gene_gym::web::solve_tsp(req, [&](const std::string &, double, double) {
        ++progress_calls;
    });
    const auto res = gene_gym::web_json::parse(raw);
    GGYM_CHECK(res.get("ok").as_bool());
    GGYM_CHECK(res.get("solvers").arr_val.size() == 5);
    GGYM_CHECK(progress_calls > 0);
    for (const auto &s : res.get("solvers").arr_val) {
        GGYM_CHECK(s.get("best_score").as_double() > 0.0);
        GGYM_CHECK(s.get("best_tour").arr_val.size() == 6);
        GGYM_CHECK(!s.get("history").arr_val.empty());
        GGYM_CHECK(!s.get("frames").arr_val.empty());
    }

    const std::string bad_raw = gene_gym::web::solve_tsp(R"({"cities": [[0,0],[1,1]]})");
    const auto bad = gene_gym::web_json::parse(bad_raw);
    GGYM_CHECK(!bad.get("ok").as_bool());
    GGYM_CHECK(!bad.get("error").as_string().empty());
}

void test_continuous_nsga2_minball_apis() {
    const auto cont = gene_gym::web_json::parse(gene_gym::web::solve_continuous(R"({
        "func": "rastrigin",
        "dim": 2,
        "boundary": "clamp",
        "solvers": ["pso", "woa", "de_rand1", "de_best1", "ga", "sa"],
        "population_size": 16,
        "epochs": 30,
        "seed": 42
    })"));
    GGYM_CHECK(cont.get("ok").as_bool());
    GGYM_CHECK(cont.get("solvers").arr_val.size() == 6);
    GGYM_CHECK(!cont.get("solvers").arr_val[0].get("frames").arr_val.empty());

    const auto nsga = gene_gym::web_json::parse(gene_gym::web::solve_nsga2(R"({
        "problem": "zdt3",
        "dim": 6,
        "population_size": 30,
        "epochs": 25,
        "seed": 42
    })"));
    GGYM_CHECK(nsga.get("ok").as_bool());
    GGYM_CHECK(nsga.get("front_size").as_int() > 0);
    GGYM_CHECK(!nsga.get("reference").arr_val.empty());
    GGYM_CHECK(!nsga.get("frames").arr_val.empty());

    const auto mb = gene_gym::web_json::parse(gene_gym::web::solve_min_ball(R"({
        "points": [[20,20],[80,20],[50,80]],
        "epochs": 40,
        "seed": 42
    })"));
    GGYM_CHECK(mb.get("ok").as_bool());
    GGYM_CHECK(mb.get("solvers").arr_val.size() == 2);
    GGYM_CHECK(mb.get("solvers").arr_val[0].get("radius").as_double() > 30.0);

    for (const char *req_svg : {
             R"({"kind":"tsp","cities":[[0,0],[10,0],[10,10],[0,10]],"tour":[0,1,2,3]})",
             R"({"kind":"convergence","series":[{"label":"A","values":[10.0,1.0,0.1]}],"log_y":true})",
             R"({"kind":"pareto","points":[[0.1,0.9],[0.9,0.1]],"reference":[[0,1],[1,0]]})",
             R"({"kind":"min_ball","points":[[0,0],[4,0]],"center":[2,0],"radius":2.0})",
         }) {
        const auto s = gene_gym::web_json::parse(gene_gym::web::export_svg(req_svg));
        GGYM_CHECK(s.get("ok").as_bool());
        GGYM_CHECK(s.get("svg").as_string().find("<svg ") != std::string::npos);
    }
}

} // namespace

int main() {
    test_mini_json_roundtrip();
    test_grid_api_and_svg();
    test_tsp_api_and_replay();
    test_continuous_nsga2_minball_apis();
    std::cout << "test_playground_api passed!\n";
    return 0;
}
