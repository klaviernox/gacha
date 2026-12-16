#include "mini_json.hpp"
#include "playground_api.hpp"
#include "test_common.hpp"

#include <string>

namespace {

void test_mini_json_roundtrip() {
    const auto parsed = gacha::web_json::parse(
        R"({"flag":true,"empty":null,"num":-3.5e1,"text":"hi \"wasm\"\n","arr":[1,2,3]})");
    GACHA_CHECK(parsed.is_object());
    GACHA_CHECK(parsed.get("flag").as_bool() == true);
    GACHA_CHECK(parsed.get("empty").is_null());
    GACHA_CHECK(parsed.get("num").as_double() == -35.0);
    GACHA_CHECK(parsed.get("text").as_string() == "hi \"wasm\"\n");
    GACHA_CHECK(parsed.get("arr").arr_val.size() == 3);

    const std::string dumped = gacha::web_json::dump(parsed);
    const auto reparsed = gacha::web_json::parse(dumped);
    GACHA_CHECK(reparsed.get("arr").arr_val[2].as_int() == 3);

    // Numeric range guards (prevent UB / WASM float-to-int trap)
    const auto big_nums = gacha::web_json::parse(R"({"u32_over":4294967296,"int_over":1e20})");
    GACHA_CHECK(big_nums.get("u32_over").as_u32(77u) == 77u);
    GACHA_CHECK(big_nums.get("int_over").as_int(-5) == -5);

    // UTF-16 surrogate pair decoding & unpaired surrogate rejection
    const auto emoji = gacha::web_json::parse(R"({"s":"\uD83D\uDE00"})");
    GACHA_CHECK(emoji.get("s").as_string() == "\xF0\x9F\x98\x80");
    GACHA_EXPECT_INVALID((void)gacha::web_json::parse(R"("\uD83D")"));
    GACHA_EXPECT_INVALID((void)gacha::web_json::parse(R"("\uDE00")"));

    // Nesting depth limit prevents stack overflow
    std::string deep_json(200, '[');
    deep_json.append(200, ']');
    GACHA_EXPECT_INVALID((void)gacha::web_json::parse(deep_json));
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
    const std::string raw = gacha::web::solve_grid(req, [&](const std::string &, double, double) {
        ++progress_calls;
    });
    const auto res = gacha::web_json::parse(raw);
    GACHA_CHECK(res.get("ok").as_bool());
    GACHA_CHECK(res.get("solvable").as_bool());
    GACHA_CHECK(!res.get("solutions").arr_val.empty());
    GACHA_CHECK(!res.get("comparisons").arr_val.empty());
    GACHA_CHECK(progress_calls >= 2);

    const std::string svg_raw = gacha::web::export_svg(R"({
        "kind": "grid",
        "rows": 5,
        "cols": 5,
        "grid": [".....",".##..","..H..",".##..","....."],
        "start": [0, 0],
        "goal": [4, 4],
        "keypoints": [[0, 4]],
        "paths": [{"label": "len=13", "color": "#2563eb", "cells": [[0,0],[0,1],[0,2],[0,3],[0,4]]}]
    })");
    const auto svg_res = gacha::web_json::parse(svg_raw);
    GACHA_CHECK(svg_res.get("ok").as_bool());
    GACHA_CHECK(svg_res.get("svg").as_string().find("<svg ") != std::string::npos);
}

void test_tsp_api_and_replay() {
    const std::string req = R"({
        "cities": [[10,10],[80,15],[85,80],[20,75],[50,45],[35,20]],
        "solvers": ["aco", "hlns", "ga", "sa", "tabu", "alns", "ils"],
        "population_size": 16,
        "epochs": 25,
        "seed": 42
    })";
    int progress_calls = 0;
    const std::string raw = gacha::web::solve_tsp(req, [&](const std::string &, double, double) {
        ++progress_calls;
    });
    const auto res = gacha::web_json::parse(raw);
    GACHA_CHECK(res.get("ok").as_bool());
    GACHA_CHECK(res.get("solvers").arr_val.size() == 7);
    GACHA_CHECK(progress_calls > 0);
    for (const auto &s : res.get("solvers").arr_val) {
        GACHA_CHECK(s.get("best_score").as_double() > 0.0);
        GACHA_CHECK(s.get("eval_count").as_int() > 0);
        GACHA_CHECK(s.get("best_tour").arr_val.size() == 6);
        GACHA_CHECK(!s.get("history").arr_val.empty());
        GACHA_CHECK(!s.get("frames").arr_val.empty());
    }

    const std::string bad_raw = gacha::web::solve_tsp(R"({"cities": [[0,0],[1,1]]})");
    const auto bad = gacha::web_json::parse(bad_raw);
    GACHA_CHECK(!bad.get("ok").as_bool());
    GACHA_CHECK(!bad.get("error").as_string().empty());
}

void test_continuous_nsga2_minball_apis() {
    const auto cont = gacha::web_json::parse(gacha::web::solve_continuous(R"({
        "func": "griewank",
        "dim": 2,
        "boundary": "clamp",
        "solvers": ["pso", "woa", "de_rand1", "de_best1", "cmaes", "lshade", "ga", "sa"],
        "population_size": 16,
        "epochs": 30,
        "seed": 42
    })"));
    GACHA_CHECK(cont.get("ok").as_bool());
    GACHA_CHECK(cont.get("solvers").arr_val.size() == 8);
    GACHA_CHECK(cont.get("solvers").arr_val[4].get("eval_count").as_int() > 0);
    GACHA_CHECK(!cont.get("solvers").arr_val[0].get("frames").arr_val.empty());

    const auto nsga = gacha::web_json::parse(gacha::web::solve_nsga2(R"({
        "solver": "nsga2",
        "problem": "zdt3",
        "dim": 6,
        "population_size": 30,
        "epochs": 25,
        "seed": 42
    })"));
    GACHA_CHECK(nsga.get("ok").as_bool());
    GACHA_CHECK(nsga.get("front_size").as_int() > 0);
    GACHA_CHECK(nsga.get("hv").as_double() > 0.0);
    GACHA_CHECK(!nsga.get("reference").arr_val.empty());
    GACHA_CHECK(!nsga.get("frames").arr_val.empty());

    const auto moead_dtlz = gacha::web_json::parse(gacha::web::solve_nsga2(R"({
        "solver": "moead",
        "problem": "dtlz2",
        "dim": 5,
        "population_size": 28,
        "epochs": 20,
        "seed": 7
    })"));
    GACHA_CHECK(moead_dtlz.get("ok").as_bool());
    GACHA_CHECK(moead_dtlz.get("front_size").as_int() > 0);
    GACHA_CHECK(moead_dtlz.get("hv").as_double() > 0.0);

    const auto nsga3_zdt1 = gacha::web_json::parse(gacha::web::solve_nsga2(R"({
        "solvers": ["nsga2", "moead", "nsga3"],
        "problem": "zdt1",
        "dim": 6,
        "population_size": 30,
        "epochs": 25,
        "seed": 11
    })"));
    GACHA_CHECK(nsga3_zdt1.get("ok").as_bool());
    GACHA_CHECK(nsga3_zdt1.get("solvers").arr_val.size() == 3);
    GACHA_CHECK(nsga3_zdt1.get("front_size").as_int() > 0);
    for (const auto &ms : nsga3_zdt1.get("solvers").arr_val) {
        GACHA_CHECK(ms.get("front_size").as_int() > 0);
        GACHA_CHECK(ms.get("hv").as_double() > 0.0);
        GACHA_CHECK(!ms.get("frames").arr_val.empty());
    }

    const auto mb = gacha::web_json::parse(gacha::web::solve_min_ball(R"({
        "points": [[20,20],[80,20],[50,80]],
        "epochs": 40,
        "seed": 42
    })"));
    GACHA_CHECK(mb.get("ok").as_bool());
    GACHA_CHECK(mb.get("solvers").arr_val.size() == 2);
    GACHA_CHECK(mb.get("solvers").arr_val[0].get("radius").as_double() > 30.0);

    for (const char *req_svg : {
             R"({"kind":"tsp","cities":[[0,0],[10,0],[10,10],[0,10]],"tour":[0,1,2,3]})",
             R"({"kind":"convergence","series":[{"label":"A","values":[10.0,1.0,0.1]}],"log_y":true})",
             R"({"kind":"pareto","points":[[0.1,0.9],[0.9,0.1]],"reference":[[0,1],[1,0]]})",
             R"({"kind":"min_ball","points":[[0,0],[4,0]],"center":[2,0],"radius":2.0})",
         }) {
        const auto s = gacha::web_json::parse(gacha::web::export_svg(req_svg));
        GACHA_CHECK(s.get("ok").as_bool());
        GACHA_CHECK(s.get("svg").as_string().find("<svg ") != std::string::npos);
    }

    // Malformed bounds / coordinates must return ok=false instead of OOB
    for (const char *bad_grid : {
             R"({"rows":3,"cols":3,"grid":["...","...","..."],"start":[-1,0],"goal":[2,2]})",
             R"({"rows":3,"cols":3,"grid":["...","...","..."],"start":[0,0],"goal":[3,2]})",
             R"({"rows":3,"cols":3,"grid":["...","...","..."],"start":[0,0],"goal":[2,2],"keypoints":[[0,5]]})",
         }) {
        const auto r = gacha::web_json::parse(gacha::web::solve_grid(bad_grid));
        GACHA_CHECK(!r.get("ok").as_bool());
    }

    for (const char *bad_svg : {
             R"({"kind":"grid","rows":2,"cols":2,"grid":[".."],"start":[0,0],"goal":[1,1]})",
             R"({"kind":"grid","rows":2,"cols":2,"grid":["..","."],"start":[0,0],"goal":[1,1]})",
             R"({"kind":"grid","rows":2,"cols":2,"grid":["..",".."],"start":[0],"goal":[1,1]})",
             R"({"kind":"grid","rows":2,"cols":2,"grid":["..",".."],"start":[0,0],"goal":[1,1],"keypoints":[[0]]})",
             R"({"kind":"grid","rows":2,"cols":2,"grid":["..",".."],"start":[0,0],"goal":[1,1],"paths":[{"cells":[[0]]}]})",
             R"({"kind":"tsp","cities":[[0]],"tour":[0]})",
             R"({"kind":"tsp","cities":[[0,0],[1,1]],"tour":[0,9]})",
             R"({"kind":"pareto","points":[[0.1]]})",
             R"({"kind":"min_ball","points":[[0,0]],"center":[1]})",
         }) {
        const auto r = gacha::web_json::parse(gacha::web::export_svg(bad_svg));
        GACHA_CHECK(!r.get("ok").as_bool());
    }

    // Export SVG must escape malicious color strings
    const auto xss_svg = gacha::web_json::parse(gacha::web::export_svg(
        R"({"kind":"convergence","series":[{"label":"A","color":"\"/><script>x</script>","values":[1.0,0.5]}]})"));
    GACHA_CHECK(xss_svg.get("ok").as_bool());
    GACHA_CHECK(xss_svg.get("svg").as_string().find("<script>") == std::string::npos);
    GACHA_CHECK(xss_svg.get("svg").as_string().find("&lt;script&gt;") != std::string::npos);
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
