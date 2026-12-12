#include "playground_api.hpp"

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <string>

namespace {

gacha::web::ProgressFn make_progress_cb(emscripten::val cb) {
    if (cb.isUndefined() || cb.isNull()) {
        return {};
    }
    return [cb](const std::string &stage, double progress, double best_score) mutable {
        cb(stage, progress, best_score);
    };
}

std::string solve_grid_wasm(const std::string &req_json, emscripten::val cb) {
    return gacha::web::solve_grid(req_json, make_progress_cb(cb));
}

std::string solve_tsp_wasm(const std::string &req_json, emscripten::val cb) {
    return gacha::web::solve_tsp(req_json, make_progress_cb(cb));
}

std::string solve_continuous_wasm(const std::string &req_json, emscripten::val cb) {
    return gacha::web::solve_continuous(req_json, make_progress_cb(cb));
}

std::string solve_nsga2_wasm(const std::string &req_json, emscripten::val cb) {
    return gacha::web::solve_nsga2(req_json, make_progress_cb(cb));
}

std::string solve_min_ball_wasm(const std::string &req_json, emscripten::val cb) {
    return gacha::web::solve_min_ball(req_json, make_progress_cb(cb));
}

std::string export_svg_wasm(const std::string &req_json) {
    return gacha::web::export_svg(req_json);
}

} // namespace

EMSCRIPTEN_BINDINGS(gacha_playground) {
    emscripten::function("solveGrid", &solve_grid_wasm);
    emscripten::function("solveTsp", &solve_tsp_wasm);
    emscripten::function("solveContinuous", &solve_continuous_wasm);
    emscripten::function("solveNsga2", &solve_nsga2_wasm);
    emscripten::function("solveMinBall", &solve_min_ball_wasm);
    emscripten::function("exportSvg", &export_svg_wasm);
}
