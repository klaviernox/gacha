#pragma once

#include <cstdlib>
#include <iostream>
#include <stdexcept>

#define GACHA_CHECK(cond)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "Test failed: " #cond " at " << __FILE__ << ":" << __LINE__ << "\n";      \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define GACHA_EXPECT_INVALID(expr)                                                                  \
    do {                                                                                           \
        bool threw = false;                                                                        \
        try {                                                                                      \
            expr;                                                                                  \
        } catch (const std::invalid_argument &) {                                                  \
            threw = true;                                                                          \
        }                                                                                          \
        GACHA_CHECK(threw);                                                                         \
    } while (0)
