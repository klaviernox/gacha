#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gacha::web_json {

enum class Type { Null, Bool, Number, String, Array, Object };

struct Value {
    using Array = std::vector<Value>;
    using Object = std::map<std::string, Value>;

    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    Array arr_val;
    Object obj_val;

    Value() = default;
    Value(std::nullptr_t) : type(Type::Null) {}
    Value(bool b) : type(Type::Bool), bool_val(b) {}
    Value(int n) : type(Type::Number), num_val(static_cast<double>(n)) {}
    Value(std::size_t n) : type(Type::Number), num_val(static_cast<double>(n)) {}
    Value(double n) : type(Type::Number), num_val(n) {}
    Value(const char *s) : type(Type::String), str_val(s ? s : "") {}
    Value(std::string s) : type(Type::String), str_val(std::move(s)) {}
    Value(Array a) : type(Type::Array), arr_val(std::move(a)) {}
    Value(Object o) : type(Type::Object), obj_val(std::move(o)) {}

    static Value array() { return Value(Array{}); }
    static Value object() { return Value(Object{}); }

    bool is_null() const noexcept { return type == Type::Null; }
    bool is_bool() const noexcept { return type == Type::Bool; }
    bool is_number() const noexcept { return type == Type::Number; }
    bool is_string() const noexcept { return type == Type::String; }
    bool is_array() const noexcept { return type == Type::Array; }
    bool is_object() const noexcept { return type == Type::Object; }

    bool as_bool(bool fallback = false) const noexcept {
        return type == Type::Bool ? bool_val : fallback;
    }

    double as_double(double fallback = 0.0) const noexcept {
        return type == Type::Number ? num_val : fallback;
    }

    int as_int(int fallback = 0) const noexcept {
        if (type != Type::Number || !std::isfinite(num_val)) {
            return fallback;
        }
        const double rounded = std::round(num_val);
        const double lo = static_cast<double>(std::numeric_limits<int>::lowest());
        const double hi = static_cast<double>(std::numeric_limits<int>::max());
        if (rounded < lo || rounded > hi) {
            return fallback;
        }
        return static_cast<int>(rounded);
    }

    std::uint32_t as_u32(std::uint32_t fallback = 42u) const noexcept {
        if (type != Type::Number || !std::isfinite(num_val) || num_val < 0.0 ||
            num_val > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
            return fallback;
        }
        return static_cast<std::uint32_t>(num_val);
    }

    const std::string &as_string() const {
        static const std::string empty;
        return type == Type::String ? str_val : empty;
    }

    bool has(const std::string &key) const {
        return type == Type::Object && obj_val.find(key) != obj_val.end();
    }

    const Value &get(const std::string &key) const {
        static const Value kNull;
        if (type != Type::Object) {
            return kNull;
        }
        auto it = obj_val.find(key);
        return it == obj_val.end() ? kNull : it->second;
    }

    Value &operator[](const std::string &key) {
        if (type != Type::Object) {
            type = Type::Object;
            obj_val.clear();
        }
        return obj_val[key];
    }

    void push_back(Value v) {
        if (type != Type::Array) {
            type = Type::Array;
            arr_val.clear();
        }
        arr_val.push_back(std::move(v));
    }
};

namespace detail {

inline void append_escaped(std::ostringstream &oss, const std::string &s) {
    oss << '"';
    for (unsigned char c : s) {
        switch (c) {
        case '"': oss << "\\\""; break;
        case '\\': oss << "\\\\"; break;
        case '\b': oss << "\\b"; break;
        case '\f': oss << "\\f"; break;
        case '\n': oss << "\\n"; break;
        case '\r': oss << "\\r"; break;
        case '\t': oss << "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                oss << buf;
            } else {
                oss << static_cast<char>(c);
            }
            break;
        }
    }
    oss << '"';
}

inline void dump_impl(std::ostringstream &oss, const Value &v) {
    switch (v.type) {
    case Type::Null:
        oss << "null";
        break;
    case Type::Bool:
        oss << (v.bool_val ? "true" : "false");
        break;
    case Type::Number:
        if (!std::isfinite(v.num_val)) {
            oss << "null";
        } else {
            oss << std::setprecision(10) << v.num_val;
        }
        break;
    case Type::String:
        append_escaped(oss, v.str_val);
        break;
    case Type::Array:
        oss << '[';
        for (std::size_t i = 0; i < v.arr_val.size(); ++i) {
            if (i > 0) {
                oss << ',';
            }
            dump_impl(oss, v.arr_val[i]);
        }
        oss << ']';
        break;
    case Type::Object:
        oss << '{';
        bool first = true;
        for (const auto &kv : v.obj_val) {
            if (!first) {
                oss << ',';
            }
            first = false;
            append_escaped(oss, kv.first);
            oss << ':';
            dump_impl(oss, kv.second);
        }
        oss << '}';
        break;
    }
}

class Parser {
  public:
    explicit Parser(const std::string &src) : s_(src) {}

    Value parse_root() {
        skip_ws();
        Value out = parse_value();
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::invalid_argument("Unexpected trailing characters in JSON input");
        }
        return out;
    }

  private:
    const std::string &s_;
    std::size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) {
            throw std::invalid_argument("Unexpected end of JSON input");
        }
        return s_[pos_];
    }

    char take() {
        char c = peek();
        ++pos_;
        return c;
    }

    static constexpr int kMaxDepth = 128;

    Value parse_value(int depth = 0) {
        if (depth > kMaxDepth) {
            throw std::invalid_argument("JSON nesting depth limit exceeded");
        }
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') return Value(parse_string());
        if (c == 't') {
            expect("true");
            return Value(true);
        }
        if (c == 'f') {
            expect("false");
            return Value(false);
        }
        if (c == 'n') {
            expect("null");
            return Value(nullptr);
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return Value(parse_number());
        }
        throw std::invalid_argument("Invalid JSON token");
    }

    void expect(const char *lit) {
        for (const char *p = lit; *p != '\0'; ++p) {
            if (take() != *p) {
                throw std::invalid_argument("Invalid JSON literal");
            }
        }
    }

    std::string parse_string() {
        if (take() != '"') {
            throw std::invalid_argument("Expected string opening quote");
        }
        std::string out;
        while (true) {
            char c = take();
            if (c == '"') {
                break;
            }
            if (c == '\\') {
                char esc = take();
                switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    auto parse_hex4 = [&]() -> unsigned int {
                        if (pos_ + 4 > s_.size()) {
                            throw std::invalid_argument("Invalid unicode escape in JSON");
                        }
                        unsigned int code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = take();
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned int>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned int>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned int>(h - 'A' + 10);
                            else throw std::invalid_argument("Invalid hex in JSON unicode escape");
                        }
                        return code;
                    };
                    unsigned int cp = parse_hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                            throw std::invalid_argument("Unpaired high surrogate in JSON string");
                        }
                        pos_ += 2;
                        const unsigned int low = parse_hex4();
                        if (low < 0xDC00 || low > 0xDFFF) {
                            throw std::invalid_argument("Invalid low surrogate in JSON string");
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        throw std::invalid_argument("Unpaired low surrogate in JSON string");
                    }
                    if (cp < 0x80) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else if (cp < 0x10000) {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default:
                    throw std::invalid_argument("Unknown escape sequence in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

    double parse_number() {
        const std::size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        const std::string token = s_.substr(start, pos_ - start);
        std::size_t parsed = 0;
        double val = std::stod(token, &parsed);
        if (parsed != token.size()) {
            throw std::invalid_argument("Invalid number in JSON");
        }
        return val;
    }

    Value parse_array(int depth) {
        if (depth > kMaxDepth) {
            throw std::invalid_argument("JSON nesting depth limit exceeded");
        }
        take(); // '['
        Value arr = Value::array();
        skip_ws();
        if (peek() == ']') {
            take();
            return arr;
        }
        while (true) {
            arr.push_back(parse_value(depth));
            skip_ws();
            char c = take();
            if (c == ']') break;
            if (c != ',') throw std::invalid_argument("Expected ',' or ']' in JSON array");
        }
        return arr;
    }

    Value parse_object(int depth) {
        if (depth > kMaxDepth) {
            throw std::invalid_argument("JSON nesting depth limit exceeded");
        }
        take(); // '{'
        Value obj = Value::object();
        skip_ws();
        if (peek() == '}') {
            take();
            return obj;
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (take() != ':') {
                throw std::invalid_argument("Expected ':' in JSON object");
            }
            obj[key] = parse_value(depth);
            skip_ws();
            char c = take();
            if (c == '}') break;
            if (c != ',') throw std::invalid_argument("Expected ',' or '}' in JSON object");
        }
        return obj;
    }
};

} // namespace detail

inline Value parse(const std::string &src) {
    return detail::Parser(src).parse_root();
}

inline std::string dump(const Value &v) {
    std::ostringstream oss;
    detail::dump_impl(oss, v);
    return oss.str();
}

} // namespace gacha::web_json
