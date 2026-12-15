/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/d1/runtime/prompt.h"

#include "families/d1/runtime/unicode_tables.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace trtmc::d1 {
namespace {

constexpr const char* kBos = "<|startoftext|>";
constexpr const char* kImStart = "<|im_start|>";
constexpr const char* kImEnd = "<|im_end|>";

// Refuses what the DOM would silently change: a repeated key (the last would win) and an integer
// beyond 64 bits (it would become a float and print differently from the reference).
class RecordChecker final : public nlohmann::json_sax<Json> {
  public:
    explicit RecordChecker(std::size_t max_object_keys) : max_object_keys_(max_object_keys) {}
    std::string error;

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t& text) override {
        if (text.find_first_of(".eE") == string_t::npos)
            return fail("integer outside the 64-bit range");
        return true;
    }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return fail("binary values are not JSON"); }
    bool start_object(std::size_t) override {
        if (++depth_ > kMaxJsonDepth)
            return fail("JSON nesting exceeds " + std::to_string(kMaxJsonDepth) + " levels");
        keys_.emplace_back();
        return true;
    }
    bool key(string_t& name) override {
        if (max_object_keys_ > 0 && keys_.back().size() >= max_object_keys_)
            return fail("JSON object exceeds " + std::to_string(max_object_keys_) + " keys");
        if (!keys_.back().insert(name).second)
            return fail("duplicate key \"" + name + "\"");
        return true;
    }
    bool end_object() override {
        keys_.pop_back();
        --depth_;
        return true;
    }
    bool start_array(std::size_t) override {
        if (++depth_ > kMaxJsonDepth)
            return fail("JSON nesting exceeds " + std::to_string(kMaxJsonDepth) + " levels");
        return true;
    }
    bool end_array() override {
        --depth_;
        return true;
    }
    bool parse_error(std::size_t, const std::string&,
                     const nlohmann::detail::exception& e) override {
        return fail(e.what());
    }

  private:
    bool fail(std::string message) {
        if (error.empty())
            error = std::move(message);
        return false;
    }
    std::size_t max_object_keys_{0};
    int depth_{0};
    std::vector<std::unordered_set<std::string>> keys_;
};

std::string python_float(double value) {
    if (!std::isfinite(value))
        throw std::invalid_argument("non-finite number in a record");
    if (value == 0.0)
        return std::signbit(value) ? "-0.0" : "0.0";
    char buffer[64];
    const auto result =
        std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
    std::string text(buffer, result.ptr);
    std::string sign;
    if (text[0] == '-') {
        sign = "-";
        text.erase(0, 1);
    }
    const auto e = text.find('e');
    std::string digits;
    for (const char c : text.substr(0, e))
        if (c != '.')
            digits.push_back(c);
    const int point = std::stoi(text.substr(e + 1)) + 1; // value = 0.DIGITS x 10^point
    const int count = static_cast<int>(digits.size());
    if (point > -4 && point <= 16) {
        if (point <= 0)
            return sign + "0." + std::string(-point, '0') + digits;
        if (point >= count)
            return sign + digits + std::string(point - count, '0') + ".0";
        return sign + digits.substr(0, point) + "." + digits.substr(point);
    }
    std::string mantissa = digits.substr(0, 1);
    if (count > 1)
        mantissa += "." + digits.substr(1);
    const int exponent = point - 1;
    std::string magnitude = std::to_string(std::abs(exponent));
    if (magnitude.size() < 2)
        magnitude.insert(0, "0");
    return sign + mantissa + (exponent < 0 ? "e-" : "e+") + magnitude;
}

void append_bytes(std::string& out, std::string_view text, std::size_t max_bytes) {
    if (text.size() > max_bytes || out.size() > max_bytes - text.size())
        throw TokenBudgetExceeded("rendered state exceeds the " + std::to_string(max_bytes) +
                                  "-byte budget");
    out.append(text);
}

void append_char(std::string& out, char c, std::size_t max_bytes) {
    if (out.size() >= max_bytes)
        throw TokenBudgetExceeded("rendered state exceeds the " + std::to_string(max_bytes) +
                                  "-byte budget");
    out.push_back(c);
}

void append_spaces(std::string& out, std::size_t count, std::size_t max_bytes) {
    if (count > max_bytes || out.size() > max_bytes - count)
        throw TokenBudgetExceeded("rendered state exceeds the " + std::to_string(max_bytes) +
                                  "-byte budget");
    out.append(count, ' ');
}

void python_string(const std::string& value, std::string& out, std::size_t max_bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    append_char(out, '"', max_bytes);
    for (const char c : value) {
        const auto byte = static_cast<unsigned char>(c);
        switch (c) {
        case '"':
            append_bytes(out, "\\\"", max_bytes);
            break;
        case '\\':
            append_bytes(out, "\\\\", max_bytes);
            break;
        case '\n':
            append_bytes(out, "\\n", max_bytes);
            break;
        case '\r':
            append_bytes(out, "\\r", max_bytes);
            break;
        case '\t':
            append_bytes(out, "\\t", max_bytes);
            break;
        case '\b':
            append_bytes(out, "\\b", max_bytes);
            break;
        case '\f':
            append_bytes(out, "\\f", max_bytes);
            break;
        default:
            if (byte < 0x20) {
                const char escaped[6] = {'\\', 'u', '0', '0', kHex[byte >> 4U], kHex[byte & 0xFU]};
                append_bytes(out, std::string_view(escaped, sizeof(escaped)), max_bytes);
            } else {
                append_char(out, c, max_bytes);
            }
        }
    }
    append_char(out, '"', max_bytes);
}

void check_state_value(const Json& value, int level) {
    if (level > kMaxJsonDepth)
        throw std::invalid_argument("JSON nesting exceeds " + std::to_string(kMaxJsonDepth) +
                                    " levels");
    switch (value.type()) {
    case Json::value_t::null:
    case Json::value_t::boolean:
    case Json::value_t::number_integer:
    case Json::value_t::number_unsigned:
    case Json::value_t::string:
        return;
    case Json::value_t::number_float:
        if (!std::isfinite(value.get<double>()))
            throw std::invalid_argument("non-finite number in a record");
        return;
    case Json::value_t::array:
    case Json::value_t::object:
        for (auto it = value.begin(); it != value.end(); ++it)
            check_state_value(*it, level + 1);
        return;
    default:
        throw std::invalid_argument("unsupported JSON value in a record");
    }
}

void python_json(const Json& value, int level, std::string& out, std::size_t max_bytes) {
    if (level > kMaxJsonDepth)
        throw std::invalid_argument("JSON nesting exceeds " + std::to_string(kMaxJsonDepth) +
                                    " levels");
    switch (value.type()) {
    case Json::value_t::null:
        append_bytes(out, "null", max_bytes);
        return;
    case Json::value_t::boolean:
        append_bytes(out, value.get<bool>() ? "true" : "false", max_bytes);
        return;
    case Json::value_t::number_integer:
        append_bytes(out, std::to_string(value.get<std::int64_t>()), max_bytes);
        return;
    case Json::value_t::number_unsigned:
        append_bytes(out, std::to_string(value.get<std::uint64_t>()), max_bytes);
        return;
    case Json::value_t::number_float:
        append_bytes(out, python_float(value.get<double>()), max_bytes);
        return;
    case Json::value_t::string:
        python_string(value.get<std::string>(), out, max_bytes);
        return;
    case Json::value_t::array:
    case Json::value_t::object: {
        const bool object = value.is_object();
        if (value.empty()) {
            append_bytes(out, object ? "{}" : "[]", max_bytes);
            return;
        }
        append_bytes(out, object ? "{\n" : "[\n", max_bytes);
        bool first = true;
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (!first)
                append_bytes(out, ",\n", max_bytes);
            first = false;
            append_spaces(out, static_cast<std::size_t>(2) * (level + 1), max_bytes);
            if (object) {
                python_string(it.key(), out, max_bytes);
                append_bytes(out, ": ", max_bytes);
            }
            python_json(*it, level + 1, out, max_bytes);
        }
        append_char(out, '\n', max_bytes);
        append_spaces(out, static_cast<std::size_t>(2) * level, max_bytes);
        append_char(out, object ? '}' : ']', max_bytes);
        return;
    }
    default:
        throw std::invalid_argument("unsupported JSON value in a record");
    }
}

std::string utf8(const std::vector<char32_t>& values) {
    std::string out;
    for (const auto v : values) {
        if (v < 0x80) {
            out.push_back(static_cast<char>(v));
        } else if (v < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (v >> 6)));
            out.push_back(static_cast<char>(0x80 | (v & 0x3F)));
        } else if (v < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (v >> 12)));
            out.push_back(static_cast<char>(0x80 | ((v >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (v & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (v >> 18)));
            out.push_back(static_cast<char>(0x80 | ((v >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((v >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (v & 0x3F)));
        }
    }
    return out;
}

// Python's str.isspace(), which str.strip() removes.
bool python_space(char32_t v) {
    return (v >= 0x09 && v <= 0x0D) || (v >= 0x1C && v <= 0x20) || v == 0x85 || v == 0xA0 ||
           v == 0x1680 || (v >= 0x2000 && v <= 0x200A) || v == 0x2028 || v == 0x2029 ||
           v == 0x202F || v == 0x205F || v == 0x3000;
}

// Python's str.isalpha() for one character: the general categories L*.
bool python_alpha(char32_t v) {
    const auto& ranges = unicode_data::kLetters;
    const auto end =
        std::upper_bound(ranges.begin(), ranges.end(), v,
                         [](char32_t x, const unicode_data::Range& r) { return x < r.first; });
    return end != ranges.begin() && v <= std::prev(end)->last;
}

std::optional<std::string> single_letter_label(const std::string& text) {
    // Decode UTF-8 incrementally without allocating a codepoint vector for arbitrarily long labels.
    char32_t letter = 0;
    bool found = false;
    for (std::size_t i = 0; i < text.size();) {
        const auto byte = static_cast<unsigned char>(text[i]);
        const std::size_t size = byte < 0x80 ? 1 : byte < 0xE0 ? 2 : byte < 0xF0 ? 3 : 4;
        char32_t value = size == 1 ? byte : byte & (0x7FU >> size);
        for (std::size_t k = 1; k < size && i + k < text.size(); ++k)
            value = (value << 6U) | (static_cast<unsigned char>(text[i + k]) & 0x3FU);
        i += size;
        if (python_space(value))
            continue;
        if (found || !python_alpha(value))
            return std::nullopt;
        letter = value;
        found = true;
    }
    if (!found)
        return std::nullopt;
    return utf8({letter});
}

std::string two_digits(int value) {
    return value < 10 ? "0" + std::to_string(value) : std::to_string(value);
}

// Trained wire-format suffix strings required by the LiquidAI/d1-3B checkpoint.
constexpr std::string_view kChoiceReplyWire = "\n\nReply with the option code only.";
constexpr std::string_view kYesNoReplyWire = "\n\nReply with yes or no only.";
constexpr std::string_view kScoreReplyWirePrefix = "\n\nReply with a single digit 0-";
constexpr std::string_view kScoreReplyWireSuffix = " only.";

// Single-token option-code assignment matching the d1-3B checkpoint's wire protocol:
//   1) If every label is already a single-letter label, keep those stripped letters.
//   2) Otherwise prefer A..Z for <= 26 options or 00..99 for > 26 options.
//   3) If a preferred symbol does not map to an unused single token, scan the checkpoint's
//      ordered wire alphabet (A..Z, 00..99, a..z, #0..#199, AA..ZZ).
std::vector<std::pair<std::string, std::int32_t>> aliases(const Tokenizer& tokenizer,
                                                          const std::vector<std::string>& labels) {
    static const std::vector<std::string> kWireAlphabet = [] {
        std::vector<std::string> table;
        table.reserve(26 + 100 + 26 + 200 + 26 * 26);
        for (char c = 'A'; c <= 'Z'; ++c)
            table.emplace_back(1, c);
        for (int n = 0; n < 100; ++n)
            table.push_back(two_digits(n));
        for (char c = 'a'; c <= 'z'; ++c)
            table.emplace_back(1, c);
        for (int n = 0; n < 200; ++n)
            table.push_back("#" + std::to_string(n));
        for (char hi = 'A'; hi <= 'Z'; ++hi)
            for (char lo = 'A'; lo <= 'Z'; ++lo)
                table.push_back(std::string{hi, lo});
        return table;
    }();

    std::vector<std::string> preferred;
    preferred.reserve(labels.size());
    bool all_letters = !labels.empty();
    for (const auto& label : labels) {
        auto single = single_letter_label(label);
        if (!single) {
            all_letters = false;
            break;
        }
        preferred.push_back(std::move(*single));
    }
    if (!all_letters) {
        preferred.clear();
        for (std::size_t idx = 0; idx < labels.size(); ++idx)
            preferred.push_back(labels.size() <= 26 ? std::string(1, static_cast<char>('A' + idx))
                                                    : two_digits(static_cast<int>(idx)));
    }

    std::vector<std::pair<std::string, std::int32_t>> assigned;
    assigned.reserve(labels.size());
    std::unordered_set<std::int32_t> occupied;
    for (const auto& primary : preferred) {
        const auto primary_ids = tokenizer.encode(primary);
        if (primary_ids.size() == 1 && occupied.insert(primary_ids[0]).second) {
            assigned.emplace_back(primary, primary_ids[0]);
            continue;
        }
        bool allocated = false;
        for (const auto& candidate : kWireAlphabet) {
            const auto candidate_ids = tokenizer.encode(candidate);
            if (candidate_ids.size() == 1 && occupied.insert(candidate_ids[0]).second) {
                assigned.emplace_back(candidate, candidate_ids[0]);
                allocated = true;
                break;
            }
        }
        if (!allocated)
            throw std::invalid_argument("no single-token code left for " +
                                        std::to_string(labels.size()) + " options");
    }
    return assigned;
}

// The ids of the texts that encode to one token, each once, in order.
std::vector<std::int32_t> single_ids(const Tokenizer& tokenizer,
                                     const std::vector<std::string>& texts) {
    std::vector<std::int32_t> result;
    for (const auto& text : texts) {
        const auto ids = tokenizer.encode(text);
        if (ids.size() == 1 && std::find(result.begin(), result.end(), ids[0]) == result.end())
            result.push_back(ids[0]);
    }
    return result;
}

const Json& member(const Json& object, const char* name, const std::string& where) {
    const auto found = object.find(name);
    if (found == object.end())
        throw std::invalid_argument(where + " lacks \"" + name + "\"");
    return *found;
}

void only_keys(const Json& object, std::initializer_list<const char*> allowed,
               const std::string& where) {
    for (const auto& item : object.items()) {
        if (std::none_of(allowed.begin(), allowed.end(),
                         [&](const char* name) { return item.key() == name; }))
            throw std::invalid_argument(where + " has an unknown field \"" + item.key() + "\"");
    }
}

std::string text_value(const Json& value, const std::string& where) {
    if (!value.is_string())
        throw std::invalid_argument(where + " must be a string");
    return value.get<std::string>();
}

Question parse_question(const std::string& name, const Json& value) {
    const std::string where = "question \"" + name + "\"";
    if (!value.is_object())
        throw std::invalid_argument(where + " must be an object");
    only_keys(value, {"type", "instructions", "criteria"}, where);
    Question q;
    q.name = name;
    const auto type =
        value.contains("type") ? text_value(value["type"], where + " type") : std::string("choice");
    q.instructions = text_value(member(value, "instructions", where), where + " instructions");
    if (type == "noul") {
        q.kind = Kind::Noul;
        const auto found = value.find("criteria");
        if (found != value.end() && !found->is_null()) {
            if (!found->is_object())
                throw std::invalid_argument(where + " criteria must be an object");
            only_keys(*found, {"true", "false"}, where + " criteria");
            q.defined = !found->empty();
            for (const auto& [side, slot] :
                 {std::pair{"true", &q.yes}, std::pair{"false", &q.no}}) {
                const auto definition = found->find(side);
                if (definition != found->end() && !definition->is_null())
                    *slot = text_value(*definition, where + " criteria." + side);
            }
        }
        return q;
    }
    const auto& criteria = member(value, "criteria", where);
    if (type == "choice") {
        q.kind = Kind::Choice;
        if (!criteria.is_object() || criteria.empty())
            throw std::invalid_argument(where + " criteria must be a non-empty object");
        if (criteria.size() > static_cast<std::size_t>(kMaxOptions))
            throw std::invalid_argument(where + " has more than " + std::to_string(kMaxOptions) +
                                        " options");
        q.labels.reserve(criteria.size());
        q.descriptions.reserve(criteria.size());
        for (const auto& item : criteria.items()) {
            q.labels.push_back(item.key());
            if (item.value().is_null())
                q.descriptions.emplace_back();
            else
                q.descriptions.emplace_back(
                    text_value(item.value(), where + " option description"));
        }
    } else if (type == "score") {
        q.kind = Kind::Score;
        if (!criteria.is_array() || criteria.size() < 2 || criteria.size() > 10)
            throw std::invalid_argument(where + " criteria must list 2 to 10 levels");
        for (const auto& level : criteria)
            q.labels.push_back(text_value(level, where + " level"));
    } else {
        throw std::invalid_argument(where + " type must be noul, choice or score");
    }
    return q;
}

} // namespace

void check_json(std::string_view text, const char* what, std::size_t max_object_keys) {
    if (text.find('\0') != std::string_view::npos)
        throw std::invalid_argument(std::string("invalid ") + what + ": raw NUL byte");
    RecordChecker checker(max_object_keys);
    if (!Json::sax_parse(text.begin(), text.end(), &checker))
        throw std::invalid_argument(std::string("invalid ") + what + ": " + checker.error);
}

Record parse_record(std::string_view document) {
    if (document.size() > kMaxDocumentBytes)
        throw std::invalid_argument("decision record exceeds the " +
                                    std::to_string(kMaxDocumentBytes) + "-byte document limit");
    check_json(document);
    const auto root = Json::parse(document.begin(), document.end());
    if (!root.is_object())
        throw std::invalid_argument("a decision record must be a JSON object");
    if (root.contains("images"))
        throw std::invalid_argument(
            "pass decoded images in StructuredDecisionRequest::images; only "
            "the CLI reads the images field of a record file");
    const std::string where = "the record";
    only_keys(root, {"state", "questions"}, where);
    Record record;
    record.state = member(root, "state", where);
    const auto& questions = member(root, "questions", where);
    if (!questions.is_object() || questions.empty())
        throw std::invalid_argument("questions must be a non-empty object");
    if (questions.size() > static_cast<std::size_t>(kMaxQuestions))
        throw std::invalid_argument("a record holds at most " + std::to_string(kMaxQuestions) +
                                    " questions");
    for (const auto& item : questions.items())
        record.questions.push_back(parse_question(item.key(), item.value()));
    // The rendering must not fail later on an unrepresentable state value.
    check_state_value(record.state, 0);
    return record;
}

std::string python_json(const Json& value, std::size_t max_bytes) {
    std::string out;
    python_json(value, 0, out, max_bytes);
    return out;
}

std::string prefix_text(const Json& state, const std::string& images, std::size_t max_bytes) {
    std::string text = std::string(kBos) + kImStart + "user\n" + images;
    if (state.is_null())
        return text;
    if (state.is_string()) {
        const auto& raw = state.get_ref<const std::string&>();
        if (raw.size() > max_bytes)
            throw TokenBudgetExceeded("state text exceeds the " + std::to_string(max_bytes) +
                                      "-byte budget");
        text += raw;
    } else {
        text += python_json(state, max_bytes);
    }
    return text + "\n\n\nQUESTION:\n";
}

std::string suffix_text(const Tokenizer& tokenizer, const Question& q, std::size_t max_bytes) {
    std::string body;
    append_bytes(body, q.instructions, max_bytes);
    if (q.kind == Kind::Choice) {
        append_bytes(body, "\n\nOptions:\n", max_bytes);
        // Check the rendered option text budget before scanning labels for single-token aliases.
        std::size_t minimum = body.size();
        for (std::size_t i = 0; i < q.labels.size(); ++i) {
            const std::size_t text_len = (q.descriptions[i] && !q.descriptions[i]->empty())
                                             ? q.descriptions[i]->size()
                                             : q.labels[i].size();
            const std::size_t line_min = (i ? 1U : 0U) + 2U + text_len;
            if (line_min > max_bytes - minimum)
                throw TokenBudgetExceeded("rendered prompt exceeds the " +
                                          std::to_string(max_bytes) + "-byte budget");
            minimum += line_min;
        }
        const auto codes = aliases(tokenizer, q.labels);
        for (std::size_t i = 0; i < q.labels.size(); ++i) {
            if (i)
                append_char(body, '\n', max_bytes);
            append_bytes(body, codes[i].first, max_bytes);
            append_char(body, ' ', max_bytes);
            if (q.descriptions[i] && !q.descriptions[i]->empty()) {
                append_bytes(body, *q.descriptions[i], max_bytes);
            } else {
                const std::size_t start = body.size();
                append_bytes(body, q.labels[i], max_bytes);
                std::replace(body.begin() + static_cast<std::ptrdiff_t>(start), body.end(), '_',
                             ' ');
            }
        }
        append_bytes(body, kChoiceReplyWire, max_bytes);
    } else if (q.kind == Kind::Noul) {
        if (q.defined) {
            append_bytes(body, "\nYes: ", max_bytes);
            append_bytes(body, q.yes ? std::string_view(*q.yes) : std::string_view("None"),
                         max_bytes);
            append_bytes(body, "\nNo: ", max_bytes);
            append_bytes(body, q.no ? std::string_view(*q.no) : std::string_view("None"),
                         max_bytes);
        }
        append_bytes(body, kYesNoReplyWire, max_bytes);
    } else {
        append_bytes(body, "\n\n", max_bytes);
        for (std::size_t i = 0; i < q.labels.size(); ++i) {
            if (i)
                append_char(body, '\n', max_bytes);
            append_bytes(body, std::to_string(i), max_bytes);
            append_char(body, ' ', max_bytes);
            append_bytes(body, q.labels[i], max_bytes);
        }
        append_bytes(body, kScoreReplyWirePrefix, max_bytes);
        append_bytes(body, std::to_string(q.labels.size() - 1), max_bytes);
        append_bytes(body, kScoreReplyWireSuffix, max_bytes);
    }
    append_bytes(body, kImEnd, max_bytes);
    append_char(body, '\n', max_bytes);
    append_bytes(body, kImStart, max_bytes);
    append_bytes(body, "assistant\n", max_bytes);
    return body;
}

std::vector<std::vector<std::int32_t>> readout_groups(const Tokenizer& tokenizer,
                                                      const Question& q) {
    std::vector<std::vector<std::int32_t>> groups;
    if (q.kind == Kind::Noul) {
        groups.push_back(single_ids(tokenizer, {"yes", "Yes", "YES"}));
        groups.push_back(single_ids(tokenizer, {"no", "No", "NO"}));
    } else if (q.kind == Kind::Score) {
        for (std::size_t i = 0; i < q.labels.size(); ++i)
            groups.push_back(single_ids(tokenizer, {std::to_string(i)}));
    } else {
        for (const auto& [code, id] : aliases(tokenizer, q.labels)) {
            std::vector<std::int32_t> group{id};
            for (const auto extra : single_ids(tokenizer, {" " + code}))
                if (extra != id)
                    group.push_back(extra);
            groups.push_back(std::move(group));
        }
    }
    for (const auto& group : groups) {
        if (group.empty())
            throw std::invalid_argument("question \"" + q.name +
                                        "\" has an option without a single-token answer");
    }
    return groups;
}

std::vector<std::string> option_ids(const Question& q) {
    if (q.kind == Kind::Noul)
        return {"yes", "no"};
    if (q.kind == Kind::Choice)
        return q.labels;
    std::vector<std::string> ids;
    for (std::size_t i = 0; i < q.labels.size(); ++i)
        ids.push_back(std::to_string(i));
    return ids;
}

Json answer(const Question& q, const std::vector<double>& probabilities) {
    const auto ids = option_ids(q);
    if (probabilities.size() != ids.size())
        throw std::invalid_argument("option probabilities do not match the question");
    if (q.kind == Kind::Noul)
        return Json{{"type", "noul"}, {"noul", probabilities[0]}};
    const auto best = static_cast<std::size_t>(
        std::max_element(probabilities.begin(), probabilities.end()) - probabilities.begin());
    Json values = Json::object();
    for (std::size_t i = 0; i < ids.size(); ++i)
        values[ids[i]] = probabilities[i];
    if (q.kind == Kind::Choice)
        return Json{{"type", "choice"},
                    {"choice", ids[best]},
                    {"confidence", probabilities[best]},
                    {"probabilities", values}};
    double score = 0.0;
    Json legend = Json::object();
    for (std::size_t i = 0; i < ids.size(); ++i) {
        score += static_cast<double>(i) * probabilities[i];
        legend[ids[i]] = q.labels[i];
    }
    return Json{{"type", "score"},
                {"score", score},
                {"confidence", probabilities[best]},
                {"probabilities", values},
                {"legend", legend}};
}

} // namespace trtmc::d1
