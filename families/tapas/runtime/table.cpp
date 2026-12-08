/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/tapas/runtime/table.h"

#include "families/tapas/runtime/strict_json.h"
#include "families/tapas/runtime/unicode_alnum.h"
#include "families/tapas/runtime/utf8.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <nlohmann/json.hpp>
#include <optional>
#include <regex>
#include <stdexcept>

namespace trtmc::tapas {
namespace {

constexpr std::size_t kMaxTextBytes = 8192;
constexpr std::size_t kMaxTableBytes = 256 * 1024;

void read_table(std::string_view context, Limits limits, Features& features) {
    if (context.size() > kMaxTableBytes)
        throw std::invalid_argument("TAPAS table JSON exceeds the input byte limit");
    using Json = nlohmann::json;
    Json table;
    try {
        table = parse_json(context);
    } catch (const std::exception& error) {
        throw std::invalid_argument(error.what());
    }
    if (!table.is_object() || table.size() != 2 || !table.contains("columns") ||
        !table.contains("rows"))
        throw std::invalid_argument("TAPAS context must be a JSON object with columns and rows");

    const auto read_strings = [](const Json& values) {
        if (!values.is_array())
            throw std::invalid_argument("TAPAS rows and columns must be arrays");
        std::vector<std::string> result;
        for (const auto& value : values) {
            if (!value.is_string() || value.get_ref<const std::string&>().size() > kMaxTextBytes)
                throw std::invalid_argument("TAPAS table fields must be bounded strings");
            result.push_back(value.get<std::string>());
        }
        return result;
    };
    const auto& columns = table.at("columns");
    const auto& rows = table.at("rows");
    if (!columns.is_array() || columns.empty() ||
        columns.size() >= static_cast<std::size_t>(limits.num_columns) || !rows.is_array() ||
        rows.empty() || rows.size() >= static_cast<std::size_t>(limits.num_rows))
        throw std::invalid_argument("TAPAS table dimensions must fit the checkpoint");

    features.columns = read_strings(columns);
    for (const auto& row : rows) {
        if (!row.is_array() || row.size() != columns.size())
            throw std::invalid_argument("TAPAS table rows must all match the column count");
        features.rows.push_back(read_strings(row));
    }
}

std::string lower_ascii(std::string text) {
    for (auto& ch : text)
        if (ch >= 'A' && ch <= 'Z')
            ch = static_cast<char>(ch + ('a' - 'A'));
    return text;
}

bool is_empty_field(const std::string& text) {
    const auto start = text.find_first_not_of(" \t\r\n\f\v");
    if (start == std::string::npos)
        return true;
    const auto end = text.find_last_not_of(" \t\r\n\f\v");
    const auto stripped = lower_ascii(text.substr(start, end - start + 1));
    if (stripped == "n/a" || stripped == "nan")
        return true;
    return std::none_of(stripped.begin(), stripped.end(), [](unsigned char ch) {
        return ch >= 128 || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9');
    });
}

std::optional<double> parse_number(std::string value) {
    value.erase(std::remove(value.begin(), value.end(), ','), value.end());
    if (!value.empty() && value.front() == '+')
        value.erase(0, 1);
    double number = 0.0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, number, std::chars_format::fixed);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(number))
        return std::nullopt;
    return number;
}

bool unicode_space(char32_t codepoint) {
    return (codepoint >= 9 && codepoint <= 13) || (codepoint >= 0x1C && codepoint <= 0x20) ||
           codepoint == 0x85 || codepoint == 0xA0 || codepoint == 0x1680 ||
           (codepoint >= 0x2000 && codepoint <= 0x200A) || codepoint == 0x2028 ||
           codepoint == 0x2029 || codepoint == 0x202F || codepoint == 0x205F || codepoint == 0x3000;
}

std::vector<double> numbers(const std::string& text) {
    static const std::regex pattern(
        R"((?:(?:^|[[:space:]])([+-]))?([0-9]+(?:,[0-9]{3})*(?:\.[0-9]*)?|\.[0-9]+))");
    constexpr std::array<std::string_view, 13> cardinals{"zero", "one",    "two",   "three", "four",
                                                         "five", "six",    "seven", "eight", "nine",
                                                         "ten",  "eleven", "twelve"};
    constexpr std::array<std::string_view, 13> ordinals{
        "",        "first",  "second", "third", "fourth",   "fifth",  "sixth",
        "seventh", "eighth", "ninth",  "tenth", "eleventh", "twelfth"};
    auto normalized = lower_ascii(text);
    for (std::size_t pos = 0; pos < normalized.size();) {
        const auto start = pos;
        if (unicode_space(utf8_to_char32(normalized, pos)))
            normalized.replace(start, pos - start, pos - start, ' ');
    }
    std::vector<std::pair<std::size_t, double>> annotations;
    for (std::sregex_iterator it(normalized.begin(), normalized.end(), pattern), last; it != last;
         ++it)
        if (const auto number = parse_number((*it)[1].str() + (*it)[2].str()))
            annotations.emplace_back(static_cast<std::size_t>(it->position(2)), *number);
    for (std::size_t pos = 0; pos < normalized.size();) {
        const auto begin = pos;
        if (!is_alphanumeric(utf8_to_char32(normalized, pos)))
            continue;
        auto end = pos;
        while (pos < normalized.size() && is_alphanumeric(utf8_to_char32(normalized, pos)))
            end = pos;
        const auto token = std::string_view(normalized).substr(begin, end - begin);
        for (std::size_t i = 0; i < cardinals.size(); ++i)
            if (token == cardinals[i] || token == ordinals[i])
                annotations.emplace_back(begin, static_cast<double>(i));
    }
    std::stable_sort(annotations.begin(), annotations.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<double> result;
    for (const auto& annotation : annotations)
        result.push_back(annotation.second);
    return result;
}

struct NumericFeatures {
    std::int32_t rank = 0;
    std::int32_t inverse_rank = 0;
    std::int32_t relations = 0;
};

std::vector<NumericFeatures> numeric_features(const Features& features,
                                              const std::string& question) {
    const auto rows = features.rows.size();
    const auto columns = features.columns.size();
    const auto query_values = numbers(question);
    std::vector<NumericFeatures> result(rows * columns);
    for (std::size_t col = 0; col < columns; ++col) {
        std::vector<std::optional<double>> cell_values(rows);
        std::vector<double> values;
        for (std::size_t row = 0; row < rows; ++row) {
            const auto found = numbers(features.rows[row][col]);
            if (!found.empty()) {
                cell_values[row] = found.front();
                values.push_back(found.front());
            }
        }
        if (values.size() * 10 < rows * 7)
            continue;
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
        for (std::size_t row = 0; row < rows; ++row) {
            if (!cell_values[row])
                continue;
            const auto value = *cell_values[row];
            const auto position = std::lower_bound(values.begin(), values.end(), value);
            auto& cell = result[row * columns + col];
            cell.rank = static_cast<std::int32_t>(position - values.begin() + 1);
            cell.inverse_rank = static_cast<std::int32_t>(values.end() - position);
            for (double query : query_values)
                cell.relations |= (query == value ? 1 : (query < value ? 2 : 4));
        }
    }
    return result;
}

struct Average {
    double sum = 0.0;
    std::size_t count = 0;

    void add(double value) {
        sum += value;
        ++count;
    }

    double value() const { return sum / static_cast<double>(count); }
};

bool selected_cell(const Average& cell) {
    if (!cell.count)
        return false;
    const auto score = static_cast<float>(cell.value());
    // The reference thresholds the FP32 sigmoid. Tiny positive scores can
    // round to exactly 0.5, and negative scores need no exponential.
    return score > 0.0F && 1.0F / (1.0F + std::exp(-score)) > 0.5F;
}

} // namespace

Features prepare(std::string_view question, std::string_view context, Limits limits,
                 SpecialTokens specials, const Encode& encode) {
    if (question.empty() || question.size() > kMaxTextBytes)
        throw std::invalid_argument("TAPAS question must be a bounded non-empty string");
    Features out;
    read_table(context, limits, out);
    const auto capacity = static_cast<std::size_t>(limits.sequence_length);
    const auto append = [&](std::int32_t id, std::int32_t position,
                            const std::array<std::int32_t, 7>& type) {
        if (out.input_ids.size() == capacity)
            throw std::invalid_argument("TAPAS question and table exceed the token budget");
        if (id < 0 || id >= limits.vocab_size)
            throw std::invalid_argument("TAPAS token id is outside the checkpoint vocabulary");
        out.input_ids.push_back(id);
        out.position_ids.push_back(position);
        for (std::size_t i = 0; i < out.types.size(); ++i)
            out.types[i].push_back(type[i]);
    };
    const std::string prompt(question);
    append(specials.cls, 0, {});
    const auto question_tokens =
        is_empty_field(prompt) ? std::vector<std::int32_t>{specials.empty} : encode(prompt);
    if (question_tokens.empty())
        throw std::invalid_argument("TAPAS question has no tokens");
    for (auto id : question_tokens)
        append(id, static_cast<std::int32_t>(out.input_ids.size()), {});
    append(specials.sep, static_cast<std::int32_t>(out.input_ids.size()), {});

    const auto append_cell = [&](const std::string& text, std::size_t row, std::size_t col,
                                 NumericFeatures numeric) {
        auto tokens =
            is_empty_field(text) ? std::vector<std::int32_t>{specials.empty} : encode(text);
        if (tokens.empty())
            tokens.push_back(specials.empty);
        const std::array<std::int32_t, 7> type{1,
                                               static_cast<std::int32_t>(col + 1),
                                               static_cast<std::int32_t>(row),
                                               0,
                                               numeric.rank,
                                               numeric.inverse_rank,
                                               numeric.relations};
        for (std::size_t position = 0; position < tokens.size(); ++position)
            append(tokens[position], static_cast<std::int32_t>(position), type);
    };
    const auto annotations = numeric_features(out, prompt);
    for (std::size_t col = 0; col < out.columns.size(); ++col)
        append_cell(out.columns[col], 0, col, {});
    for (std::size_t row = 0; row < out.rows.size(); ++row)
        for (std::size_t col = 0; col < out.columns.size(); ++col)
            append_cell(out.rows[row][col], row + 1, col,
                        annotations[row * out.columns.size() + col]);

    out.active = out.input_ids.size();
    out.input_ids.resize(capacity, 0);
    out.position_ids.resize(capacity, 0);
    for (auto& values : out.types)
        values.resize(capacity, 0);
    out.attention_bias.resize(capacity, -1.0e9F);
    std::fill_n(out.attention_bias.begin(), out.active, 0.0F);
    return out;
}

std::string answer(const Features& features, const std::vector<float>& cell_scores,
                   const std::vector<float>& column_scores,
                   const std::array<float, 4>& aggregation) {
    const auto columns = features.columns.size();
    const auto rows = features.rows.size();
    if (cell_scores.size() < features.active || column_scores.size() < features.active ||
        features.types[1].size() < features.active || features.types[2].size() < features.active)
        throw std::runtime_error("TAPAS engine returned too few scores");
    const auto finite = [](float value) { return std::isfinite(value); };
    if (!std::all_of(cell_scores.begin(), cell_scores.end(), finite) ||
        !std::all_of(column_scores.begin(), column_scores.end(), finite) ||
        !std::all_of(aggregation.begin(), aggregation.end(), finite))
        throw std::runtime_error("TAPAS engine returned a non-finite score");

    std::vector<Average> cell_sums((rows + 1) * columns);
    std::vector<Average> column_cell_sums((rows + 1) * columns);
    for (std::size_t token = 0; token < features.active; ++token) {
        const auto column = static_cast<std::size_t>(features.types[1][token]);
        const auto row = static_cast<std::size_t>(features.types[2][token]);
        if (column == 0)
            continue;
        const auto cell = row * columns + column - 1;
        cell_sums[cell].add(cell_scores[token]);
        column_cell_sums[cell].add(column_scores[token]);
    }

    std::vector<Average> column_means(columns);
    for (std::size_t i = 0; i < column_cell_sums.size(); ++i)
        if (column_cell_sums[i].count)
            column_means[i % columns].add(column_cell_sums[i].value());
    const auto selected =
        std::max_element(column_means.begin(), column_means.end(),
                         [](const Average& a, const Average& b) { return a.value() < b.value(); });
    const auto col = static_cast<std::size_t>(selected - column_means.begin());
    const auto op = std::max_element(aggregation.begin(), aggregation.end()) - aggregation.begin();
    constexpr std::array<std::string_view, 4> prefixes{"", "SUM > ", "AVERAGE > ", "COUNT > "};
    std::string result(prefixes[op]);
    bool first = true;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto& cell = cell_sums[(row + 1) * columns + col];
        if (selected_cell(cell)) {
            if (!first)
                result += ", ";
            result += features.rows[row][col];
            first = false;
        }
    }
    return result;
}

} // namespace trtmc::tapas
