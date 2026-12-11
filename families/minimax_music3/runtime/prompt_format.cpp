/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/minimax_music3/runtime/prompt_format.h"

#include <algorithm>
#include <cctype>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc::minimax_music3 {
namespace {

constexpr const char* kImStart = "<|im_start|>";
constexpr const char* kImEnd = "<|im_end|>";
constexpr const char* kCaptionStart = "<|caption_start|>";
constexpr const char* kCaptionEnd = "<|caption_end|>";
constexpr const char* kLyricsStart = "<|lyrics_start|>";
constexpr const char* kLyricsEnd = "<|lyrics_end|>";
constexpr const char* kAudioStart = "<|audio_start|>";

constexpr std::string_view ascii_space = " \t\r\n\v\f";
constexpr std::string_view horizontal = " \t";

std::string_view trim(std::string_view value, std::string_view characters) {
    const auto start = value.find_first_not_of(characters);
    if (start == value.npos)
        return {};
    return value.substr(start, value.find_last_not_of(characters) - start + 1);
}

template <class Transform>
std::string map_lines(std::string_view input, Transform transform) {
    std::string output;
    for (;;) {
        const auto newline = input.find('\n');
        transform(input.substr(0, newline), output);
        if (newline == input.npos)
            return output;
        output += '\n';
        input.remove_prefix(newline + 1);
    }
}

std::string replace_all(std::string_view text, std::string_view from, std::string_view to) {
    std::string result;
    for (auto stop = text.find(from); stop != text.npos; stop = text.find(from)) {
        result.append(text.substr(0, stop));
        result.append(to);
        text.remove_prefix(stop + from.size());
    }
    result.append(text);
    return result;
}

std::string rewrite_caption_tags(std::string_view caption) {
    std::string result;
    std::size_t pending = 0;
    for (auto open = caption.find("<|"); open != caption.npos;
         open = caption.find("<|", open + 2)) {
        const auto close = caption.find('|', open + 2);
        if (close == caption.npos)
            break;
        if (close + 1 == caption.size() || caption[close + 1] != '>')
            continue;
        result.append(caption.substr(pending, open - pending));
        const auto inner = trim(caption.substr(open + 2, close - open - 2), horizontal);
        const auto separator = inner.find_first_of(horizontal);
        result.append(inner.substr(0, separator));
        if (separator != inner.npos) {
            result += " is ";
            result.append(inner.substr(inner.find_first_not_of(horizontal, separator)));
        }
        pending = close + 2;
        open = close;
    }
    result.append(caption.substr(pending));
    return result;
}

std::string_view strip_list_prefixes(std::string_view line) {
    auto first = line.find_first_not_of(ascii_space);
    if (first <= 3 && line[first] == '#') {
        const auto after = line.find_first_not_of('#', first);
        if (after != line.npos && after - first <= 6 &&
            ascii_space.find(line[after]) != line.npos) {
            const auto content = line.find_first_not_of(ascii_space, after);
            line = content == line.npos ? std::string_view{} : line.substr(content);
        }
    }
    first = line.find_first_not_of(ascii_space);
    if (first != line.npos && std::string_view("*+-").find(line[first]) != line.npos &&
        first + 1 < line.size() && ascii_space.find(line[first + 1]) != line.npos) {
        const auto content = line.find_first_not_of(ascii_space, first + 1);
        line = content == line.npos ? std::string_view{} : line.substr(content);
    }
    return line;
}

// In each markdown substitution, a nonempty span between star runs consumes
// two stars on each side. A middle run can serve both neighbors. Apply identical
// passes together until at least one of the participating runs changes eligibility.
std::string strip_bold(std::string line) {
    struct StarRun {
        std::size_t start, count, used;
    };
    while (line.find("**") != line.npos) {
        std::vector<StarRun> runs;
        for (auto start = line.find('*'); start != line.npos;) {
            auto end = line.find_first_not_of('*', start);
            if (end == line.npos)
                end = line.size();
            runs.push_back({start, end - start, 0});
            start = line.find('*', end);
        }
        for (std::size_t i = 1; i < runs.size(); ++i) {
            auto& left = runs[i - 1];
            auto& right = runs[i];
            if (left.count - left.used >= 2 && right.count >= 2) {
                left.used += 2;
                right.used += 2;
            }
        }
        auto rounds = std::string::npos;
        for (const auto& run : runs)
            if (run.used)
                rounds = std::min(rounds, run.count / run.used);
        if (rounds == std::string::npos)
            break;
        std::string next;
        std::size_t copied = 0;
        for (const auto& run : runs) {
            next.append(line, copied, run.start - copied);
            next.append(run.count - rounds * run.used, '*');
            copied = run.start + run.count;
        }
        next.append(line, copied);
        line = std::move(next);
    }
    return line;
}

// The reference italic replacement also consumes the neighboring non-star byte.
std::string strip_italic(std::string_view line) {
    std::string result;
    std::size_t copied = 0;
    auto search = std::size_t{0};
    while (search < line.size()) {
        const auto open = line.find('*', search);
        if (open == line.npos)
            break;
        search = open + 1;
        if (open > 0 && (open == copied || line[open - 1] == '*'))
            continue;
        const auto close = line.find('*', open + 1);
        if (close == line.npos)
            break;
        if (close == open + 1)
            continue;
        auto end = close + 1;
        if (end < line.size() && line[end] == '*')
            continue;
        result.append(line.substr(copied, open - copied));
        result.append(line.substr(open + 1, close - open - 1));
        if (end < line.size())
            result += line[end++];
        search = copied = end;
    }
    result.append(line.substr(copied));
    return result;
}

void clean_caption_line(std::string_view input, std::string& output) {
    const auto line = strip_italic(strip_bold(std::string(strip_list_prefixes(input))));
    const auto last = line.find_last_not_of(" \t\r");
    if (last == line.npos)
        return;
    const auto retained = std::string_view(line).substr(0, last + 1);
    const auto marks = trim(retained, ascii_space);
    if (marks.size() < 3 || marks.find_first_not_of("-*_") != marks.npos)
        output.append(retained);
}

void keep_leading_tags(std::string_view line, std::string& output) {
    auto pos = line.find_first_not_of(horizontal);
    const auto first = pos;
    std::size_t last = 0;
    while (pos < line.size() && line[pos] == '[') {
        const auto close = line.find(']', pos + 1);
        if (close == line.npos || close == pos + 1)
            break;
        last = close + 1;
        pos = line.find_first_not_of(horizontal, last);
    }
    output.append(last ? line.substr(first, last - first) : line);
}
} // namespace

std::string clean_caption(const std::string& caption) {
    auto text = map_lines(rewrite_caption_tags(caption), clean_caption_line);
    text = replace_all(text, "\xe2\x80\xa2 ", "");
    text = replace_all(text, "    ", "");
    text.erase(std::unique(text.begin(), text.end(),
                           [](char a, char b) { return a == '\n' && b == '\n'; }),
               text.end());
    return text;
}

std::string normalize_lyrics(const std::string& lyrics) {
    auto text = map_lines(lyrics, keep_leading_tags);
    text = replace_all(text, "] ", "]\n");
    text = replace_all(text, " [", "\n[");
    text = replace_all(text, " ^ ", "\n");
    for (auto open = text.find('['); open != text.npos; open = text.find('[', open + 1)) {
        const auto close = text.find(']', open + 1);
        if (close == text.npos)
            break;
        std::transform(text.begin() + open + 1, text.begin() + close, text.begin() + open + 1,
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        open = close;
    }
    return "[start]\n" + text;
}

std::string assemble_prompt(const std::string& caption, const std::string& lyrics) {
    return std::string(kImStart) + kCaptionStart + clean_caption(caption) + kCaptionEnd +
           kLyricsStart + normalize_lyrics(lyrics) + kLyricsEnd + kImEnd + kAudioStart;
}

} // namespace trtmc::minimax_music3
