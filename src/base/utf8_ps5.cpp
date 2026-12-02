/**
 * @file        base/utf8_ps5.cpp
 * @brief       Shift-JIS (code page 932) conversion on the PS5, whose libc has no iconv.
 *
 * @copyright   Copyright (c) 2026 Tom Clay. All rights reserved.
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <rex/platform.h>

static_assert(REX_PLATFORM_PS5, "This file is PS5-only");

#include <algorithm>
#include <array>
#include <iterator>
#include <string>
#include <string_view>

#include <rex/string/text.h>

namespace rex::string {

namespace {

// CP932 <-> Unicode from Microsoft's table (cp932_table.inc, generated from Python's cp932 codec),
// sorted by the CP932 code.
struct Cp932Pair {
  u16 sjis;
  u16 unicode;
};
constexpr Cp932Pair kCp932[] = {
#include "base/cp932_table.inc"
};

void AppendUTF8(std::string& out, u32 cp) {
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

u32 NextUTF8(std::string_view s, size_t& i) {
  const u8 c = static_cast<u8>(s[i++]);
  if (c < 0x80) {
    return c;
  }
  const int extra = (c >= 0xF0) ? 3 : (c >= 0xE0) ? 2 : 1;
  u32 cp = c & (0x3Fu >> extra);
  for (int k = 0; k < extra && i < s.size(); ++k) {
    cp = (cp << 6) | (static_cast<u8>(s[i++]) & 0x3F);
  }
  return cp;
}

bool IsLeadByte(u8 c) {
  return (c >= 0x81 && c <= 0x9F) || (c >= 0xE0 && c <= 0xFC);
}

}  // namespace

std::string ShiftJISToUTF8(const std::string_view source) {
  std::string out;
  out.reserve(source.size() * 2);
  for (size_t i = 0; i < source.size(); ++i) {
    const u8 c = static_cast<u8>(source[i]);
    if (c < 0x80) {
      out.push_back(static_cast<char>(c));
    } else if (c >= 0xA1 && c <= 0xDF) {
      AppendUTF8(out, 0xFF61u + (c - 0xA1u));  // half-width katakana
    } else if (IsLeadByte(c) && i + 1 < source.size()) {
      const u16 code = static_cast<u16>(c << 8 | static_cast<u8>(source[++i]));
      const auto* end = std::end(kCp932);
      const auto* it = std::lower_bound(std::begin(kCp932), end, code,
                                        [](const Cp932Pair& p, u16 v) { return p.sjis < v; });
      AppendUTF8(out, (it != end && it->sjis == code) ? it->unicode : u32{'?'});
    } else {
      out.push_back('?');
    }
  }
  return out;
}

std::string UTF8ToShiftJIS(const std::string_view source) {
  // Unicode -> CP932, sorted by code point; the first CP932 code wins where a code point has
  // several (as iconv's CP932 does for the NEC and IBM duplicates).
  static const auto reverse = [] {
    std::array<Cp932Pair, std::size(kCp932)> r{};
    std::copy(std::begin(kCp932), std::end(kCp932), r.begin());
    std::stable_sort(r.begin(), r.end(), [](const Cp932Pair& a, const Cp932Pair& b) {
      return a.unicode < b.unicode;
    });
    return r;
  }();
  std::string out;
  out.reserve(source.size());
  for (size_t i = 0; i < source.size();) {
    const u32 cp = NextUTF8(source, i);
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp >= 0xFF61 && cp <= 0xFF9F) {
      out.push_back(static_cast<char>(0xA1 + (cp - 0xFF61)));
    } else {
      const auto it = std::lower_bound(reverse.begin(), reverse.end(), cp,
                                       [](const Cp932Pair& p, u32 v) { return p.unicode < v; });
      if (it != reverse.end() && it->unicode == cp) {
        out.push_back(static_cast<char>(it->sjis >> 8));
        out.push_back(static_cast<char>(it->sjis & 0xFF));
      } else {
        out.push_back('?');
      }
    }
  }
  return out;
}

}  // namespace rex::string
