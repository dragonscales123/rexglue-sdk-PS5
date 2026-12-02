#include <rex/platform.h>
#include <rex/platform/locale.h>

// Linux, and the PS5, which has no system locale to ask through libc: a title there gets the
// language from LANG or LANGUAGE (re:Blue's ps5-env.txt can set them), else the default.
static_assert(REX_PLATFORM_LINUX || REX_PLATFORM_PS5, "This file is Linux or PS5 only");

#include <string>

#include <rex/platform/process.h>

#include "base/platform/locale_parse.h"

namespace rex::platform {

std::vector<HostLocale> GetPreferredLocales() {
  const auto read = [](std::string_view name) {
    return GetEnvironmentValue(name).value_or(std::string{});
  };
  return detail::ParseLocaleEnvironment(read("LANGUAGE"), read("LC_ALL"), read("LC_MESSAGES"),
                                        read("LANG"));
}

}  // namespace rex::platform
