// SPDX-License-Identifier: GPL-3.0-or-later
// ReXGlue (2026-12-01): lsfg_rex.h for the performance set (this folder).

#include "lsfg_rex.h"

#include "lossless_dll.h"
#include "lsfg_backend.h"
#include "lsfg_dispatch.h"

#define LSFG_REX_CREATE CreatePerformance
#define LSFG_REX_SET_NAME "performance"
#include "lsfg_rex_impl.inc"

namespace rex::ui::vulkan::lsfg_rex {

std::string FindLosslessDll(const std::string& folder) { return ::lsfg::FindLosslessDll(folder); }

}  // namespace rex::ui::vulkan::lsfg_rex
