// SPDX-License-Identifier: GPL-3.0-or-later
// ReXGlue (2026-12-01): lsfg_rex.h for LSFG 3.1's quality set (this folder,
// built with -Dlsfg=lsfg_quality).

#include "../lsfg/lsfg_rex.h"

#include "lossless_dll.h"
#include "lsfg_backend.h"
#include "lsfg_dispatch.h"

#define LSFG_REX_CREATE CreateQuality
#define LSFG_REX_SET_NAME "quality"
#include "../lsfg/lsfg_rex_impl.inc"
