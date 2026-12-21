/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#pragma once

#include <filesystem>
#include <string_view>

#include <rex/platform.h>
#include <rex/string.h>

namespace rex {

#if REX_PLATFORM_ANDROID
bool InitializeAndroidSystemForApplicationContext();
void ShutdownAndroidSystem();
#endif

// The URL must include the protocol.
void LaunchWebBrowser(const std::string_view url);
void LaunchFileExplorer(const std::filesystem::path& path);

enum class SimpleMessageBoxType {
  Help,
  Warning,
  Error,
};

// This is expected to block the caller until the message box is closed.
void ShowSimpleMessageBox(SimpleMessageBoxType type, std::string_view message);

// Lets the app show message boxes its own way (the PS5 has no desktop dialog:
// the app draws an error screen). Returns true if it showed the message and
// the player dismissed it. Called on the thread that called
// ShowSimpleMessageBox; the handler decides whether it can show it there.
using SimpleMessageBoxHandler = bool (*)(SimpleMessageBoxType type, std::string_view message);
void SetSimpleMessageBoxHandler(SimpleMessageBoxHandler handler);

}  // namespace rex
