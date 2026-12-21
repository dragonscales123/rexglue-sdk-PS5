/**
 * @file        core/system_posix.cpp
 * @brief       POSIX implementations of rex/system.h platform helpers.
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License
 */

#include <algorithm>
#include <cstdio>
#include <cstring>

#include <rex/platform.h>
#include <rex/system.h>

#if REX_PLATFORM_PS5
#include <unistd.h>

// The console's notification toast (the layout the payload SDK's samples use).
// Shown over whatever is on screen, and still visible on the home screen after
// the title exits, so a startup error is seen even though the title closes.
extern "C" int sceKernelSendNotificationRequest(int device, void* request, size_t size, int blocking);

namespace {
struct NotifyRequest {
  char reserved[45];
  char message[3075];
};

void SendPs5Notification(std::string_view message) {
  NotifyRequest request;
  std::memset(&request, 0, sizeof(request));
  // The toast has room for a few lines: keep it to the first part of the
  // message (the full text is in the log).
  constexpr size_t kMaxChars = 600;
  size_t length = std::min(message.size(), std::min(kMaxChars, sizeof(request.message) - 1));
  if (length < message.size()) {
    // Cut at the end of a line or word rather than mid-word.
    size_t cut = message.rfind('\n', length);
    if (cut == std::string_view::npos || cut < length / 2) cut = message.rfind(' ', length);
    if (cut != std::string_view::npos && cut > length / 2) length = cut;
  }
  std::memcpy(request.message, message.data(), length);
  sceKernelSendNotificationRequest(0, &request, sizeof(request), 0);
}
}  // namespace
#endif  // REX_PLATFORM_PS5

namespace rex {

namespace {
SimpleMessageBoxHandler g_message_box_handler = nullptr;
}  // namespace

void SetSimpleMessageBoxHandler(SimpleMessageBoxHandler handler) {
  g_message_box_handler = handler;
}

// TODO(tomc): add linux support for showing a native message box
void ShowSimpleMessageBox(SimpleMessageBoxType type, std::string_view message) {
  const char* level = "INFO";
  switch (type) {
    case SimpleMessageBoxType::Help:
      level = "INFO";
      break;
    case SimpleMessageBoxType::Warning:
      level = "WARNING";
      break;
    case SimpleMessageBoxType::Error:
      level = "ERROR";
      break;
  }
  std::fprintf(stderr, "[%s] %.*s\n", level, static_cast<int>(message.size()), message.data());
  std::fflush(stderr);
#if REX_PLATFORM_PS5
  // No desktop to show a dialog on: put it on the TV as a notification (shows
  // even if the app can't draw yet), then let the app show it on screen until
  // the player closes it.
  SendPs5Notification(message);
#endif
  if (g_message_box_handler && g_message_box_handler(type, message)) {
    return;
  }
#if REX_PLATFORM_PS5
  // Errors are usually followed by an exit: give the notification a moment.
  if (type == SimpleMessageBoxType::Error) {
    usleep(500 * 1000);
  }
#endif
}

}  // namespace rex
