#include "editor/platform/native_menu.hpp"

namespace rs::editor {

struct NativeMenuBar::Impl {};

NativeMenuBar::NativeMenuBar() = default;
NativeMenuBar::~NativeMenuBar() = default;

bool NativeMenuBar::init() {
    return false;
}

void NativeMenuBar::shutdown() {}

bool NativeMenuBar::isActive() const noexcept {
    return false;
}

void NativeMenuBar::syncState(const NativeMenuState& /*state*/) {}

std::optional<MenuCommand> NativeMenuBar::pollCommand() {
    return std::nullopt;
}

} // namespace rs::editor
