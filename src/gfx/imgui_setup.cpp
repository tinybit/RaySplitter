#include "gfx/imgui_setup.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <imgui.h>
#include <string>

namespace rs::gfx {

float computeStudioUiScale(SDL_Window* window) noexcept {
    float uiScale = 1.0f;
    if (window != nullptr) {
        const float displayScale = SDL_GetWindowDisplayScale(window);
        const float pixelDensity = SDL_GetWindowPixelDensity(window);
        if (std::isfinite(displayScale) && std::isfinite(pixelDensity) && displayScale > 0.0f &&
            pixelDensity > 0.0f) {
            uiScale = std::clamp(displayScale / pixelDensity, 1.0f, 3.0f);
        }
    }
    return uiScale;
}

void applyStudioTheme(float uiScale) {
    // Reset to default unscaled ImGuiStyle before scaling so repeated calls (e.g., on dynamic
    // monitor DPI changes) never compound ScaleAllSizes() (C5-017).
    ImGuiStyle& style = ImGui::GetStyle();
    style = ImGuiStyle{};
    ImGui::StyleColorsDark(&style);

    style.WindowRounding = 4.0f;
    style.ChildRounding = 3.0f;
    style.FrameRounding = 3.0f;
    style.PopupRounding = 4.0f;
    style.ScrollbarRounding = 4.0f;
    style.GrabRounding = 3.0f;
    style.TabRounding = 4.0f;

    style.WindowBorderSize = 1.0f;
    style.ChildBorderSize = 1.0f;
    style.FrameBorderSize = 1.0f;
    style.PopupBorderSize = 1.0f;
    style.TabBorderSize = 0.0f;

    style.WindowPadding = ImVec2(8.0f, 8.0f);
    style.FramePadding = ImVec2(7.0f, 4.0f);
    style.ItemSpacing = ImVec2(7.0f, 5.0f);
    style.ItemInnerSpacing = ImVec2(5.0f, 4.0f);
    style.ScrollbarSize = 12.0f;
    style.GrabMinSize = 10.0f;
    style.WindowMenuButtonPosition = ImGuiDir_None;

    ImVec4* colors = style.Colors;
    colors[ImGuiCol_Text] = ImVec4(0.91f, 0.93f, 0.96f, 1.00f);
    colors[ImGuiCol_TextDisabled] = ImVec4(0.50f, 0.54f, 0.60f, 1.00f);
    colors[ImGuiCol_WindowBg] = ImVec4(0.11f, 0.12f, 0.14f, 1.00f);
    colors[ImGuiCol_ChildBg] = ImVec4(0.09f, 0.10f, 0.12f, 1.00f);
    colors[ImGuiCol_PopupBg] = ImVec4(0.13f, 0.14f, 0.17f, 0.98f);
    colors[ImGuiCol_Border] = ImVec4(0.22f, 0.25f, 0.30f, 0.90f);
    colors[ImGuiCol_BorderShadow] = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);

    colors[ImGuiCol_FrameBg] = ImVec4(0.16f, 0.18f, 0.21f, 1.00f);
    colors[ImGuiCol_FrameBgHovered] = ImVec4(0.21f, 0.24f, 0.29f, 1.00f);
    colors[ImGuiCol_FrameBgActive] = ImVec4(0.24f, 0.28f, 0.34f, 1.00f);

    colors[ImGuiCol_TitleBg] = ImVec4(0.09f, 0.10f, 0.12f, 1.00f);
    colors[ImGuiCol_TitleBgActive] = ImVec4(0.13f, 0.15f, 0.18f, 1.00f);
    colors[ImGuiCol_TitleBgCollapsed] = ImVec4(0.08f, 0.09f, 0.11f, 0.85f);
    colors[ImGuiCol_MenuBarBg] = ImVec4(0.12f, 0.13f, 0.16f, 1.00f);

    colors[ImGuiCol_ScrollbarBg] = ImVec4(0.09f, 0.10f, 0.12f, 0.70f);
    colors[ImGuiCol_ScrollbarGrab] = ImVec4(0.26f, 0.29f, 0.35f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.34f, 0.38f, 0.45f, 1.00f);
    colors[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.42f, 0.47f, 0.55f, 1.00f);

    colors[ImGuiCol_CheckMark] = ImVec4(0.95f, 0.64f, 0.24f, 1.00f);
    colors[ImGuiCol_SliderGrab] = ImVec4(0.34f, 0.58f, 0.90f, 1.00f);
    colors[ImGuiCol_SliderGrabActive] = ImVec4(0.95f, 0.64f, 0.24f, 1.00f);

    colors[ImGuiCol_Button] = ImVec4(0.19f, 0.22f, 0.27f, 1.00f);
    colors[ImGuiCol_ButtonHovered] = ImVec4(0.26f, 0.31f, 0.38f, 1.00f);
    colors[ImGuiCol_ButtonActive] = ImVec4(0.30f, 0.50f, 0.78f, 1.00f);

    colors[ImGuiCol_Header] = ImVec4(0.20f, 0.26f, 0.35f, 0.85f);
    colors[ImGuiCol_HeaderHovered] = ImVec4(0.27f, 0.36f, 0.49f, 0.90f);
    colors[ImGuiCol_HeaderActive] = ImVec4(0.31f, 0.47f, 0.70f, 1.00f);

    colors[ImGuiCol_Separator] = ImVec4(0.22f, 0.25f, 0.30f, 1.00f);
    colors[ImGuiCol_SeparatorHovered] = ImVec4(0.36f, 0.58f, 0.86f, 0.80f);
    colors[ImGuiCol_SeparatorActive] = ImVec4(0.95f, 0.64f, 0.24f, 1.00f);

    colors[ImGuiCol_ResizeGrip] = ImVec4(0.26f, 0.30f, 0.36f, 0.35f);
    colors[ImGuiCol_ResizeGripHovered] = ImVec4(0.36f, 0.58f, 0.86f, 0.75f);
    colors[ImGuiCol_ResizeGripActive] = ImVec4(0.95f, 0.64f, 0.24f, 0.95f);

    colors[ImGuiCol_Tab] = ImVec4(0.13f, 0.15f, 0.18f, 1.00f);
    colors[ImGuiCol_TabHovered] = ImVec4(0.24f, 0.32f, 0.44f, 1.00f);
    colors[ImGuiCol_TabSelected] = ImVec4(0.21f, 0.30f, 0.44f, 1.00f);
    colors[ImGuiCol_TabDimmed] = ImVec4(0.10f, 0.11f, 0.14f, 1.00f);
    colors[ImGuiCol_TabDimmedSelected] = ImVec4(0.16f, 0.20f, 0.26f, 1.00f);

    colors[ImGuiCol_DockingPreview] = ImVec4(0.34f, 0.58f, 0.90f, 0.55f);
    colors[ImGuiCol_DockingEmptyBg] = ImVec4(0.08f, 0.09f, 0.11f, 1.00f);
    colors[ImGuiCol_TextSelectedBg] = ImVec4(0.28f, 0.48f, 0.76f, 0.45f);

    const float safeScale = std::isfinite(uiScale) ? std::clamp(uiScale, 1.0f, 3.0f) : 1.0f;
    if (safeScale > 1.01f) {
        style.ScaleAllSizes(safeScale);
    }

    // Match official Dear ImGui multi-viewport style guidance for clean OS platform windows.
    if (ImGui::GetCurrentContext() != nullptr &&
        (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0) {
        style.WindowRounding = 0.0f;
        style.Colors[ImGuiCol_WindowBg].w = 1.0f;
    }
}

void updateStudioImGuiScale(SDL_Window* window) {
    if (ImGui::GetCurrentContext() == nullptr || window == nullptr) {
        return;
    }
    const float uiScale = computeStudioUiScale(window);
    applyStudioTheme(uiScale);
    ImGui::GetStyle().FontScaleMain = uiScale;
}

void initStudioImGuiContext(SDL_Window* window) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();

    ImGuiIO& io = ImGui::GetIO();
    // Store ImGui dock layout in the OS app-preferences directory rather than cwd so macOS Finder
    // .app launches (cwd == "/") persist layouts and CLI launches never drop imgui.ini in cwd
    // (C7-028).
    static std::string s_iniPath;
    if (char* prefDir = SDL_GetPrefPath(nullptr, "RaySplitter")) {
        const std::filesystem::path p =
            std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(prefDir))) /
            "imgui.ini";
        SDL_free(prefDir);
        const std::u8string u8 = p.u8string();
        s_iniPath.assign(reinterpret_cast<const char*>(u8.data()), u8.size());
        io.IniFilename = s_iniPath.c_str();
    } else {
        io.IniFilename = nullptr;
    }

    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    // Only allow dragging windows from their title bar / tab so dragging gizmos or panning inside
    // 3D viewports never grabs or undocks the Viewports panel.
    io.ConfigWindowsMoveFromTitleBarOnly = true;

    // On macOS Retina, DisplaySize is in logical points while DisplayFramebufferScale is 2.0,
    // so displayScale / pixelDensity stays 1.0 (avoiding 2x overscaling). On Windows HiDPI,
    // pixelDensity is 1.0 and displayScale is e.g. 1.5, scaling UI widgets cleanly.
    const float uiScale = computeStudioUiScale(window);

    ImFontConfig fontConfig{};
    fontConfig.SizePixels = 15.0f;
    // Explicitly select the embedded vector font so ImGui v1.93+ never trips its bitmap-vs-vector
    // heuristic assert on Frame 2 under Windows/Linux when SizePixels >= 15.
    io.Fonts->AddFontDefaultVector(&fontConfig);
    applyStudioTheme(uiScale);
    ImGui::GetStyle().FontScaleMain = uiScale;
}

} // namespace rs::gfx
