#include "editor/platform/native_menu.hpp"

#include "io/io_utils.hpp"

#import <Cocoa/Cocoa.h>

#include <queue>
#include <string>

@interface RsMenuTarget : NSObject <NSMenuItemValidation> {
    std::queue<rs::editor::MenuEvent>* m_queue;
    BOOL m_modalDialogOpen;
    BOOL m_gizmoActive;
}
- (instancetype)initWithQueue:(std::queue<rs::editor::MenuEvent>*)queue;
- (void)detachQueue;
- (void)setModalDialogOpen:(BOOL)open;
- (void)setGizmoActive:(BOOL)active;
- (void)onMenuItem:(id)sender;
- (void)onRecentFileItem:(id)sender;
@end

@implementation RsMenuTarget

- (instancetype)initWithQueue:(std::queue<rs::editor::MenuEvent>*)queue {
    self = [super init];
    if (self != nil) {
        m_queue = queue;
        m_modalDialogOpen = NO;
        m_gizmoActive = NO;
    }
    return self;
}

- (void)detachQueue {
    m_queue = nullptr;
}

- (void)setModalDialogOpen:(BOOL)open {
    m_modalDialogOpen = open;
}

- (void)setGizmoActive:(BOOL)active {
    m_gizmoActive = active;
}

- (BOOL)isNativeSheetOrModalActive {
    if (m_modalDialogOpen || NSApp == nil) {
        return m_modalDialogOpen;
    }
    if (NSApp.modalWindow != nil) {
        return YES;
    }
    NSWindow* keyWin = NSApp.keyWindow;
    if (keyWin != nil) {
        if ([keyWin isKindOfClass:[NSSavePanel class]] || keyWin.attachedSheet != nil) {
            return YES;
        }
    }
    for (NSWindow* win in NSApp.windows) {
        if (win.visible && ([win isKindOfClass:[NSSavePanel class]] || win.attachedSheet != nil)) {
            return YES;
        }
    }
    return NO;
}

- (BOOL)validateMenuItem:(NSMenuItem*)menuItem {
    if (m_queue == nullptr) {
        return NO;
    }
    const auto cmd = static_cast<rs::editor::MenuCommand>(menuItem.tag);
    // While an NSSavePanel/NSOpenPanel sheet or app modal is open, block all 3D scene commands
    // (C7-006) so Cmd+Z / Cmd+N / Cmd+S never mutate the scene behind the sheet; standard First
    // Responder Cut/Copy/Paste/SelectAll items have target==nil and continue working in panels.
    if ([self isNativeSheetOrModalActive]) {
        return (cmd == rs::editor::MenuCommand::FileQuit) ? YES : NO;
    }
    if (m_gizmoActive &&
        (cmd == rs::editor::MenuCommand::EditDuplicate ||
         cmd == rs::editor::MenuCommand::EditDelete ||
         cmd == rs::editor::MenuCommand::ViewToggleMaximize)) {
        return NO;
    }
    return menuItem.enabled;
}

- (void)onMenuItem:(id)sender {
    if (m_queue == nullptr || ![sender isKindOfClass:[NSMenuItem class]]) {
        return;
    }
    NSMenuItem* item = static_cast<NSMenuItem*>(sender);
    if (![self validateMenuItem:item]) {
        return;
    }
    m_queue->push(rs::editor::MenuEvent{static_cast<rs::editor::MenuCommand>(item.tag), {}});
}

- (void)onRecentFileItem:(id)sender {
    if (m_queue == nullptr || ![sender isKindOfClass:[NSMenuItem class]]) {
        return;
    }
    if ([self isNativeSheetOrModalActive]) {
        return;
    }
    NSMenuItem* item = static_cast<NSMenuItem*>(sender);
    if (![item.representedObject isKindOfClass:[NSString class]]) {
        return;
    }
    NSString* nsPath = static_cast<NSString*>(item.representedObject);
    const char* utf8 = [nsPath UTF8String];
    if (utf8 != nullptr && utf8[0] != '\0') {
        m_queue->push(rs::editor::MenuEvent{rs::editor::MenuCommand::FileOpenRecent,
                                            std::string(utf8)});
    }
}

@end

namespace rs::editor {

namespace {

/// Converts UTF-8 C++ strings to non-nil NSString safely (C7-001). Never returns nil so assigning
/// `NSMenuItem.title` can never raise `NSInvalidArgumentException` (`SIGABRT`) on truncated/invalid
/// UTF-8 undo labels or non-UTF-8 filenames.
[[nodiscard]] NSString* nsStringFromUtf8Safe(const std::string& utf8, NSString* fallback) {
    NSString* ns = [NSString stringWithUTF8String:utf8.c_str()];
    if (ns != nil) {
        return ns;
    }
    const std::string sanitized = io::sanitizeUtf8(utf8);
    ns = [NSString stringWithUTF8String:sanitized.c_str()];
    if (ns != nil) {
        return ns;
    }
    return (fallback != nil) ? fallback : @"";
}

NSMenuItem* makeCommandItem(NSString* title, RsMenuTarget* target, MenuCommand cmd,
                            NSString* keyEquivalent = @"",
                            NSEventModifierFlags modifierMask = 0) {
    NSMenuItem* item = [[NSMenuItem alloc] initWithTitle:title
                                                  action:@selector(onMenuItem:)
                                           keyEquivalent:keyEquivalent];
    item.target = target;
    item.tag = static_cast<NSInteger>(cmd);
    if (modifierMask != 0) {
        item.keyEquivalentModifierMask = modifierMask;
    }
    return item;
}

} // namespace

struct NativeMenuBar::Impl {
    bool active = false;
    std::queue<MenuEvent> commands;
    RsMenuTarget* target = nil;

    // Dynamic items updated per frame when editor state changes
    NSMenu* openRecentMenu = nil;
    NSMenuItem* undoItem = nil;
    NSMenuItem* redoItem = nil;
    NSMenuItem* duplicateItem = nil;
    NSMenuItem* deleteItem = nil;
    NSMenuItem* maximizeItem = nil;
    NSMenuItem* cancelRenderItem = nil;
    NSMenuItem* savePngItem = nil;

    NativeMenuState lastState{};
    bool stateSyncedOnce = false;
};

NativeMenuBar::NativeMenuBar() : m_impl(std::make_unique<Impl>()) {}

NativeMenuBar::~NativeMenuBar() {
    shutdown();
}

bool NativeMenuBar::init() {
    @autoreleasepool {
        if (NSApp == nil) {
            return false;
        }

        m_impl->target = [[RsMenuTarget alloc] initWithQueue:&m_impl->commands];
        NSMenu* mainMenu = [[NSMenu alloc] initWithTitle:@"MainMenu"];

        // --- App Menu ("RaySplitter") ---
        NSMenuItem* appMenuItem = [[NSMenuItem alloc] init];
        NSMenu* appMenu = [[NSMenu alloc] initWithTitle:@"RaySplitter"];
        [appMenu addItemWithTitle:@"About RaySplitter"
                           action:@selector(orderFrontStandardAboutPanel:)
                    keyEquivalent:@""];
        [appMenu addItem:[NSMenuItem separatorItem]];
        [appMenu addItemWithTitle:@"Hide RaySplitter"
                           action:@selector(hide:)
                    keyEquivalent:@"h"];
        NSMenuItem* hideOthers =
            [appMenu addItemWithTitle:@"Hide Others"
                               action:@selector(hideOtherApplications:)
                        keyEquivalent:@"h"];
        hideOthers.keyEquivalentModifierMask =
            NSEventModifierFlagCommand | NSEventModifierFlagOption;
        [appMenu addItemWithTitle:@"Show All"
                           action:@selector(unhideAllApplications:)
                    keyEquivalent:@""];
        [appMenu addItem:[NSMenuItem separatorItem]];
        [appMenu addItem:makeCommandItem(@"Quit RaySplitter", m_impl->target, MenuCommand::FileQuit,
                                         @"q", NSEventModifierFlagCommand)];
        appMenuItem.submenu = appMenu;
        [mainMenu addItem:appMenuItem];

        // --- File Menu ---
        NSMenuItem* fileMenuItem = [[NSMenuItem alloc] init];
        NSMenu* fileMenu = [[NSMenu alloc] initWithTitle:@"File"];
        fileMenu.autoenablesItems = NO;
        [fileMenu addItem:makeCommandItem(@"New Scene", m_impl->target, MenuCommand::FileNew, @"n",
                                          NSEventModifierFlagCommand)];
        [fileMenu addItem:makeCommandItem(@"Open...", m_impl->target, MenuCommand::FileOpen, @"o",
                                          NSEventModifierFlagCommand)];
        NSMenuItem* openRecentItem = [[NSMenuItem alloc] initWithTitle:@"Open Recent"
                                                                action:nil
                                                         keyEquivalent:@""];
        m_impl->openRecentMenu = [[NSMenu alloc] initWithTitle:@"Open Recent"];
        m_impl->openRecentMenu.autoenablesItems = NO;
        openRecentItem.submenu = m_impl->openRecentMenu;
        [fileMenu addItem:openRecentItem];
        [fileMenu addItem:[NSMenuItem separatorItem]];
        [fileMenu addItem:makeCommandItem(@"Import Model...", m_impl->target,
                                          MenuCommand::FileImportModel, @"i",
                                          NSEventModifierFlagCommand)];
        [fileMenu addItem:[NSMenuItem separatorItem]];
        [fileMenu addItem:makeCommandItem(@"Save", m_impl->target, MenuCommand::FileSave, @"s",
                                          NSEventModifierFlagCommand)];
        [fileMenu addItem:makeCommandItem(@"Save As...", m_impl->target, MenuCommand::FileSaveAs,
                                          @"s",
                                          NSEventModifierFlagCommand | NSEventModifierFlagShift)];
        [fileMenu addItem:[NSMenuItem separatorItem]];
        [fileMenu addItem:makeCommandItem(@"Export glTF (.glb)...", m_impl->target,
                                          MenuCommand::FileExportGlb)];
        fileMenuItem.submenu = fileMenu;
        [mainMenu addItem:fileMenuItem];

        // --- Edit Menu ---
        NSMenuItem* editMenuItem = [[NSMenuItem alloc] init];
        NSMenu* editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];
        editMenu.autoenablesItems = NO;
        m_impl->undoItem = makeCommandItem(@"Undo", m_impl->target, MenuCommand::EditUndo, @"z",
                                           NSEventModifierFlagCommand);
        m_impl->redoItem =
            makeCommandItem(@"Redo", m_impl->target, MenuCommand::EditRedo, @"z",
                            NSEventModifierFlagCommand | NSEventModifierFlagShift);
        m_impl->duplicateItem =
            makeCommandItem(@"Duplicate", m_impl->target, MenuCommand::EditDuplicate, @"d",
                            NSEventModifierFlagCommand);
        // Deliberately omit unmodified Backspace keyEquivalent so typing in Inspector fields
        // never gets intercepted by NSMenu; EditorApp handles Delete/Backspace outside text inputs.
        m_impl->deleteItem =
            makeCommandItem(@"Delete Selected", m_impl->target, MenuCommand::EditDelete);

        [editMenu addItem:m_impl->undoItem];
        [editMenu addItem:m_impl->redoItem];
        [editMenu addItem:[NSMenuItem separatorItem]];
        // Standard First-Responder text editing items (target = nil) so Cmd+X/C/V/A work inside
        // native NSSavePanel / NSOpenPanel text fields without hijacking ImGui widgets (C7-006).
        NSMenuItem* cutItem = [editMenu addItemWithTitle:@"Cut"
                                                  action:@selector(cut:)
                                           keyEquivalent:@"x"];
        cutItem.keyEquivalentModifierMask = NSEventModifierFlagCommand;
        NSMenuItem* copyItem = [editMenu addItemWithTitle:@"Copy"
                                                   action:@selector(copy:)
                                            keyEquivalent:@"c"];
        copyItem.keyEquivalentModifierMask = NSEventModifierFlagCommand;
        NSMenuItem* pasteItem = [editMenu addItemWithTitle:@"Paste"
                                                    action:@selector(paste:)
                                             keyEquivalent:@"v"];
        pasteItem.keyEquivalentModifierMask = NSEventModifierFlagCommand;
        NSMenuItem* selectAllItem = [editMenu addItemWithTitle:@"Select All"
                                                        action:@selector(selectAll:)
                                                 keyEquivalent:@"a"];
        selectAllItem.keyEquivalentModifierMask = NSEventModifierFlagCommand;
        [editMenu addItem:[NSMenuItem separatorItem]];
        [editMenu addItem:m_impl->duplicateItem];
        [editMenu addItem:m_impl->deleteItem];
        editMenuItem.submenu = editMenu;
        [mainMenu addItem:editMenuItem];

        // --- Add Menu ---
        NSMenuItem* addMenuItem = [[NSMenuItem alloc] init];
        NSMenu* addMenu = [[NSMenu alloc] initWithTitle:@"Add"];
        addMenu.autoenablesItems = NO;
        [addMenu addItem:makeCommandItem(@"Sphere", m_impl->target, MenuCommand::AddSphere)];
        [addMenu addItem:makeCommandItem(@"Box", m_impl->target, MenuCommand::AddBox)];
        [addMenu addItem:makeCommandItem(@"Cylinder", m_impl->target, MenuCommand::AddCylinder)];
        [addMenu addItem:makeCommandItem(@"Cone", m_impl->target, MenuCommand::AddCone)];
        [addMenu addItem:makeCommandItem(@"Plane", m_impl->target, MenuCommand::AddPlane)];
        [addMenu addItem:[NSMenuItem separatorItem]];
        [addMenu
            addItem:makeCommandItem(@"Point Light", m_impl->target, MenuCommand::AddPointLight)];
        [addMenu addItem:makeCommandItem(@"Directional Light", m_impl->target,
                                         MenuCommand::AddDirectionalLight)];
        [addMenu addItem:makeCommandItem(@"Area Light", m_impl->target, MenuCommand::AddAreaLight)];
        addMenuItem.submenu = addMenu;
        [mainMenu addItem:addMenuItem];

        // --- View Menu ---
        NSMenuItem* viewMenuItem = [[NSMenuItem alloc] init];
        NSMenu* viewMenu = [[NSMenu alloc] initWithTitle:@"View"];
        viewMenu.autoenablesItems = NO;
        m_impl->maximizeItem =
            makeCommandItem(@"Maximize Active Viewport", m_impl->target,
                            MenuCommand::ViewToggleMaximize, @"w", NSEventModifierFlagOption);
        [viewMenu addItem:m_impl->maximizeItem];
        [viewMenu
            addItem:makeCommandItem(@"Toggle Grids", m_impl->target, MenuCommand::ViewToggleGrids)];
        [viewMenu addItem:makeCommandItem(@"Reset Cameras", m_impl->target,
                                          MenuCommand::ViewResetCameras)];
        [viewMenu addItem:[NSMenuItem separatorItem]];
        [viewMenu addItem:makeCommandItem(@"Frame Selected (Active)", m_impl->target,
                                          MenuCommand::ViewFrameSelected)];
        [viewMenu addItem:makeCommandItem(@"Frame Selected (All Views)", m_impl->target,
                                          MenuCommand::ViewFrameAll)];
        viewMenuItem.submenu = viewMenu;
        [mainMenu addItem:viewMenuItem];

        // --- Render Menu ---
        NSMenuItem* renderMenuItem = [[NSMenuItem alloc] init];
        NSMenu* renderMenu = [[NSMenu alloc] initWithTitle:@"Render"];
        renderMenu.autoenablesItems = NO;
        [renderMenu addItem:makeCommandItem(@"Render Scene...", m_impl->target,
                                            MenuCommand::RenderOpenSettings, @"r",
                                            NSEventModifierFlagCommand)];
        [renderMenu addItem:makeCommandItem(@"Quick Render", m_impl->target,
                                            MenuCommand::RenderStart)];
        [renderMenu addItem:makeCommandItem(@"Show Render Output", m_impl->target,
                                            MenuCommand::RenderOpenWindow)];
        [renderMenu addItem:[NSMenuItem separatorItem]];
        m_impl->cancelRenderItem =
            makeCommandItem(@"Cancel Render", m_impl->target, MenuCommand::RenderCancel);
        m_impl->savePngItem = makeCommandItem(@"Save Render as PNG...", m_impl->target,
                                              MenuCommand::RenderSavePng, @"e",
                                              NSEventModifierFlagCommand | NSEventModifierFlagShift);
        [renderMenu addItem:m_impl->cancelRenderItem];
        [renderMenu addItem:m_impl->savePngItem];
        renderMenuItem.submenu = renderMenu;
        [mainMenu addItem:renderMenuItem];

        // --- Standard macOS Window Menu ---
        NSMenuItem* windowMenuItem = [[NSMenuItem alloc] init];
        NSMenu* windowMenu = [[NSMenu alloc] initWithTitle:@"Window"];
        [windowMenu addItemWithTitle:@"Close Window"
                              action:@selector(performClose:)
                       keyEquivalent:@"w"];
        [windowMenu addItemWithTitle:@"Minimize"
                              action:@selector(performMiniaturize:)
                       keyEquivalent:@"m"];
        [windowMenu addItemWithTitle:@"Zoom" action:@selector(performZoom:) keyEquivalent:@""];
        NSMenuItem* fullScreenItem =
            [windowMenu addItemWithTitle:@"Toggle Full Screen"
                                  action:@selector(toggleFullScreen:)
                           keyEquivalent:@"f"];
        fullScreenItem.keyEquivalentModifierMask =
            NSEventModifierFlagControl | NSEventModifierFlagCommand;
        [windowMenu addItem:[NSMenuItem separatorItem]];
        [windowMenu addItemWithTitle:@"Bring All to Front"
                              action:@selector(arrangeInFront:)
                       keyEquivalent:@""];
        windowMenuItem.submenu = windowMenu;
        [mainMenu addItem:windowMenuItem];

        [NSApp setMainMenu:mainMenu];
        [NSApp setWindowsMenu:windowMenu];

        m_impl->active = true;
        return true;
    }
}

void NativeMenuBar::shutdown() {
    if (!m_impl) {
        return;
    }
    @autoreleasepool {
        if (m_impl->target != nil) {
            [m_impl->target detachQueue];
            m_impl->target = nil;
        }
        m_impl->openRecentMenu = nil;
        m_impl->undoItem = nil;
        m_impl->redoItem = nil;
        m_impl->duplicateItem = nil;
        m_impl->deleteItem = nil;
        m_impl->maximizeItem = nil;
        m_impl->cancelRenderItem = nil;
        m_impl->savePngItem = nil;
        m_impl->active = false;
        m_impl->stateSyncedOnce = false;
        while (!m_impl->commands.empty()) {
            m_impl->commands.pop();
        }
    }
}

bool NativeMenuBar::isActive() const noexcept {
    return m_impl && m_impl->active;
}

void NativeMenuBar::syncState(const NativeMenuState& state) {
    if (!isActive()) {
        return;
    }

    const NativeMenuState& prev = m_impl->lastState;
    const bool first = !m_impl->stateSyncedOnce;

    @autoreleasepool {
        [m_impl->target setModalDialogOpen:(state.modalDialogOpen ? YES : NO)];
        [m_impl->target setGizmoActive:(state.gizmoActive ? YES : NO)];

        if (first || state.canUndo != prev.canUndo || state.undoLabel != prev.undoLabel ||
            state.textInputActive != prev.textInputActive ||
            state.modalDialogOpen != prev.modalDialogOpen) {
            const std::string title =
                (state.canUndo && !state.undoLabel.empty()) ? ("Undo " + state.undoLabel) : "Undo";
            m_impl->undoItem.title = nsStringFromUtf8Safe(title, @"Undo");
            // Keep Undo clickable from the menu bar, but detach Cmd+Z keyEquivalent while typing
            // inside an ImGui text field or native file sheet so text-field Undo works (C7-006,
            // C7-029).
            m_impl->undoItem.keyEquivalent =
                (state.textInputActive || state.modalDialogOpen) ? @"" : @"z";
            m_impl->undoItem.keyEquivalentModifierMask = NSEventModifierFlagCommand;
            m_impl->undoItem.enabled = (state.canUndo && !state.modalDialogOpen) ? YES : NO;
        }

        if (first || state.canRedo != prev.canRedo || state.redoLabel != prev.redoLabel ||
            state.textInputActive != prev.textInputActive ||
            state.modalDialogOpen != prev.modalDialogOpen) {
            const std::string title =
                (state.canRedo && !state.redoLabel.empty()) ? ("Redo " + state.redoLabel) : "Redo";
            m_impl->redoItem.title = nsStringFromUtf8Safe(title, @"Redo");
            m_impl->redoItem.keyEquivalent =
                (state.textInputActive || state.modalDialogOpen) ? @"" : @"z";
            m_impl->redoItem.keyEquivalentModifierMask =
                NSEventModifierFlagCommand | NSEventModifierFlagShift;
            m_impl->redoItem.enabled = (state.canRedo && !state.modalDialogOpen) ? YES : NO;
        }

        if (first || state.canDuplicateOrDelete != prev.canDuplicateOrDelete ||
            state.textInputActive != prev.textInputActive ||
            state.modalDialogOpen != prev.modalDialogOpen ||
            state.gizmoActive != prev.gizmoActive) {
            const BOOL enabled =
                (state.canDuplicateOrDelete && !state.modalDialogOpen && !state.gizmoActive) ? YES
                                                                                             : NO;
            m_impl->duplicateItem.keyEquivalent =
                (state.textInputActive || state.modalDialogOpen || state.gizmoActive) ? @"" : @"d";
            m_impl->duplicateItem.keyEquivalentModifierMask = NSEventModifierFlagCommand;
            m_impl->duplicateItem.enabled = enabled;
            m_impl->deleteItem.enabled = enabled;
        }

        if (first || state.isMaximized != prev.isMaximized ||
            state.flyModeActive != prev.flyModeActive ||
            state.modalDialogOpen != prev.modalDialogOpen ||
            state.gizmoActive != prev.gizmoActive) {
            m_impl->maximizeItem.title =
                state.isMaximized ? @"Restore Quad View" : @"Maximize Active Viewport";
            // Detach Option+W while Fly Mode is active so Option+W slow-walks forward instead of
            // exiting Fly Mode and toggling Maximize (C7-006).
            m_impl->maximizeItem.keyEquivalent =
                (state.flyModeActive || state.modalDialogOpen || state.gizmoActive) ? @"" : @"w";
            m_impl->maximizeItem.keyEquivalentModifierMask = NSEventModifierFlagOption;
            m_impl->maximizeItem.enabled = (!state.modalDialogOpen && !state.gizmoActive) ? YES : NO;
        }

        if (first || state.isRendering != prev.isRendering ||
            state.modalDialogOpen != prev.modalDialogOpen) {
            m_impl->cancelRenderItem.enabled =
                (state.isRendering && !state.modalDialogOpen) ? YES : NO;
        }

        if (first || state.hasRenderImage != prev.hasRenderImage ||
            state.isRendering != prev.isRendering ||
            state.modalDialogOpen != prev.modalDialogOpen) {
            m_impl->savePngItem.enabled =
                (state.hasRenderImage && !state.isRendering && !state.modalDialogOpen) ? YES : NO;
        }

        if (first || state.recentFiles != prev.recentFiles) {
            [m_impl->openRecentMenu removeAllItems];
            if (state.recentFiles.empty()) {
                NSMenuItem* emptyItem = [[NSMenuItem alloc] initWithTitle:@"No Recent Scenes"
                                                                   action:nil
                                                            keyEquivalent:@""];
                emptyItem.enabled = NO;
                [m_impl->openRecentMenu addItem:emptyItem];
            } else {
                for (const auto& recent : state.recentFiles) {
                    NSString* title = nsStringFromUtf8Safe(recent.label, nil);
                    NSString* fullPath = [NSString stringWithUTF8String:recent.path.c_str()];
                    if (title == nil || [title length] == 0 || fullPath == nil) {
                        continue;
                    }
                    NSMenuItem* item =
                        [[NSMenuItem alloc] initWithTitle:title
                                                   action:@selector(onRecentFileItem:)
                                            keyEquivalent:@""];
                    item.target = m_impl->target;
                    item.representedObject = fullPath;
                    item.toolTip = fullPath;
                    [m_impl->openRecentMenu addItem:item];
                }
                [m_impl->openRecentMenu addItem:[NSMenuItem separatorItem]];
                [m_impl->openRecentMenu addItem:makeCommandItem(@"Clear Menu", m_impl->target,
                                                                MenuCommand::FileClearRecent)];
            }
        }
    }

    m_impl->lastState = state;
    m_impl->stateSyncedOnce = true;
}

std::optional<MenuEvent> NativeMenuBar::pollCommand() {
    if (!m_impl || m_impl->commands.empty()) {
        return std::nullopt;
    }
    MenuEvent event = std::move(m_impl->commands.front());
    m_impl->commands.pop();
    return event;
}

} // namespace rs::editor
