#include "editor/platform/native_menu.hpp"

#import <Cocoa/Cocoa.h>

#include <queue>
#include <string>

@interface RsMenuTarget : NSObject {
    std::queue<rs::editor::MenuEvent>* m_queue;
}
- (instancetype)initWithQueue:(std::queue<rs::editor::MenuEvent>*)queue;
- (void)detachQueue;
- (void)onMenuItem:(id)sender;
- (void)onRecentFileItem:(id)sender;
@end

@implementation RsMenuTarget

- (instancetype)initWithQueue:(std::queue<rs::editor::MenuEvent>*)queue {
    self = [super init];
    if (self != nil) {
        m_queue = queue;
    }
    return self;
}

- (void)detachQueue {
    m_queue = nullptr;
}

- (void)onMenuItem:(id)sender {
    if (m_queue == nullptr || ![sender isKindOfClass:[NSMenuItem class]]) {
        return;
    }
    NSMenuItem* item = static_cast<NSMenuItem*>(sender);
    m_queue->push(rs::editor::MenuEvent{static_cast<rs::editor::MenuCommand>(item.tag), {}});
}

- (void)onRecentFileItem:(id)sender {
    if (m_queue == nullptr || ![sender isKindOfClass:[NSMenuItem class]]) {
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
        if (first || state.canUndo != prev.canUndo || state.undoLabel != prev.undoLabel) {
            const std::string title =
                (state.canUndo && !state.undoLabel.empty()) ? ("Undo " + state.undoLabel) : "Undo";
            m_impl->undoItem.title = [NSString stringWithUTF8String:title.c_str()];
            m_impl->undoItem.enabled = state.canUndo ? YES : NO;
        }

        if (first || state.canRedo != prev.canRedo || state.redoLabel != prev.redoLabel) {
            const std::string title =
                (state.canRedo && !state.redoLabel.empty()) ? ("Redo " + state.redoLabel) : "Redo";
            m_impl->redoItem.title = [NSString stringWithUTF8String:title.c_str()];
            m_impl->redoItem.enabled = state.canRedo ? YES : NO;
        }

        if (first || state.canDuplicateOrDelete != prev.canDuplicateOrDelete) {
            const BOOL enabled = state.canDuplicateOrDelete ? YES : NO;
            m_impl->duplicateItem.enabled = enabled;
            m_impl->deleteItem.enabled = enabled;
        }

        if (first || state.isMaximized != prev.isMaximized) {
            m_impl->maximizeItem.title =
                state.isMaximized ? @"Restore Quad View" : @"Maximize Active Viewport";
        }

        if (first || state.isRendering != prev.isRendering) {
            m_impl->cancelRenderItem.enabled = state.isRendering ? YES : NO;
        }

        if (first || state.hasRenderImage != prev.hasRenderImage) {
            m_impl->savePngItem.enabled = state.hasRenderImage ? YES : NO;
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
                    NSString* title = [NSString stringWithUTF8String:recent.label.c_str()];
                    NSString* fullPath = [NSString stringWithUTF8String:recent.path.c_str()];
                    if (title == nil || fullPath == nil) {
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
