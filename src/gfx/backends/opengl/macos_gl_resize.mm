#include "gfx/backends/opengl/gl_live_resize.hpp"

#import <Cocoa/Cocoa.h>

// SDL3's internal SDL3OpenGLContext implements -updateIfNeeded (an atomic dirty-flag check that
// calls [super update] only when Cocoa notified a window resize/move). Declaring the selector on
// NSObject avoids unsafe objc_msgSend casts while staying guarded by -respondsToSelector:.
@interface NSObject (RsSdlOpenGLContextUpdate)
- (void)updateIfNeeded;
@end

namespace rs::gfx::opengl {

void configureWindowForLiveResize(SDL_Window* window) noexcept {
    if (window == nullptr) {
        return;
    }

    @autoreleasepool {
        const SDL_PropertiesID props = SDL_GetWindowProperties(window);
        void* rawWindow =
            SDL_GetPointerProperty(props, SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr);
        if (rawWindow == nullptr) {
            return;
        }

        NSWindow* nsWindow = (__bridge NSWindow*)rawWindow;
        // Match RaySplitter's dark studio clear color so newly revealed pixels during rapid drags
        // never flash bright white.
        nsWindow.backgroundColor = [NSColor colorWithSRGBRed:0.09 green:0.10 blue:0.12 alpha:1.0];

        NSView* contentView = [nsWindow contentView];
        if (contentView != nil) {
            // Prevent Core Animation from stretching/squashing the previous OpenGL surface
            // independently along X and Y when the window frame changes.
            contentView.layerContentsPlacement = NSViewLayerContentsPlacementTopLeft;
        }
    }
}

void flushCurrentGlContextUpdate() noexcept {
    @autoreleasepool {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        NSOpenGLContext* ctx = [NSOpenGLContext currentContext];
        if (ctx == nil) {
            return;
        }
        if ([ctx respondsToSelector:@selector(updateIfNeeded)]) {
            [ctx updateIfNeeded];
        } else {
            [ctx update];
        }
#pragma clang diagnostic pop
    }
}

} // namespace rs::gfx::opengl
