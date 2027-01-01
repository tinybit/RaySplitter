#pragma once

#include "scene/scene.hpp"

#include <cstddef>
#include <deque>
#include <optional>
#include <string>

namespace rs::scene {

/// Bounded snapshot-based Undo/Redo stack for Scene edits.
/// Coalesced per edit gesture (gizmo drag, slider drag, object add/delete).
class UndoStack {
public:
    static constexpr size_t kDefaultMaxDepth = 100;
    static constexpr size_t kDefaultMaxMemoryBytes = 256ull * 1024ull * 1024ull;

    explicit UndoStack(size_t maxDepth = kDefaultMaxDepth,
                       size_t maxMemoryBytes = kDefaultMaxMemoryBytes);

    /// Records the pre-edit scene state and clears any pending redo branch.
    void pushUndoState(Scene beforeState, std::string label = {});

    [[nodiscard]] bool canUndo() const noexcept { return !m_undoStack.empty(); }
    [[nodiscard]] bool canRedo() const noexcept { return !m_redoStack.empty(); }

    [[nodiscard]] size_t undoCount() const noexcept { return m_undoStack.size(); }
    [[nodiscard]] size_t redoCount() const noexcept { return m_redoStack.size(); }
    [[nodiscard]] size_t estimatedBytes() const noexcept { return m_undoBytes + m_redoBytes; }

    [[nodiscard]] std::string nextUndoLabel() const;
    [[nodiscard]] std::string nextRedoLabel() const;

    /// Swaps `currentScene` with the top of the undo stack and pushes the displaced state to redo.
    bool undo(Scene& currentScene);

    /// Swaps `currentScene` with the top of the redo stack and pushes the displaced state to undo.
    bool redo(Scene& currentScene);

    void clear() noexcept;

private:
    struct Entry {
        Scene snapshot;
        std::string label;
        size_t estimatedBytes = 0;
    };

    [[nodiscard]] static size_t estimateEntryBytes(const Scene& snapshot,
                                                   const std::string& label) noexcept;
    void enforceLimits(std::deque<Entry>& stack, size_t& totalBytes) noexcept;

    size_t m_maxDepth = kDefaultMaxDepth;
    size_t m_maxMemoryBytes = kDefaultMaxMemoryBytes;
    size_t m_undoBytes = 0;
    size_t m_redoBytes = 0;
    std::deque<Entry> m_undoStack;
    std::deque<Entry> m_redoStack;
};

} // namespace rs::scene
