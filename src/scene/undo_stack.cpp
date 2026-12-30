#include "scene/undo_stack.hpp"

#include <utility>

namespace rs::scene {

UndoStack::UndoStack(size_t maxDepth) : m_maxDepth(maxDepth) {}

void UndoStack::pushUndoState(Scene beforeState, std::string label) {
    // Any new edit branches history and invalidates previously undone states.
    m_redoStack.clear();
    if (m_maxDepth == 0) {
        return;
    }

    m_undoStack.push_back(Entry{std::move(beforeState), std::move(label)});
    while (m_undoStack.size() > m_maxDepth) {
        m_undoStack.pop_front();
    }
}

std::string UndoStack::nextUndoLabel() const {
    return m_undoStack.empty() ? std::string{} : m_undoStack.back().label;
}

std::string UndoStack::nextRedoLabel() const {
    return m_redoStack.empty() ? std::string{} : m_redoStack.back().label;
}

bool UndoStack::undo(Scene& currentScene) {
    if (m_undoStack.empty()) {
        return false;
    }

    Entry entry = std::move(m_undoStack.back());
    m_undoStack.pop_back();
    std::swap(currentScene, entry.snapshot);
    m_redoStack.push_back(std::move(entry));
    while (m_redoStack.size() > m_maxDepth) {
        m_redoStack.pop_front();
    }
    return true;
}

bool UndoStack::redo(Scene& currentScene) {
    if (m_redoStack.empty()) {
        return false;
    }

    Entry entry = std::move(m_redoStack.back());
    m_redoStack.pop_back();
    std::swap(currentScene, entry.snapshot);
    m_undoStack.push_back(std::move(entry));
    while (m_undoStack.size() > m_maxDepth) {
        m_undoStack.pop_front();
    }
    return true;
}

void UndoStack::clear() noexcept {
    m_undoStack.clear();
    m_redoStack.clear();
}

} // namespace rs::scene
