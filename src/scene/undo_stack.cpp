#include "scene/undo_stack.hpp"

#include <utility>

namespace rs::scene {

UndoStack::UndoStack(size_t maxDepth, size_t maxMemoryBytes)
    : m_maxDepth(maxDepth), m_maxMemoryBytes(maxMemoryBytes) {}

size_t UndoStack::estimateEntryBytes(const Scene& snapshot, const std::string& label) noexcept {
    // Meshes and textures are shared_ptr-deduplicated across snapshots; count the per-snapshot
    // owned value containers (objects, materials, lights, pointer vectors, and strings).
    size_t bytes = sizeof(Entry) + label.capacity();
    bytes += snapshot.objects().capacity() * sizeof(SceneObject);
    for (const SceneObject& obj : snapshot.objects()) {
        bytes += obj.name.capacity() + obj.groupName.capacity();
    }
    bytes += snapshot.materials().capacity() * sizeof(Material);
    for (const Material& mat : snapshot.materials()) {
        bytes += mat.name.capacity();
    }
    bytes += snapshot.lights().capacity() * sizeof(Light);
    for (const Light& light : snapshot.lights()) {
        bytes += light.name.capacity();
    }
    bytes += snapshot.meshes().capacity() * sizeof(std::shared_ptr<const TriangleMesh>);
    bytes += snapshot.textures().capacity() * sizeof(std::shared_ptr<const Texture>);
    bytes += snapshot.renderCameraName().capacity();
    return bytes;
}

void UndoStack::enforceLimits(std::deque<Entry>& stack, size_t& totalBytes) noexcept {
    while (stack.size() > m_maxDepth) {
        totalBytes = (totalBytes >= stack.front().estimatedBytes)
                         ? (totalBytes - stack.front().estimatedBytes)
                         : 0u;
        stack.pop_front();
    }
    while (m_maxMemoryBytes > 0u && totalBytes > m_maxMemoryBytes && stack.size() > 1u) {
        totalBytes = (totalBytes >= stack.front().estimatedBytes)
                         ? (totalBytes - stack.front().estimatedBytes)
                         : 0u;
        stack.pop_front();
    }
}

void UndoStack::pushUndoState(Scene beforeState, std::string label) {
    if (m_maxDepth == 0) {
        m_redoStack.clear();
        m_redoBytes = 0;
        return;
    }

    const size_t entryBytes = estimateEntryBytes(beforeState, label);
    // Push BEFORE clearing redo so an allocation failure leaves both stacks intact.
    m_undoStack.push_back(Entry{std::move(beforeState), std::move(label), entryBytes});
    m_undoBytes += entryBytes;
    m_redoStack.clear();
    m_redoBytes = 0;
    enforceLimits(m_undoStack, m_undoBytes);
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

    // Pre-allocate destination slot before mutating either stack or currentScene (strong safety).
    m_redoStack.emplace_back();
    Entry& dst = m_redoStack.back();
    Entry& src = m_undoStack.back();

    const size_t poppedBytes = src.estimatedBytes;
    const size_t displacedBytes = estimateEntryBytes(currentScene, src.label);

    dst = std::move(src);
    m_undoStack.pop_back();
    m_undoBytes = (m_undoBytes >= poppedBytes) ? (m_undoBytes - poppedBytes) : 0u;

    std::swap(currentScene, dst.snapshot);
    // Keep entity ID counters monotonic across undo/branch so newly added entities never collide
    // with IDs previously issued on the undone branch.
    currentScene.raiseIdCountersFrom(dst.snapshot);

    dst.estimatedBytes = displacedBytes;
    m_redoBytes += displacedBytes;
    enforceLimits(m_redoStack, m_redoBytes);
    return true;
}

bool UndoStack::redo(Scene& currentScene) {
    if (m_redoStack.empty()) {
        return false;
    }

    // Pre-allocate destination slot before mutating either stack or currentScene (strong safety).
    m_undoStack.emplace_back();
    Entry& dst = m_undoStack.back();
    Entry& src = m_redoStack.back();

    const size_t poppedBytes = src.estimatedBytes;
    const size_t displacedBytes = estimateEntryBytes(currentScene, src.label);

    dst = std::move(src);
    m_redoStack.pop_back();
    m_redoBytes = (m_redoBytes >= poppedBytes) ? (m_redoBytes - poppedBytes) : 0u;

    std::swap(currentScene, dst.snapshot);
    currentScene.raiseIdCountersFrom(dst.snapshot);

    dst.estimatedBytes = displacedBytes;
    m_undoBytes += displacedBytes;
    enforceLimits(m_undoStack, m_undoBytes);
    return true;
}

void UndoStack::clear() noexcept {
    m_undoStack.clear();
    m_redoStack.clear();
    m_undoBytes = 0;
    m_redoBytes = 0;
}

} // namespace rs::scene
