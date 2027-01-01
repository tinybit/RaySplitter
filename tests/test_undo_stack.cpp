#include "scene/undo_stack.hpp"

#include <catch2/catch_test_macros.hpp>
#include <string>

TEST_CASE("UndoStack handles empty stack safely", "[undo]") {
    rs::scene::UndoStack stack;
    rs::scene::Scene scene;
    const rs::scene::Scene original = scene;

    CHECK_FALSE(stack.canUndo());
    CHECK_FALSE(stack.canRedo());
    CHECK(stack.undoCount() == 0);
    CHECK(stack.redoCount() == 0);
    CHECK(stack.nextUndoLabel().empty());
    CHECK(stack.nextRedoLabel().empty());

    CHECK_FALSE(stack.undo(scene));
    CHECK_FALSE(stack.redo(scene));
    CHECK(scene == original);
}

TEST_CASE("UndoStack push, undo, redo round-trip and label tracking", "[undo]") {
    rs::scene::UndoStack stack;
    rs::scene::Scene current;
    const rs::scene::Scene state0 = current;

    // Edit 1: add a sphere
    stack.pushUndoState(current, "Add Sphere");
    current.addObject(rs::scene::PrimitiveType::Sphere, "Sphere A");
    const rs::scene::Scene state1 = current;

    // Edit 2: add a box
    stack.pushUndoState(current, "Add Box");
    current.addObject(rs::scene::PrimitiveType::Box, "Box B");
    const rs::scene::Scene state2 = current;

    CHECK(stack.canUndo());
    CHECK_FALSE(stack.canRedo());
    CHECK(stack.undoCount() == 2);
    CHECK(stack.nextUndoLabel() == "Add Box");

    // Undo Edit 2 -> state1
    REQUIRE(stack.undo(current));
    CHECK(current == state1);
    CHECK(stack.undoCount() == 1);
    CHECK(stack.redoCount() == 1);
    CHECK(stack.nextUndoLabel() == "Add Sphere");
    CHECK(stack.nextRedoLabel() == "Add Box");

    // Undo Edit 1 -> state0
    REQUIRE(stack.undo(current));
    CHECK(current == state0);
    CHECK_FALSE(stack.canUndo());
    CHECK(stack.redoCount() == 2);
    CHECK(stack.nextRedoLabel() == "Add Sphere");

    // Redo Edit 1 -> state1
    REQUIRE(stack.redo(current));
    CHECK(current == state1);
    CHECK(stack.nextUndoLabel() == "Add Sphere");
    CHECK(stack.nextRedoLabel() == "Add Box");

    // Redo Edit 2 -> state2
    REQUIRE(stack.redo(current));
    CHECK(current == state2);
    CHECK_FALSE(stack.canRedo());
    CHECK(stack.undoCount() == 2);
}

TEST_CASE("UndoStack clears redo branch upon pushing a new edit", "[undo]") {
    rs::scene::UndoStack stack;
    rs::scene::Scene current;

    stack.pushUndoState(current, "Edit 1");
    current.addObject(rs::scene::PrimitiveType::Sphere, "S1");

    stack.pushUndoState(current, "Edit 2");
    current.addObject(rs::scene::PrimitiveType::Box, "B2");

    REQUIRE(stack.undo(current));
    REQUIRE(stack.canRedo());
    CHECK(stack.redoCount() == 1);

    // Pushing a new edit must truncate the pending redo branch.
    stack.pushUndoState(current, "Edit 3");
    current.addObject(rs::scene::PrimitiveType::Cone, "C3");

    CHECK_FALSE(stack.canRedo());
    CHECK(stack.redoCount() == 0);
    CHECK(stack.undoCount() == 2);
    CHECK(stack.nextUndoLabel() == "Edit 3");
}

TEST_CASE("UndoStack enforces maxDepth by evicting oldest entries", "[undo]") {
    rs::scene::UndoStack stack{3};
    rs::scene::Scene current;

    for (int i = 1; i <= 5; ++i) {
        stack.pushUndoState(current, "Edit " + std::to_string(i));
        current.addObject(rs::scene::PrimitiveType::Sphere, "Obj " + std::to_string(i));
    }

    CHECK(stack.undoCount() == 3);
    CHECK(stack.nextUndoLabel() == "Edit 5");

    REQUIRE(stack.undo(current));
    CHECK(current.objects().size() == 4);
    CHECK(stack.nextUndoLabel() == "Edit 4");

    REQUIRE(stack.undo(current));
    CHECK(current.objects().size() == 3);
    CHECK(stack.nextUndoLabel() == "Edit 3");

    REQUIRE(stack.undo(current));
    CHECK(current.objects().size() == 2);
    CHECK_FALSE(stack.canUndo());

    stack.clear();
    CHECK_FALSE(stack.canUndo());
    CHECK_FALSE(stack.canRedo());
}

TEST_CASE("UndoStack with zero maxDepth safely discards pushed states", "[undo]") {
    rs::scene::UndoStack stack{0};
    rs::scene::Scene current;

    stack.pushUndoState(current, "Ignored");
    CHECK_FALSE(stack.canUndo());
    CHECK_FALSE(stack.canRedo());
    CHECK(stack.undoCount() == 0);
}

TEST_CASE("Audit Wave 1: UndoStack preserves monotonic entity IDs across undo/branch and honors "
          "memory budget",
          "[undo][audit]") {
    SECTION(
        "C1-032: Undo does not roll back ID counters when branching and enforces memory budget") {
        rs::scene::UndoStack stack;
        rs::scene::Scene current;

        stack.pushUndoState(current, "Add First");
        const auto id1 = current.addObject(rs::scene::PrimitiveType::Sphere, "S1");

        REQUIRE(stack.undo(current));
        const auto id2 = current.addObject(rs::scene::PrimitiveType::Box, "B2");
        CHECK(id2 != id1);
        CHECK(id2.value > id1.value);

        // Byte-budget eviction must keep at least 1 entry while bounding total memory.
        rs::scene::UndoStack tightStack{100u, 8192u};
        rs::scene::Scene big;
        for (int i = 0; i < 60; ++i) {
            big.addObject(rs::scene::PrimitiveType::Sphere, "Sphere_" + std::to_string(i));
        }
        for (int step = 0; step < 10; ++step) {
            tightStack.pushUndoState(big, "Step " + std::to_string(step));
            big.objects().front().transform.position.x += 1.0f;
        }
        CHECK(tightStack.undoCount() >= 1u);
        CHECK(tightStack.undoCount() < 10u);
    }
}
