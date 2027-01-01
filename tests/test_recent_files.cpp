#include "io/recent_files.hpp"

#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

std::filesystem::path makeTempDir(const std::string& tag) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path dir = std::filesystem::temp_directory_path() /
                                      ("raysplitter_" + tag + "_" + std::to_string(stamp));
    std::filesystem::create_directories(dir);
    return dir;
}

} // namespace

TEST_CASE("RecentFiles maintains MRU ordering, deduplicates, and enforces max entries",
          "[io][recent]") {
    rs::io::RecentFiles recent(3);
    REQUIRE(recent.empty());

    const auto p1 = std::filesystem::path("/tmp/rs_recent_test/alpha.scene.json");
    const auto p2 = std::filesystem::path("/tmp/rs_recent_test/beta.scene.json");
    const auto p3 = std::filesystem::path("/tmp/rs_recent_test/gamma.scene.json");
    const auto p4 = std::filesystem::path("/tmp/rs_recent_test/delta.scene.json");

    recent.add(p1);
    recent.add(p2);
    recent.add(p3);
    REQUIRE(recent.size() == 3);
    REQUIRE(recent.entries()[0].filename() == "gamma.scene.json");
    REQUIRE(recent.entries()[1].filename() == "beta.scene.json");
    REQUIRE(recent.entries()[2].filename() == "alpha.scene.json");

    // Re-adding p1 promotes it to the top without duplicating.
    recent.add(p1);
    REQUIRE(recent.size() == 3);
    REQUIRE(recent.entries()[0].filename() == "alpha.scene.json");
    REQUIRE(recent.entries()[1].filename() == "gamma.scene.json");
    REQUIRE(recent.entries()[2].filename() == "beta.scene.json");

    // Adding a 4th evicts the least-recent entry (p2).
    recent.add(p4);
    REQUIRE(recent.size() == 3);
    REQUIRE(recent.entries()[0].filename() == "delta.scene.json");
    REQUIRE(recent.entries()[2].filename() == "gamma.scene.json");

    REQUIRE(recent.remove(p1));
    REQUIRE(recent.size() == 2);
    REQUIRE_FALSE(recent.remove(p1));

    recent.clear();
    REQUIRE(recent.empty());
}

TEST_CASE("RecentFiles persists atomically to JSON and handles missing or corrupt files",
          "[io][recent]") {
    const std::filesystem::path dir = makeTempDir("recent_persist");
    const std::filesystem::path storePath = dir / "nested" / "recent_files.json";

    // Missing file loads cleanly as empty.
    rs::io::RecentFiles loaded(10);
    const auto missingRes = loaded.loadFromFile(storePath);
    REQUIRE(missingRes.isOk());
    REQUIRE(loaded.empty());

    // Save & reload round-trip.
    rs::io::RecentFiles saved(10);
    const std::filesystem::path sceneA = dir / "studio_a.scene.json";
    const std::filesystem::path sceneB = dir / "studio_b.scene.json";
    saved.add(sceneA);
    saved.add(sceneB);
    REQUIRE(saved.saveToFile(storePath).isOk());

    REQUIRE(loaded.loadFromFile(storePath).isOk());
    REQUIRE(loaded.size() == 2);
    REQUIRE(loaded.entries()[0].filename() == "studio_b.scene.json");
    REQUIRE(loaded.entries()[1].filename() == "studio_a.scene.json");

    // Corrupt JSON returns error cleanly without crashing or leaving partial entries.
    {
        std::ofstream bad(storePath, std::ios::binary | std::ios::trunc);
        bad << "{ not valid json";
    }
    const auto badRes = loaded.loadFromFile(storePath);
    REQUIRE(badRes.isErr());
    REQUIRE(loaded.empty());

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE("RecentFiles::displayLabel disambiguates duplicate filenames using parent directory",
          "[io][recent]") {
    const std::vector<std::filesystem::path> entries = {
        std::filesystem::path("/projects/v1/demo.scene.json"),
        std::filesystem::path("/projects/v2/demo.scene.json"),
        std::filesystem::path("/projects/v2/unique.scene.json"),
    };

    REQUIRE(rs::io::RecentFiles::displayLabel(entries[0], entries) == "demo.scene.json  (v1)");
    REQUIRE(rs::io::RecentFiles::displayLabel(entries[1], entries) == "demo.scene.json  (v2)");
    REQUIRE(rs::io::RecentFiles::displayLabel(entries[2], entries) == "unique.scene.json");
}

TEST_CASE("Audit Wave 2: RecentFiles version validation, multi-level disambiguation, and MRU merge",
          "[io][recent][audit]") {
    const std::filesystem::path dir = makeTempDir("recent_audit");
    const std::filesystem::path storePath = dir / "recent_files.json";

    // Unsupported schema version must fail cleanly.
    {
        std::ofstream out(storePath, std::ios::binary | std::ios::trunc);
        out << R"({"version": 99, "recentFiles": []})";
    }
    rs::io::RecentFiles rf(10);
    CHECK(rf.loadFromFile(storePath).isErr());

    // Multi-level parent disambiguation when immediate parent folders share the same name.
    const std::vector<std::filesystem::path> colliding = {
        std::filesystem::path("/work/projA/scenes/main.raysplitter"),
        std::filesystem::path("/work/projB/scenes/main.raysplitter"),
    };
    CHECK(rs::io::RecentFiles::displayLabel(colliding[0], colliding) ==
          "main.raysplitter  (projA/scenes)");
    CHECK(rs::io::RecentFiles::displayLabel(colliding[1], colliding) ==
          "main.raysplitter  (projB/scenes)");

    // Multi-instance merge preserves entries written by another instance.
    rs::io::RecentFiles instA(10);
    instA.add(dir / "a.raysplitter");
    REQUIRE(instA.saveToFile(storePath).isOk());

    rs::io::RecentFiles instB(10);
    instB.add(dir / "b.raysplitter");
    REQUIRE(instB.saveToFile(storePath).isOk());

    rs::io::RecentFiles reloaded(10);
    REQUIRE(reloaded.loadFromFile(storePath).isOk());
    CHECK(reloaded.size() == 2u);
    CHECK(reloaded.entries()[0].filename() == "b.raysplitter");
    CHECK(reloaded.entries()[1].filename() == "a.raysplitter");

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
