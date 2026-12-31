#pragma once

#include <compare>
#include <cstdint>
#include <functional>

namespace rs::core {

/// Strongly typed 64-bit identifier wrapper preventing accidental mixing of ID categories.
/// Value 0 represents an invalid / unset ID.
template <typename Tag> struct TypedId {
    uint64_t value = 0;

    [[nodiscard]] constexpr bool valid() const noexcept { return value != 0; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return valid(); }
    constexpr auto operator<=>(const TypedId&) const noexcept = default;
};

struct ObjectIdTag {};
struct MaterialIdTag {};
struct LightIdTag {};
struct MeshIdTag {};
struct TextureIdTag {};

using ObjectId = TypedId<ObjectIdTag>;
using MaterialId = TypedId<MaterialIdTag>;
using LightId = TypedId<LightIdTag>;
using MeshId = TypedId<MeshIdTag>;
using TextureId = TypedId<TextureIdTag>;

} // namespace rs::core

namespace std {

template <typename Tag> struct hash<rs::core::TypedId<Tag>> {
    size_t operator()(const rs::core::TypedId<Tag>& id) const noexcept {
        return std::hash<uint64_t>{}(id.value);
    }
};

} // namespace std
