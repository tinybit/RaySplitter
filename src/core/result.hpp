#pragma once

#include <cassert>
#include <string>
#include <utility>
#include <variant>

namespace rs::core {

/// Explicit value-or-error return type used across fallible subsystem boundaries.
/// Keeps error handling uniform and exception-free across C/SDL/GPU callbacks.
template <typename T> class [[nodiscard]] Result {
public:
    static Result ok(T value) { return Result(std::move(value), OkTag{}); }
    static Result err(std::string message) { return Result(std::move(message), ErrTag{}); }

    [[nodiscard]] bool isOk() const noexcept { return m_storage.index() == 0; }
    [[nodiscard]] bool isErr() const noexcept { return !isOk(); }
    [[nodiscard]] explicit operator bool() const noexcept { return isOk(); }

    [[nodiscard]] T& value() & {
        assert(isOk());
        return std::get<0>(m_storage);
    }
    [[nodiscard]] const T& value() const& {
        assert(isOk());
        return std::get<0>(m_storage);
    }
    [[nodiscard]] T&& value() && {
        assert(isOk());
        return std::get<0>(std::move(m_storage));
    }

    [[nodiscard]] const std::string& error() const& {
        assert(isErr());
        return std::get<1>(m_storage);
    }

private:
    struct OkTag {};
    struct ErrTag {};

    Result(T value, OkTag) : m_storage(std::in_place_index<0>, std::move(value)) {}
    Result(std::string message, ErrTag) : m_storage(std::in_place_index<1>, std::move(message)) {}

    std::variant<T, std::string> m_storage;
};

template <> class [[nodiscard]] Result<void> {
public:
    static Result ok() { return Result(); }
    static Result err(std::string message) { return Result(std::move(message)); }

    [[nodiscard]] bool isOk() const noexcept { return m_ok; }
    [[nodiscard]] bool isErr() const noexcept { return !m_ok; }
    [[nodiscard]] explicit operator bool() const noexcept { return m_ok; }

    [[nodiscard]] const std::string& error() const& {
        assert(!m_ok);
        return m_error;
    }

private:
    Result() = default;
    explicit Result(std::string message) : m_ok(false), m_error(std::move(message)) {}

    bool m_ok = true;
    std::string m_error;
};

} // namespace rs::core
