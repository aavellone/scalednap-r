#pragma once

#include <stdexcept>
#include <string>

// The message is prefixed with the file and line of the throw. They come from
// the compiler builtins (GCC, Clang, MSVC) that std::source_location wraps, and
// the string is built without std::format: the macOS machines of CRAN compile
// with SDKs whose standard library has neither <source_location> nor <format>.

// ================================================================
// MyException
// ================================================================

class MyException : public std::runtime_error {
public:
    MyException(const std::string& message,
                const char* file = __builtin_FILE(),
                unsigned line = static_cast<unsigned>(__builtin_LINE()))
    : std::runtime_error(
                         std::string(file) + ":" + std::to_string(line) + ": " + message) {}
};

// ================================================================
// MyWarning
// ================================================================

class MyWarning : public std::runtime_error {
public:
    MyWarning(const std::string& message,
              const char* file = __builtin_FILE(),
              unsigned line = static_cast<unsigned>(__builtin_LINE()))
    : std::runtime_error(
                         std::string(file) + ":" + std::to_string(line) + ": " + message) {}
};
