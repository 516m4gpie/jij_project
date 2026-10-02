// Provided parser/launcher. Edit solver.hpp only for your optimization algorithm.
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <cmath>
#include <unistd.h>

#include "solver.hpp"

template<class T> T token(std::istream& in) {
    T value;
    if (!(in >> value)) throw std::runtime_error("Invalid or truncated model");
    return value;
}
Identity identity(std::istream& in) {
    Identity result;
    result.id = token<std::uint64_t>(in);
    const auto hex = token<std::string>(in);
    if (hex != "-") {
        if (hex.size() % 2) throw std::runtime_error("Invalid encoded name");
        for (std::size_t i = 0; i < hex.size(); i += 2)
            result.name += static_cast<char>(std::stoul(hex.substr(i, 2), nullptr, 16));
    }
    const auto count = token<std::size_t>(in);
    for (std::size_t i = 0; i < count; ++i) result.subscripts.push_back(token<std::int64_t>(in));
    return result;
}
Linear linear(std::istream& in) {
    Linear result;
    result.constant = token<double>(in);
    const auto count = token<std::size_t>(in);
    result.terms.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        // Read in separate statements; function argument evaluation order is unspecified.
        const auto id = token<std::uint64_t>(in);
        const auto coefficient = token<double>(in);
        result.terms.emplace_back(id, coefficient);
    }
    return result;
}
Instance read(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (token<std::string>(in) != "OMMX_LINEAR_V1") throw std::runtime_error("Invalid model header");
    Instance result;
    result.sense = token<unsigned>(in);
    const auto n = token<std::size_t>(in), m = token<std::size_t>(in);
    result.variables.reserve(n);
    result.constraints.reserve(m);
    for (std::size_t i = 0; i < n; ++i) {
        auto info = identity(in);
        const auto kind = token<unsigned>(in);
        const auto lower = token<double>(in), upper = token<double>(in);
        result.variables.push_back({std::move(info), kind, lower, upper});
    }
    result.objective = linear(in);
    for (std::size_t i = 0; i < m; ++i) {
        auto info = identity(in);
        const auto equality = token<unsigned>(in);
        auto function = linear(in);
        result.constraints.push_back({std::move(info), equality, std::move(function)});
    }
    std::string extra;
    if (in >> extra) throw std::runtime_error("Unexpected trailing model tokens");
    return result;
}

std::filesystem::path runner_path(const char* executable) {
    for (auto directory : {std::filesystem::current_path(), std::filesystem::absolute(executable).parent_path()}) {
        while (true) {
            auto path = directory / "tools/run_solver.py";
            if (std::filesystem::is_regular_file(path)) return path;
            auto parent = directory.parent_path();
            if (parent == directory) break;
            directory = parent;
        }
    }
    throw std::runtime_error("Cannot locate tools/run_solver.py; run from the candidate directory");
}
int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--worker") {
            if (argc != 7 || std::string(argv[3]) != "--time-limit" || std::string(argv[5]) != "--seed")
                throw std::runtime_error("Expected --worker MODEL --time-limit SECONDS --seed INTEGER");
            // The Python bridge already loaded the OMMX Instance (template_runner.py).
            // Read the complete original equations passed by that bridge.
            const auto instance = read(argv[2]);
            const auto seconds = std::stod(argv[4]);
            if (!std::isfinite(seconds) || seconds <= 0) throw std::runtime_error("Invalid time limit");
            // Run YOUR algorithm: edit solve() in solver.hpp.
            const auto entries = solve(instance, seconds, std::stoull(argv[6]));
            // Return variable ID -> value entries to the Python bridge.
            // It creates an OMMX State, evaluates State -> Solution, and saves the result.
            std::cout.precision(17);
            std::cout << "{\"entries\":{";
            bool first = true;
            for (const auto& [id, value] : entries) {
                if (!std::isfinite(value)) throw std::runtime_error("Non-finite state value");
                std::cout << (first ? "" : ",") << '"' << id << "\":" << value;
                first = false;
            }
            std::cout << "}}\n";
        } else {
            // Argument-vector execution preserves spaces and never invokes a shell.
            std::vector<std::string> args = {"python", runner_path(argv[0]).string(), "--solver", std::filesystem::absolute(argv[0]).string()};
            for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
            std::vector<char*> pointers;
            for (auto& arg : args) pointers.push_back(arg.data());
            pointers.push_back(nullptr);
            execvp("python", pointers.data());
            throw std::runtime_error("Cannot start Python/OMMX; launch this template with uv run");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
