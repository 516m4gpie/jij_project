#pragma once
// Provided model types. All equations use the original OMMX variable IDs.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct Identity { std::uint64_t id; std::string name; std::vector<std::int64_t> subscripts; };
struct Variable { Identity identity; unsigned kind; double lower, upper; };
// terms contains (variable_id, coefficient); f(x) = constant + sum(coefficient * x[id]).
struct Linear { double constant; std::vector<std::pair<std::uint64_t, double>> terms; };
// OMMX equality: 1 = function == 0; 2 = function <= 0.
struct Constraint { Identity identity; unsigned equality; Linear function; };
// OMMX sense: 1 = minimize; 2 = maximize.
struct Instance { unsigned sense; std::vector<Variable> variables; Linear objective; std::vector<Constraint> constraints; };
