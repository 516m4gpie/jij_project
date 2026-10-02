"""Provided terminal output for Python and the C++ bridge; no algorithm changes needed."""
from collections import Counter
from itertools import islice
import sys
from ommx.v1 import DecisionVariable

PREVIEW_TERMS = 6


def label(item):
    name = item.name or f"id={item.id}"
    indices = ",".join(str(i) for i in item.subscripts)
    return f"{name}[{indices}]" if indices else name


def expression_preview(function, variables):
    if function.degree() > 1:
        return f"[nonlinear expression, degree {function.degree()}; inspect the original model]"
    terms = function.linear_terms
    text = f"{function.constant_term:g}"
    for variable_id, coefficient in islice(terms.items(), PREVIEW_TERMS):
        text += f" {coefficient:+g}*{label(variables[variable_id])}"
    if len(terms) > PREVIEW_TERMS:
        text += f" ... [{len(terms) - PREVIEW_TERMS} terms omitted]"
    return text


def print_model(instance, filename):
    """Print bounded equation previews; solve() still receives the COMPLETE model."""
    raw = instance.raw
    variables = {v.id: v for v in raw.decision_variables}
    constraints = raw.constraints
    families = {}
    for constraint in constraints:
        name = constraint.name or "(unnamed)"
        count, example = families.get(name, (0, constraint))
        # Prefer a row with variables, e.g. skip empty review windows with only 0 <= 0.
        if example.function.degree() == 0 and constraint.function.degree() > 0:
            example = constraint
        families[name] = (count + 1, example)
    kinds = Counter(int(v.kind) for v in variables.values())
    kind_names = {int(kind): name for kind, name in [
        (DecisionVariable.BINARY, "binary"), (DecisionVariable.INTEGER, "integer"),
        (DecisionVariable.CONTINUOUS, "continuous"), (DecisionVariable.SEMI_INTEGER, "semi-integer"),
        (DecisionVariable.SEMI_CONTINUOUS, "semi-continuous"),
    ]}
    lines = [f"\nModel: {filename}",
             f"Variables: {len(variables)} (" + ", ".join(f"{kind_names.get(k, str(k))}: {n}" for k, n in sorted(kinds.items())) + ")",
             f"Constraints: {len(constraints)} (equalities: {sum(int(c.equality) == 1 for c in constraints)}, "
             f"inequalities: {sum(int(c.equality) == 2 for c in constraints)})",
             "Variable examples (original IDs and bounds):"]
    for variable in islice(variables.values(), 5):
        lines.append(f"  {label(variable)}: id={variable.id}, bounds=[{variable.bound.lower:g}, {variable.bound.upper:g}]")
    sense = "minimize" if int(raw.sense) == 1 else "maximize"
    lines += [f"Objective: {sense}",
              f"  Expression preview: {expression_preview(raw.objective, variables)}",
              f"  Linear terms: {len(raw.objective.linear_terms)}; constant: {raw.objective.constant_term:g}",
              "Constraint families (one equation preview per family):"]
    for name, (count, example) in sorted(families.items()):
        relation = "==" if int(example.equality) == 1 else "<="
        lines += [f"  {name}: {count} rows",
                  f"    {label(example)} (id={example.id}): {expression_preview(example.function, variables)} {relation} 0"]
    lines += ["Previews show at most 6 terms per expression. solve() receives every term.",
              "Calling your solve() function ..."]
    print("\n".join(lines), file=sys.stderr, flush=True)


def print_result(summary):
    print("\nResult (evaluated by OMMX):", file=sys.stderr)
    print(f"  Feasible: {str(summary['feasible']).lower()}", file=sys.stderr)
    suffix = "" if summary["feasible"] else " (infeasible assignment; not a valid scheduling cost)"
    print(f"  Objective: {summary['objective']:g}{suffix}", file=sys.stderr)
    print(f"  Violated constraints: {summary['violated_constraints']}", file=sys.stderr)
    for example in summary["violation_examples"]:
        print(f"    {example['name']}{example['subscripts']}: f(x) = {example['value']:g}", file=sys.stderr)
    print(f"  Saved Solution: {summary['result_artifact']}", file=sys.stderr, flush=True)
