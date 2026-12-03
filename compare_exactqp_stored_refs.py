# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: main.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Compare validated IPOPT references with case_data and existing IBM caches."""
from pathlib import Path
import json
import numpy as np
from ablation_experiment import OUT, sha, write_json
from reference_exactqp_ipopt import reference_model_helpers


def main():
    ibm = Path("E:/ZZQ_python_script/QHDOPT_IBM/QHDOPT_IBM")
    sources = {2: ibm / "results/qlalm_local_20261102/reference_validation.json",
               3: ibm / "results/qlalm_3bus_r4_20261112/hybrid_table/reference.json"}
    rows = []
    helpers = reference_model_helpers()
    for bus in (2, 3, 5, 9, 14):
        reference = json.loads((OUT / "reference" / f"{bus}bus.json").read_text())
        row = dict(bus=bus, ipopt_cost=reference["objective"], stored_cost=reference["stored_cost"],
                   difference=reference["difference_to_stored"], source=f"case_data/{bus}bus-answer.txt")
        if bus in sources:
            raw = sources[bus].read_bytes()
            old = json.loads(raw)
            model = helpers.build_model(bus)
            helpers.apply_reference_voltage_bounds(model)
            x = np.asarray(old["reference_x"] if bus == 2 else old["x"])
            residual = float(np.linalg.norm(model.build_h_func()(x)))
            fun, _ = helpers._lambdify_scalar_and_grad(model._build_objective_expr(), model.variable_list)
            value = float(fun(x))
            assert residual < 1e-8
            np.testing.assert_allclose(value, old["objective"], rtol=1e-12, atol=1e-12)
            saved = OUT / "reference" / "stored_sources" / f"{bus}bus_ibm.json"
            saved.parent.mkdir(parents=True, exist_ok=True)
            with saved.open("xb") as stream: stream.write(raw)
            row.update(stored_cost=old["objective"], difference=reference["objective"]-old["objective"],
                       source=str(sources[bus]), source_sha256=sha(saved), native_stored_r2=residual)
        rows.append(row)
    write_json(OUT / "reference" / "stored_comparisons.json", rows, exclusive=True)
    lines = ["# Stored reference comparisons", "",
             "The primary reference JSON records case_data comparisons. Additional 2/3-bus stored references exist in the IBM repository; their saved full vectors were independently re-evaluated on the current native rectangular model. The IPOPT cost-gap denominator is unchanged.", "",
             "| Bus | IPOPT cost | Existing stored cost | IPOPT minus stored | Stored-vector native r2 |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        r2 = f"{r['native_stored_r2']:.3e}" if "native_stored_r2" in r else "rounded table only"
        lines.append(f"| {r['bus']} | {r['ipopt_cost']:.15g} | {r['stored_cost']:.15g} | {r['difference']:+.6e} | {r2} |")
    lines += ["", "Sources:"] + [f"- {r['bus']}-bus: `{r['source']}`" for r in rows]
    (OUT / "reference" / "STORED_COMPARISON.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__": main()
