import json
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parents[1] / "Multiscale_homogenization_composites.ipynb"
SECTION_TITLE = "Battery electrode microstructure workflow"


def _source(cell):
    return "".join(cell.get("source", []))


def test_battery_electrode_section_executes():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = notebook["cells"]

    section_index = next(
        (
            index
            for index, cell in enumerate(cells)
            if cell.get("cell_type") == "markdown" and SECTION_TITLE in _source(cell)
        ),
        None,
    )
    assert section_index is not None, f"Missing notebook section: {SECTION_TITLE}"

    code_cells = []
    for cell in cells[section_index + 1 :]:
        source = _source(cell)
        if cell.get("cell_type") == "markdown" and source.lstrip().startswith("## "):
            break
        if cell.get("cell_type") == "code":
            code_cells.append(source)

    assert code_cells, "Battery section should include executable code cells"

    namespace = {}
    for source in code_cells:
        exec(compile(source, str(NOTEBOOK), "exec"), namespace)

    result = namespace.get("battery_results")
    assert result is not None, "Battery workflow should expose battery_results"
    assert result.get("solver_backend") == "pumapy_finite_volume"

    assert 0.20 < result["porosity"] < 0.70
    assert 0.0 <= result["connected_pore_fraction"] <= 1.0

    for key in ("D_eff", "kappa_eff", "sigma_eff", "lambda_eff", "tortuosity"):
        assert key in result, f"Missing result field: {key}"
        values = result[key]
        assert set(values) == {"x", "y", "z"}
        assert all(value >= 0 for value in values.values())

    assert all(value >= 1 for value in result["tortuosity"].values())

    fields = namespace.get("battery_puma_fields")
    assert fields is not None, "PUMA finite-volume solves should expose battery_puma_fields"
    assert "thermal_z" in fields
    assert "electronic_z" in fields
    assert "tortuosity_z" in fields


if __name__ == "__main__":
    test_battery_electrode_section_executes()
