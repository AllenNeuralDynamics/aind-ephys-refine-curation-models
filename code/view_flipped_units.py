"""Open the SpikeInterface GUI on the flipped units of one probe listed in units_flipped.json.

Without --probe, list the available probes. With --probe (an index from that list or an analyzer S3 path), load the
analyzer, keep only its flipped units, add the human / <family>_default / <family>_tuned labels as unit-table
columns, and launch the GUI. Needs spikeinterface-gui (pip install spikeinterface-gui).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import spikeinterface as si

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--flipped-file", default=Path(__file__).parent.parent / "results" / "unitrefine" / "units_flipped.json",
    help="Path to units_flipped.json (unitrefine or bombcell). Default: ../results/unitrefine/units_flipped.json",
)
parser.add_argument("--probe", default=None, help="Index from the listing, or the analyzer S3 path")
parser.add_argument("--mode", default="desktop", choices=["desktop", "web"], help="spikeinterface-gui mode")


def main():
    args = parser.parse_args()
    units_flipped = json.loads(Path(args.flipped_file).read_text())
    paths = list(units_flipped)

    if args.probe is None:
        for index, path in enumerate(paths):
            print(f"{index:3d}  {len(units_flipped[path]):4d} flipped units  {path}")
        return

    path = paths[int(args.probe)] if args.probe.isdigit() else args.probe
    if path not in units_flipped:
        raise SystemExit(f"{path} is not in {args.flipped_file}. Run without --probe to list the entries.")
    entries = {entry["unit_id"]: entry for entry in units_flipped[path]}

    from spikeinterface_gui import run_mainwindow

    print(f"Loading {path} ({len(entries)} flipped units)")
    analyzer = si.load(path, lazy=True).select_units(list(entries))
    label_columns = [column for column in next(iter(entries.values())) if column != "unit_id"]
    extra_unit_properties = {
        column: np.array([entries[unit_id][column] for unit_id in analyzer.unit_ids]) for column in label_columns
    }
    tuned_column = next(column for column in label_columns if column.endswith("_tuned"))
    # a flipped unit is fixed when the retrained label now matches the curator, broken otherwise
    extra_unit_properties["fixed_by_retrain"] = extra_unit_properties[tuned_column] == extra_unit_properties["human"]
    run_mainwindow(
        analyzer, mode=args.mode, with_traces=analyzer.has_recording(), extra_unit_properties=extra_unit_properties
    )


if __name__ == "__main__":
    main()
