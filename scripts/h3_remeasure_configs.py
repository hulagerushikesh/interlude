"""Write one remeasure config (R-010, D-033) for each stored config H3 step 1 reads.

Each new config is the stored one with a new name, run_kind exploratory, and
`source: {kind: remeasure, ...}` naming the stored file and its hash. Checkpoint
steps are kept, so every stored checkpoint is measured. Trains nothing.
Refuses to overwrite a config that already exists.

    uv run python scripts/h3_remeasure_configs.py
"""

from pathlib import Path

import yaml

from interlude.config import load_config

STORED = [
    "r2_early_n256", "r2_stage2g_n256", "h2_more_n256",
    "r2_early_n512", "r2_stage2g_n512",
    "r2_early_n1024", "r2_stage2g_n1024",
    "r2_early_n2048", "r2_stage2g_n2048",
    "c1_d16_n192", "h2_more_d16_n192",
    "c1_d16_n384", "c1_d16_n768", "c1_d16_n1536",
    "h2_conf_d16_n192", "h2_conf_d24_n160",
]  # fmt: skip

HEADER = (
    "# H3 (H3_PLAN.md; F-008; request R-010, D-033): the two low-noise reference\n"
    "# errors on every stored checkpoint of {stored}.\n"
    "# Written by scripts/h3_remeasure_configs.py. Exploratory. Trains nothing,\n"
    "# draws no samples; the stored run is only read.\n\n"
)


def main() -> None:
    for stored in STORED:
        path = Path("configs") / f"{stored}.yaml"
        target = Path("configs") / f"h3_rm_{stored}.yaml"
        if target.exists():
            raise FileExistsError(f"{target} exists; not overwriting")
        parent = load_config(path)
        raw = yaml.safe_load(path.read_text())
        raw["name"] = "h3-rm-" + stored.replace("_", "-")
        raw["run_kind"] = "exploratory"
        raw["source"] = {
            "kind": "remeasure",
            "config": str(path),
            "config_hash": parent.config_hash(),
        }
        target.write_text(
            HEADER.format(stored=path) + yaml.safe_dump(raw, sort_keys=False, width=100)
        )
        load_config(target)  # must validate
        print(target)


if __name__ == "__main__":
    main()
