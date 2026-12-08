"""The ScaleLab console's workflows: one catalogue that the page, the live server and the
recorder share. Each workflow is a short sequence of real `scalelab` commands. A parameter
takes only the values listed here, so the server never runs text a browser sent: it looks the
values up and builds the arguments itself.

    python demo/console/workflows.py   # writes demo/console/data/workflows.json for the page
"""

import json
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMIT = "0413a34f"  # the code the 90 public runs were made with
SIZES = ("m1", "m2", "m3", "m4", "m5")
HASHES = {  # config hash of each size's runs, per algorithm (write-up 2, Reproduce)
    "grpo": (
        "04568b9187309a00",
        "a2f03ca3586f3bd7",
        "f18c79f8cdc97d83",
        "c885be542cd1b57b",
        "5b7f83e07935b6fa",
    ),
    "dapo": (
        "9e52d8444af3da4a",
        "fda59e83fa576a05",
        "d6fcb97580964ec2",
        "9f1a8171ddc6e4f5",
        "bc652cd7a72d1ce9",
    ),
    "rloo": (
        "f2f88fb691139ca0",
        "c39204b198630d96",
        "97142389552b13c6",
        "e0614bfb878c6916",
        "5edf25932bb11f3a",
    ),
}
ALGOS = {"grpo": "GRPO", "dapo": "DAPO-style", "rloo": "RLOO"}

# A token is a plain string, or {"ids": algo, "upto": k}: the k smallest sizes' runs of that
# algorithm, seeds 0-4. "{name}" in a string is a parameter's value; "{ws}" is the lab's warm
# start (the server finds it in the lab's registry).
LAB_RL = ["configs/experiments/rl.yaml", "rl.from_run={ws}", "task.ops=*", "task.difficulties=[2]"]

WORKFLOWS = [
    # --- the lab: small runs on this computer's CPU, minutes each ---------------------------
    {
        "id": "warmstart",
        "home": "lab",
        "group": "lab",
        "streams": True,
        "params": [],
        "steps": [
            [
                "run",
                "configs/experiments/warmstart.yaml",
                "warm_start.tokens=1000000",
                "task.difficulties=[2]",
            ]
        ],
    },
    {
        "id": "grade",
        "home": "lab",
        "group": "lab",
        "needs": "ws",
        "params": [],
        "steps": [["grade", "{ws}"]],
    },
    {
        "id": "calibrate",
        "home": "lab",
        "group": "lab",
        "params": [],
        "steps": [
            ["bench", "--hardware", "cpu", "--models", "ladder_s/m1"],
            ["cost", "calibrate", "--hardware", "cpu"],
        ],
    },
    {
        "id": "predict",
        "home": "lab",
        "group": "lab",
        "needs": "ws",
        "params": [{"id": "algo", "options": ["grpo", "dapo", "rloo"]}],
        "steps": [
            [
                "cost",
                "predict",
                "--hardware",
                "cpu",
                *LAB_RL,
                "rl.max_steps=20",
                "eval.every=10",
                "algo={algo}",
            ]
        ],
    },
    {
        "id": "rl",
        "home": "lab",
        "group": "lab",
        "needs": "ws",
        "streams": True,
        "params": [{"id": "algo", "options": ["grpo", "dapo", "rloo"]}],
        "steps": [["run", *LAB_RL, "rl.max_steps=20", "eval.every=10", "algo={algo}"]],
    },
    {
        "id": "validate",
        "home": "lab",
        "group": "lab",
        "params": [],
        "steps": [["cost", "validate", "--hardware", "cpu"]],
    },
    {
        "id": "gains",
        "home": "lab",
        "group": "lab",
        "params": [],
        "steps": [["report", "gains"]],
    },
    {
        "id": "change",
        "home": "lab",
        "group": "lab",
        "params": [],
        "steps": [
            [
                "cost",
                "compare",
                "--hardware",
                "cpu",
                "configs/experiments/warmstart.yaml",
                "task.difficulties=[2,3,4,5]",
                "--change",
                "padding-cut",
            ],
            [
                "cost",
                "measure",
                "--hardware",
                "cpu",
                "configs/experiments/warmstart.yaml",
                "task.difficulties=[2,3,4,5]",
                "--change",
                "padding-cut",
            ],
        ],
    },
    {
        "id": "collapse",
        "home": "lab",
        "group": "lab",
        "needs": "ws",
        "streams": True,
        "params": [],
        "steps": [
            [
                "run",
                *LAB_RL,
                "rl.max_steps=25",
                "eval.every=100",
                "rl.lr=0.05",
                "rl.prompts_per_step=16",
            ]
        ],
    },
    # --- the evidence: analyses of the 90 public T4 runs, seconds each ----------------------
    {
        "id": "versus",
        "home": "dataset",
        "group": "data",
        "params": [
            {"id": "other", "options": ["dapo", "rloo"]},
            {"id": "at", "options": ["flops", "samples"]},
        ],
        "steps": [
            [
                "versus",
                {"ids": "grpo", "upto": 5},
                "--against",
                {"ids": "{other}", "upto": 5},
                "--at",
                "{at}",
            ]
        ],
    },
    {
        "id": "joint",
        "home": "dataset",
        "group": "data",
        "params": [{"id": "algo", "options": ["grpo", "dapo", "rloo"]}],
        "steps": [["joint", {"ids": "{algo}", "upto": 5}]],
    },
    {
        "id": "backtest",
        "home": "dataset",
        "group": "data",
        "params": [
            {"id": "algo", "options": ["grpo", "dapo", "rloo"]},
            {"id": "hide", "options": ["m5", "m4"]},
        ],
        "steps": [["backtest", {"ids": "{algo}", "upto": "{hide}"}]],
    },
    {
        "id": "power",
        "home": "dataset",
        "group": "data",
        "params": [{"id": "algo", "options": ["grpo", "dapo", "rloo"]}],
        "steps": [["power", {"ids": "{algo}", "upto": 5}]],
    },
]
BY_ID = {w["id"]: w for w in WORKFLOWS}


def fill(text: str, values: dict[str, str]) -> str:
    for name, value in values.items():
        text = text.replace("{" + name + "}", value)
    return text


def check(workflow: dict, values: dict[str, str]) -> dict[str, str]:
    """The workflow's parameters, each one of its listed options; refuses anything else."""
    chosen = {}
    for param in workflow["params"]:
        value = values.get(param["id"], param["options"][0])
        if value not in param["options"]:
            raise ValueError(f"{param['id']} must be one of {param['options']}")
        chosen[param["id"]] = value
    return chosen


def upto(token: dict, values: dict[str, str]) -> int:
    k = token["upto"]
    if isinstance(k, str):  # hide m5: fit m1-m4 and predict m5, so the runs of m1-m5
        k = {"m5": 5, "m4": 4}[fill(k, values)]
    return k


def argv(step: list, values: dict[str, str], ws: str = "") -> list[str]:
    """One step's arguments after `scalelab`."""
    out: list[str] = []
    for token in step:
        if isinstance(token, dict):
            algo = fill(token["ids"], values)
            out += [
                f"{h}-s{s}-{COMMIT}" for h in HASHES[algo][: upto(token, values)] for s in range(5)
            ]
        else:
            out.append(fill(fill(token, values), {"ws": ws}))
    return out


def shown(step: list, values: dict[str, str], ws: str = "$WS") -> str:
    """The same step as a person would type it in zsh (quoted, ids in brace form)."""
    words = ["uv", "run", "scalelab"]
    for token in step:
        if isinstance(token, dict):
            hashes = HASHES[fill(token["ids"], values)][: upto(token, values)]
            words.append("{" + ",".join(hashes) + "}-s{0..4}-" + COMMIT)
        else:
            word = fill(fill(token, values), {"ws": ws})
            words.append(f"'{word}'" if any(c in word for c in "*[]") else word)
    return " ".join(words)


def shown_ps(step: list, values: dict[str, str], ws: str = "$WS") -> str:
    """The same step for Windows PowerShell: run ids written out (no brace expansion there)."""
    words = ["uv", "run", "scalelab"]
    for token in step:
        if isinstance(token, dict):
            words += argv([token], values)
        else:
            word = fill(fill(token, values), {"ws": ws})
            words.append(f"'{word}'" if any(c in word for c in "*[],{}") else word)
    return " ".join(words)


def combos(workflow: dict):
    """Every choice of the workflow's parameters."""
    names = [p["id"] for p in workflow["params"]]
    for values in product(*(p["options"] for p in workflow["params"])):
        yield dict(zip(names, values, strict=True))


def key(workflow: dict, values: dict[str, str]) -> str:
    return workflow["id"] + "".join(f"|{k}={values[k]}" for k in sorted(values))


if __name__ == "__main__":
    out = HERE / "data" / "workflows.json"
    out.parent.mkdir(exist_ok=True)
    page = []
    for w in WORKFLOWS:
        page.append(
            {
                "id": w["id"],
                "home": w["home"],
                "group": w["group"],
                "needs": w.get("needs"),
                "streams": w.get("streams", False),
                "params": w["params"],
                "commands": {key(w, v): [shown(step, v) for step in w["steps"]] for v in combos(w)},
                "commandsPS": {
                    key(w, v): [shown_ps(step, v) for step in w["steps"]] for v in combos(w)
                },
            }
        )
    out.write_text(json.dumps(page, indent=1, ensure_ascii=False))
    print("wrote", out)
