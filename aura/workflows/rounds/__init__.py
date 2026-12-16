"""Advance a resumable round from world construction to checkpoint selection.

Each transition persists its inputs and outputs so a pause can resume without
repeating completed work. The selected adapter seeds the next round.
"""
from __future__ import annotations

import json
import logging
from copy import deepcopy
from pathlib import Path

from ...core import Store, artifact, file_lock, identifier, initial_state, now, read, require, seal, sealed, verify, write
from ...core.paths import data_root, rounds_root

STAGES = ("WORLD", "DESIGN", "PREVIEW", "PILOT", "BULK", "EXPORT", "DATASET", "TRAIN", "EVALUATE",
          "SELECT", "FEEDBACK", "DONE")
SPLITS = ("train", "test")
# A review call that produced no quality verdict. It must never be
# reported as a defect of the artifact: there is nothing to fix, only a service to retry.
REVIEW_TECHNICAL = ("FAILED", "UNCERTAIN")
ROUND_SCHEMA = "worldharness-round-v1"


def selection_rows(ranking):
    return [{"label": f"epoch {e['epoch']}: quality {e.get('score')}, P10 {e.get('p10')}, "
                      f"scored {e.get('scored', 0)}/{e['cases']}", "epoch": e["epoch"], "score": e.get("score"),
             "cases": e["cases"], "complete": e["complete"]} for e in ranking["epochs"]] + \
        [{"label": "ranking", "ranking": ranking["ranking"], "best": ranking["best"],
          "sha256": ranking["sha256"]}]


class Round:
    def __init__(self, round_id_or_path):
        path = Path(round_id_or_path)
        self.root = path if path.is_absolute() else rounds_root() / str(round_id_or_path)
        self.store = Store(self.root, config="round.json")
        self.config = self.store.config

    # -------------------------------------------------------------- state
    def state(self):
        return self.store.snapshot()

    def delivery(self):
        from .delivery import progress
        train = self.run("train")
        return progress(train, train.store.snapshot(), self.config["design"]["train"])

    def status(self):
        state = self.state()
        runs = {}
        for split, run_id in state.get("runs", {}).items():
            run = self.run(split)
            runs[split] = {"id": run_id, "phase": run.phase(), **run.status()}
        if "train" in runs and self.config.get("delivery"):
            runs["train"]["delivery"] = self.delivery()
        return {"round": self.config["id"], "scene": state.get("scene"), "stage": state["stage"],
                "waiting": state.get("waiting"), "blocked": state.get("blocked"),
                "gates": {k: v.get("decision") for k, v in state["gates"].items()}, "runs": runs,
                "outputs": state.get("outputs", {}), "history": state["history"][-8:]}

    def _set(self, stage, *, waiting=None, blocked=None, **details):
        with self.store.transaction() as state:
            if state["stage"] != stage:
                state["history"].append({"stage": state["stage"], "left_at": now()})
            state.update(stage=stage, waiting=waiting, blocked=blocked, updated_at=now())
            state.setdefault("outputs", {}).update(details)
            Store.event(state, "STAGE", stage=stage, waiting=waiting, blocked=blocked)
        return self.status()

    def _wait(self, text):
        return self._set(self.state()["stage"], waiting=text)

    def _block(self, text):
        return self._set(self.state()["stage"], blocked=text)

    # The repair-loop states that mean "a human decides now", and how the block words each. A
    # technical failure is a service problem, not a defect of the proxy,
    # so it never reads as one.
    REPAIR_STOP_TEXT = {
        "CAPPED": "still rejected after the repair cap",
        "UNCHANGED": "the repair changed nothing",
        "CPU_CHECK_FAILED": "the re-rendered proxy failed its own CPU check",
        "BLOCKED": "no quality verdict (a technical failure, not a defect of the proxy; "
                   "`aw run recover` and retry)",
    }

    def _preview_repair_block(self, run, stuck):
        """The block at the repair cap: one line per case, naming its state and failing checks.

        The user decides at the cap, so the message has to carry what the decision needs: which
        case, why the loop stopped there, which checks the reviewer named, and how many repair
        rounds were spent. The per-case details are read back from the run, where each review round
        was recorded.
        """
        details = run.input_review_failures(sorted(stuck))
        lines = []
        for case_id, state in sorted(stuck.items()):
            entry = details.get(case_id, {})
            checks = ", ".join(entry.get("failing_checks") or []) or "none named by the reviewer"
            reason = self.REPAIR_STOP_TEXT.get(state, state)
            lines.append(f"{case_id}: {reason} after {entry.get('round', 1)} INPUT review "
                         f"round(s) (failing checks: {checks})")
        return ("preview proxy repair did not produce a passing proxy within "
                f"{run.proxy_repair_budget()} repair round(s): " + "; ".join(lines) +
                " — the automatic loop is done; hand this to the user with these checks, or revise "
                "the world/a case and create a new round. Every review stays on the record, and the "
                "number of repair rounds spent is under each case's `proxy_repairs`")

    # ------------------------------------------------------------ objects
    def run(self, split):
        from ..video import Run
        return Run(self.state()["runs"][split])

    def scene_ref(self):
        state = self.state()
        return state.get("scene_path") or self.config["scene"]

    def plan(self):
        return sealed(read(self.root / "plan.json"))

    # -------------------------------------------------------------- gates
    def _standards_table(self):
        """The review standards the user confirms at the preview gate.

        The counts and rules the reviewers will apply come from the scene, so the gate shows
        them rather than only the pictures. Each row says whether it was derived automatically
        or written by hand for this scene, because that is the part a user can correct.
        """
        from ...scene import load
        from ...review.structures import Structures
        scene = load(self.scene_ref())
        semantics = scene.semantics.get("salient_structures", [])
        rows = []
        for structure in Structures(semantics):
            if not structure["parts"]:
                # A structure traced as whole instances (the program-built scenes) counts by
                # its own number, so the table still says what a review will check.
                raw = next((s for s in semantics if s["id"] == structure["id"]), {})
                rows.append({"structure": structure["id"], "part": structure["label"],
                             "count": raw.get("count"), "requirement": "instances", "source": "auto"})
            for part in structure["parts"]:
                rows.append({"structure": structure["id"], "part": part["part"],
                             "count": part["count"], "requirement": part["requirement"],
                             "source": "auto"})
            for region in structure["open_regions"]:
                rows.append({"structure": structure["id"], "part": f"must stay empty: {region}",
                             "count": None, "requirement": "none", "source": "auto"})
            for other in structure["distinguish_from"]:
                rows.append({"structure": structure["id"], "part": f"not to be confused with {other}",
                             "count": None, "requirement": "none", "source": "auto"})
        for check, value in sorted(scene.review.get("checks", {}).items()):
            rows.append({"structure": check, "part": value.get("text", ""), "count": None,
                         "requirement": "scene check", "source": "hand"})
        return rows

    def _preview_rows(self):
        rows = []
        world_build = self.state().get("world_build")
        if world_build:
            from ..world import open_build
            build = open_build(world_build)
            rev = build.root / "revisions" / build.store.snapshot()["accepted"]
            for name, label in (("compare.png", "GT vs static proxy (GT camera)"), ("overview.png", "overview"),
                                ("views.png", "views away from the GT camera")):
                if (rev / name).exists():
                    rows.append({"label": label, "media": [{"kind": "image", "path": str(rev / name)}],
                                 "sha256": artifact(rev / name)["sha256"]})
        run = self.run("train")
        state = run.store.snapshot()
        for case_id in self.plan()["preview_cases"]:
            row = state["cases"][case_id]
            case = run.case(case_id)
            rows.append({"case_id": case_id, "label": f"{case_id} · {case['kind']} · {case['title']} · {row['status']}",
                         "status": row["status"], "proxy": row["bindings"]["proxy"],
                         "media": [{"kind": "video", "path": str(run.root / row["bindings"]["proxy"]["path"])}]})
        return rows

    def _preview_extra(self):
        """The review standards table, as the HTML block shown beside the preview proxies."""
        import html
        rows = self._standards_table()
        if not rows:
            return ""
        cells = "".join(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                html.escape(r["structure"]), html.escape(r["part"]),
                "" if r["count"] is None else r["count"], html.escape(r["requirement"]),
                "hand-written" if r["source"] == "hand" else "derived")
            for r in rows)
        return ("<h2>Review standards to confirm</h2>"
                "<p>Reviews count and check exactly this. Confirm the numbers and the hand-written rows; "
                "a change is a new presentation.</p>"
                "<table><tr><th>structure</th><th>part or rule</th><th>count</th><th>requirement</th>"
                f"<th>source</th></tr>{cells}</table>")

    def _select_rows(self):
        ranking = sealed(read(self.root / "evaluation" / "ranking.json"))
        return selection_rows(ranking)

    def present(self, gate):
        from ..video.gates import record_presentation
        require(gate in ("preview", "select"), "Round gates are preview and select (pilot gates are per run)")
        rows = self._preview_rows() if gate == "preview" else self._select_rows()
        if gate == "preview":
            require(all(r.get("status", "PROXY_READY") in ("PROXY_READY", "PROXY_REWORK") for r in rows),
                    "Render the preview proxies first")
        extra = self._preview_extra() if gate == "preview" else ""
        return record_presentation(self, gate, rows, title=f"{gate} gate · round {self.config['id']}", extra=extra)

    def decide(self, gate, *, decision, actor, evidence, selection=None):
        from ..video.gates import record_decision
        rows = self._preview_rows() if gate == "preview" else self._select_rows()
        if gate == "select":
            state = self.state()
            require(state["stage"] == "SELECT" and not state["gates"].get(gate, {}).get("record"),
                    "Checkpoint selection is closed for this round")
        if gate == "select" and decision == "APPROVE":
            ranking = sealed(read(self.root / "evaluation" / "ranking.json"))
            selection = ranking["best"] if selection is None else int(selection)
            selected = next((e for e in ranking["epochs"] if e["epoch"] == selection and e["complete"]), None)
            require(selected, f"Epoch {selection} was not fully evaluated")
            if self.config.get("automation", {}).get("max_rounds", 1) > 1:
                require(selected.get("checkpoint"),
                        "Continuation needs a trained adapter. Choose an adapter epoch with --selection.")
        record = record_decision(self, gate, rows, decision=decision, actor=actor, evidence=evidence,
                                 selection=selection)
        if gate == "preview" and decision == "APPROVE":
            for split in self.state().get("runs", {}):
                self.run(split).bind_release("preview", record, source=f"round {self.config['id']}")
            if self.state().get("world_build"):
                from ..world import open_build
                build = open_build(self.state()["world_build"])
                with build.store.transaction() as state:
                    state["preview_decision"] = {**state.get("preview_decision", {}),
                                                  "round": self.config["id"], "sha256": record["sha256"]}
                target = build.promote(actor=actor)
                with self.store.transaction() as state:
                    state["scene_path"] = build.config["scene_id"]       # later runs freeze from output/scenes/<id>/
                    state.setdefault("outputs", {})["promoted_scene"] = str(target)
        return record

    def released(self, gate):
        return self.state()["gates"].get(gate, {}).get("decision") == "APPROVE"

    # ------------------------------------------------------------ advance
    def advance(self, *, providers, agents, max_steps=200, slots=None, providers_path=None):
        """Every automatic step up to the next gate / authorization / block."""
        with file_lock(self.root / ".advance.lock", blocking=False):
            try:
                return self._advance(providers, agents, max_steps, slots, providers_path)
            finally:
                self._publish_report()

    def _publish_report(self, *, experiment=None):
        """A missing report asset must never interrupt production or change a gate."""
        try:
            from ...reporting import publish_round
            report = publish_round(self, automatic=True, experiment=experiment)
            for warning in (report or {}).get("warnings", []):
                logging.getLogger(__name__).warning("Incomplete round report: %s", warning)
        except Exception as error:
            logging.getLogger(__name__).warning("Could not refresh the round report: %s", error)

    def _advance(self, providers, agents, max_steps, slots, providers_path):
        if not slots and self.config.get("mode") != "fixture":
            slots = [f"gpu:{gpu}" for gpu in self.config.get("resources", {}).get("video_gpus", [])]
        for _ in range(max_steps):
            stage = self.state()["stage"]
            if stage == "DONE" and self.config.get("automation", {}).get("max_rounds", 1) > 1:
                from .automation import follow
                # The continuation may run for hours before advance returns.
                self._publish_report()
                return follow(self, providers, agents)
            if (stage in ("PILOT", "BULK") and not slots and self.config.get("mode") != "fixture"
                    and providers.get("video", {}).get("kind") == "h3"):
                return self._wait("Set resources.video_gpus at creation or resume with --slots gpu:ID")
            step = getattr(self, f"_stage_{stage.lower()}", None)
            if step is None:
                return self.status()
            result = step(providers=providers, agents=agents, slots=slots, providers_path=providers_path)
            if result is not None:          # stopped: gate, authorization or block
                return result
        return self.status()

    # -------------------------------------------------------------- stages
    def _stage_world(self, *, providers, agents, **_):
        from ..world import open_build
        state = self.state()
        cfg = self.config["world"]
        if not state.get("world_build"):
            build_id = f"{self.config['id']}-world"
            from ..world.loop import create_program_build
            create_program_build(build_id, scene_id=cfg["scene_id"], image=cfg.get("image"), prompt=cfg.get("prompt"),
                                 notes=cfg.get("notes", ""), proxy=cfg.get("proxy"), budgets=cfg.get("budgets"),
                                 agents={k: agents[k] for k in ("builder",) if k in agents},
                                 design=cfg.get("design"), camera_reach=cfg.get("camera_reach"),
                                 references=cfg.get("references", True), review=cfg.get("review", False),
                                 npc_request=cfg.get("npc_request"))
            with self.store.transaction() as s:
                s["world_build"] = build_id
        build = open_build(self.state()["world_build"])
        status = build.advance(providers=providers, agents=agents)
        if status["stage"] == "NPC_SETUP":
            asked = " ".join(status.get("npc_questions") or [])
            return self._wait(f"{asked} Run aw world configure-npcs {build.config['id']} --npc-request FILE")
        if status["stage"] != "READY":
            return self._block(f"world build {status['stage']}: {status.get('waiting')}")
        from ..world.visual_preview import approved
        try:
            presentation = build.present_preview()
        except Exception as error:
            return self._wait("world visual preview export needs attention: " + str(error))
        if not approved(build):
            return self._wait("user visual confirmation: " + presentation["page"]["path"] +
                              "; import actual feedback with aw world decide " + build.config["id"])
        with self.store.transaction() as s:
            s["scene_path"] = str(build.accepted_scene())
            s["scene"] = cfg["scene_id"]
        self._set("DESIGN")

    def _stage_design(self, *, providers, agents, slots=None, **_):
        from ..video import Run, create, run_exists
        from ..video.imported import adopt
        from .delivery import BatchBlocked, initial_plan
        if not (self.root / "plan.json").exists():
            try:
                plan = initial_plan(self, providers=providers, agents=agents, slots=slots)
            except BatchBlocked as error:
                return self._block(str(error))
            write(self.root / "plan.json", plan)
        plan = self.plan()
        from ...scene.design import subset
        runs = {}
        for index, split in enumerate(SPLITS):
            if not plan["splits"].get(split):
                continue
            run_id = f"{self.config['id']}-{split}"
            sub = subset(plan, split)
            sub["split"] = split
            if split == "train":
                sub["preview_cases"] = plan["preview_cases"]
            cfg = {**{k: self.config[k] for k in ("renderer", "renderers", "input_policy", "seed", "agents",
                                                  "input_strategy", "reference_policy")
                      if k in self.config},
                   "budgets": self.config.get("budgets", {}).get(split, self.config.get("budgets", {})),
                   "release": "round_preview", "split": split, "source_round": self.config["sha256"]}
            if split == "train":
                cfg["train_target"] = self.config["design"]["train"]
            if not run_exists(run_id):
                create(run_id, scene_id=self.scene_ref(), plan=sub, profile=self.config["profile"], round_config=cfg,
                       mode=self.config.get("mode", "production"),
                       providers=providers_for(self.config, split, providers))
            run = Run(run_id)
            require(run.config["round"].get("source_round") == self.config["sha256"], "Run ID already in use")
            for item in plan["groups"][index]["items"]:
                adopt(run, verify(item["handoff"]))
            runs[split] = run_id
        with self.store.transaction() as s:
            s["runs"] = runs
        self._set("PREVIEW")

    def _automatic(self, gate):
        return self.config.get("automation", {}).get(gate) == "auto"

    def _release(self, target, gate):
        target.decide(gate, decision="APPROVE", actor="automation",
                      evidence=f"automation.{gate}=auto in round {self.config['id']} ({self.config['sha256']})")

    def _stage_preview(self, *, agents=None, slots=None, **_):
        run = self.run("train")
        preview = self.plan()["preview_cases"]
        state = run.store.snapshot()
        require(all(state["cases"][cid]["status"] == "PROXY_READY" for cid in preview),
                "Preview requires checked batch proxies")
        # Review previews before release. A technical failure blocks without a quality verdict.
        if self._automatic("preview") and run.config["policy"].get("input_checks"):
            require(agents and agents.get("reviewer"), "Automatic preview requires the independent reviewer")
        if agents and run.config["policy"].get("input_checks"):
            verdicts = run.input_reviews(preview, agents["reviewer"])
            failed = {c: v for c, v in verdicts.items() if v in REVIEW_TECHNICAL}
            if failed:
                return self._block("preview INPUT review could not be completed (no quality verdict): "
                                   + json.dumps(failed) + " — a technical failure, not a defect of the "
                                   "proxy; `aw run recover` and inspect the call evidence, then retry "
                                   "or hand this to the user")
            pending = sorted(c for c, v in verdicts.items() if v not in ("PASS", "SUBMITTED"))
            if pending:
                # Re-render and review rejected cases within the frozen repair budget.
                outcomes = run.repair_input_reviews(pending, agents["reviewer"])
                stuck = {c: s for c, s in outcomes.items() if s != "PASS"}
                if stuck:
                    return self._block(self._preview_repair_block(run, stuck))
        gate = self.state()["gates"].get("preview", {})
        if gate.get("decision") == "REJECT":
            return self._block("preview rejected: revise the world or the plan, then create a new round")
        if not self.released("preview"):
            if not gate.get("presentation"):
                self.present("preview")
            if not self._automatic("preview"):
                return self._wait("user decision on the preview: aw round decide <id> --gate preview")
            checked = run.store.snapshot()["cases"]
            if any(checked[cid]["status"] != "PROXY_READY" for cid in preview):
                return self._block("Preview proxy checks must pass before automatic release")
            self._release(self, "preview")
        self._set("PILOT")

    def _produce_split(self, split, providers, agents, slots, providers_path):
        from .produce import produce
        run = self.run(split)
        return produce(run, providers_for(self.config, split, providers), agents,
                       slots=slots, providers_path=providers_path, resources=self.config.get("resources", {}))

    def _technical_wait(self, split):
        """A production stage that cannot move because technical retries are used up waits for the user."""
        from ..video.images import technical_failures
        run = self.run(split)
        pending = technical_failures(run)
        if not pending["pending"]:
            return None
        counts = ", ".join(f"{k} {v}" for k, v in sorted(pending["counts"].items()))
        return self._wait(f"{split}: {len(pending['pending'])} reviews/IMAGE sends failed technically with their "
                          f"retries used up ({counts}; cases {pending['cases']}). Show them with "
                          f"`aw run technical-failures {run.config['id']}`, then decide with the user's words: "
                          f"`aw run technical-failures {run.config['id']} --decide retry|mark --cases ... "
                          "--actor <who> --evidence \"<decision text>\"`")

    def _stage_pilot(self, *, providers, agents, slots=None, providers_path=None, **_):
        run = self.run("train")
        while run.phase() == "pilot":
            if not self._produce_split("train", providers, agents, slots, providers_path):
                return self._technical_wait("train") or self._block(f"Pilot stalled: {run.status()['cases']}")
        if run.phase() == "pilot_gate":
            gate = run.store.snapshot()["gates"].get("pilot", {})
            if gate.get("decision") == "REJECT":
                return self._block("Pilot rejected")
            if not gate.get("presentation"):
                run.present("pilot")
            if not self._automatic("pilot"):
                return self._wait(f"Review pilot videos with aw run decide {run.config['id']} --gate pilot")
            self._release(run, "pilot")
        self._set("BULK")
        # Keep the pilot available while the larger batch is generating.
        self._publish_report()

    def _stage_bulk(self, *, providers, agents, slots=None, providers_path=None, **_):
        from .delivery import BatchBlocked, deliver
        try:
            return deliver(self, self.run("train"),
                           lambda: self._produce_split("train", providers, agents, slots, providers_path),
                           providers=providers, agents=agents, slots=slots)
        except BatchBlocked as error:
            return self._block(str(error))

    def _stage_export(self, **_):
        outputs = {}
        runs = self.state()["runs"]
        export_id = self.config.get("export_id", "final")
        if "train" in runs:
            run = self.run("train")
            if export_id not in run.store.snapshot()["adopted"]:
                if self.config.get("delivery"):
                    require(len(run._adopted(run.store.snapshot())) == self.config["design"]["train"],
                            "Accepted count changed before export")
                run.export(export_id, actor="coordinator")
            if self.config.get("delivery"):
                count = run.store.snapshot()["adopted"][export_id]["count"]
                require(count == self.config["design"]["train"], "Export does not meet the accepted pair target")
            outputs["train_export"] = str(run.root / "exports" / export_id / "manifest.json")
        if "test" in runs:
            run = self.run("test")
            if export_id not in run.store.snapshot()["adopted"]:
                run.export_testset(export_id, actor="coordinator")
            from ...scene.testsets import register
            outputs["testset"] = str(register(read(run.root / "exports" / export_id / "testset.json")))
        elif self.config.get("testset"):
            outputs["testset"] = self.config["testset"]
        require(outputs.get("testset"), "A round needs a test set (a test split or an inherited one)")
        self._set("DATASET", **outputs)

    def _stage_dataset(self, **_):
        from ...training.dataset import assemble
        out = self.state()["outputs"]
        spec = deepcopy(self.config["dataset"])
        spec.setdefault("id", self.config["id"])
        spec["sources"] = [{"export": out["train_export"], "cohort": "new"}] + spec.pop("inherit", [])
        spec["holdouts"] = sorted(set(spec.get("holdouts", []) + [out["testset"]]))
        proxy = self.run("train").config["proxy"]
        spec.update(frames=proxy["frames"], fps=proxy["fps"], size=proxy["size"])
        if not spec.get("mixture") or len({s["cohort"] for s in spec["sources"]}) < 2:
            spec.pop("mixture", None)
        folder = data_root() / "datasets" / spec["id"]
        if not (folder / "manifest.json").exists():
            assemble(spec, allow_fixture=self.config.get("mode") == "fixture")
        self._set("TRAIN", dataset=str(folder))

    def _stage_train(self, *, providers, agents=None, **_):
        from ...training import experiment as exp
        cfg = self.config["training"]
        out = self.state()["outputs"]
        name = cfg.get("experiment", self.config["id"])
        root = exp.output_root(cfg) / name
        if self.config.get("mode") == "fixture":
            exp.fixture_train(root, cfg.get("epochs", 2), dataset=Path(out["dataset"]),
                              testset=Path(out["testset"]), initial_lora=cfg.get("initial_lora"))
            self._set("EVALUATE", experiment=str(root))
            return None
        authorized = self.state().get("gpu_authorization")
        if not authorized:
            return self._wait("GPU authorization: ask the user separately for training and inference GPUs. "
                              "aw round authorize <id> --gpus <training cards> "
                              "--evaluation-gpus <inference cards|after-training> "
                              "--actor <name> --evidence <the user's actual answer>")
        if 'evaluation_gpus' not in authorized:
            return self._wait('Ask the user separately which GPUs may train and which may infer; '
                              'authorize --evaluation-gpus <cards|after-training> with the actual answer')
        if not (root / "experiment.json").exists():
            evaluation_settings = {**cfg.get('evaluation', {}), **self.config.get('evaluation', {})}
            evaluation_settings.setdefault('include_base', not evaluation_settings.get('baseline'))
            evaluation_settings['agents'] = {**(agents or {}), **evaluation_settings.get('agents', {})}
            cfg = {**cfg, 'evaluation': evaluation_settings}
            exp.prepare({**cfg, "experiment": name, "dataset": out["dataset"], "testset": out["testset"]}, providers)
        gpus = authorized["gpus"]
        epochs = cfg.get("lora", {}).get("max_train_epochs", exp.LORA_DEFAULTS["max_train_epochs"])
        checkpoints = exp.epoch_checkpoints(root)
        receipt = root / "train-latest.json"
        complete = {c["epoch"] for c in checkpoints} == set(range(1, epochs + 1))
        if receipt.is_file() and read(receipt).get("returncode") == 0:
            if not complete:
                return self._block("Training finished with missing or unexpected epoch checkpoints.")
        elif complete:
            return self._block("Checkpoints exist without a successful training receipt. Inspect training before evaluation.")
        else:
            self._publish_report(experiment=root)
            # A partial latent cache says nothing about text or condition completeness.
            # Both cache stages already skip valid existing entries on recovery.
            exp.cache(root, providers, gpus)
            latest = exp.latest_state(root)
            exp.train(root, gpus, resume=latest[1] if latest and checkpoints else None, providers=providers,
                      evaluation_gpus=authorized["evaluation_gpus"])
        self._set("EVALUATE", experiment=str(root))

    def _stage_evaluate(self, *, providers, agents, **_):
        from ...training import evaluation
        out = self.state()["outputs"]
        root = Path(out["experiment"])
        testset = read(out["testset"])
        from ...training import experiment as exp
        fixture = self.config.get("mode") == "fixture"
        allocation = self.state().get("gpu_authorization") or {}
        if not fixture and "evaluation_gpus" not in allocation:
            return self._wait("GPU authorization for evaluation inference")
        frozen = read(root / "experiment.json")["config"]
        cfg = frozen.get("evaluation", self.config.get("evaluation", {}))
        reviewers = {**agents, **cfg.get("agents", {})}
        video = exp.evaluation_providers(providers_for(self.config, "test", providers), cfg)
        baseline = cfg.get("baseline")
        evaluation.plan(root, testset, policy=testset.get("policy") or self.run("train").config["policy"],
                        include_base=cfg.get("include_base", not baseline), seed=cfg.get("seed", 42),
                        checkpoints=exp.epoch_checkpoints(root), baseline=baseline,
                        generation=video["video"], reviewer=reviewers.get("reviewer"))
        fresh, uncertain = evaluation.pending(root)
        if uncertain:
            return self._block(f"evaluation tasks started without a receipt (reconcile): {uncertain[:5]}")
        if fresh:
            if fixture:
                evaluation.work(root, video)
            else:
                exp.run_evaluation_worker(root, video, allocation["evaluation_gpus"] or allocation["gpus"])
        evaluation.review(root, testset, reviewers, max_calls=cfg.get("max_review_calls"))
        ranking = evaluation.rank(root, testset)
        if ranking["incomplete"]:
            return self._block(f"Missing checkpoints, inference or scores for epochs {ranking['incomplete']}")
        write(self.root / "evaluation" / "ranking.json", ranking)
        self._set("SELECT", ranking=str(self.root / "evaluation" / "ranking.json"))

    def _stage_select(self, **_):
        gate = self.state()["gates"].get("select", {})
        if not self.released("select"):
            if gate.get("decision") == "REJECT":
                return self._block("model selection rejected")
            if not gate.get("presentation"):
                self.present("select")
            if self.config.get("automation", {}).get("max_rounds", 1) > 1:
                ranking = sealed(read(self.root / "evaluation" / "ranking.json"))
                best = next(e for e in ranking["epochs"] if e["epoch"] == ranking["best"])
                if not best.get("checkpoint"):
                    return self._wait(
                        "The base model ranked first. Continuation requires a trained adapter. "
                        f"To choose a fully evaluated adapter, use aw round decide {self.config['id']} "
                        "--gate select --decision APPROVE --selection EPOCH --actor NAME --evidence TEXT"
                    )
            if not self._automatic("select"):
                return self._wait("user decision on the model ranking: aw round decide <id> --gate select "
                                  "[--selection EPOCH]")
            self._release(self, "select")
        self._set("FEEDBACK")

    def _stage_feedback(self, **_):
        from .automation import merge_weaknesses, weakness_from_ranking, weakness_from_runs
        state = self.state()
        out = state["outputs"]
        record = sealed(read(verify(state["gates"]["select"]["record"], self.root)))
        ranking = sealed(read(self.root / "evaluation" / "ranking.json"))
        shown = sealed(read(verify(record["presentation"], self.root)))
        require(shown["rows"] == selection_rows(ranking), "Selected ranking changed")
        selected = record["selection"]
        row = next(e for e in ranking["epochs"] if e["epoch"] == selected)
        weakness = weakness_from_ranking(ranking, selected)
        production = weakness_from_runs([self.run(s) for s in state["runs"]])
        combined = merge_weaknesses(weakness, production, weights=[1.0, 0.5])
        train_run = self.run("train")
        adapter = None
        if row["checkpoint"]:
            adapter = artifact(row["checkpoint"])
            require(not row.get("checkpoint_sha256") or adapter["sha256"] == row["checkpoint_sha256"],
                    "Selected checkpoint changed after evaluation")
            adapter = {"path": adapter["path"], "sha256": adapter["sha256"], "multiplier": 1.0}
        feedback = seal({"schema": "worldharness-round-feedback-v1", "round": self.config["id"],
                         "scene": self.scene_ref(), "selected_epoch": selected,
                         "renderer_lora": adapter,
                         "weakness": combined, "evaluation_weakness": weakness, "production_weakness": production,
                         "testset": out["testset"], "dataset": out["dataset"],
                         "train_cases": [str(train_run.root / "cases" / c / "case.json")
                                         for c, r in train_run.store.snapshot()["cases"].items()
                                         if r["status"] == "PASS"],
                         "test_cases": [c["case"]["path"] for c in read(out["testset"])["cases"]],
                         "at": now()})
        write(self.root / "feedback.json", feedback)
        self._set("DONE", feedback=str(self.root / "feedback.json"))


def providers_for(config, split, base=None):
    if config.get("mode") == "fixture":
        return {"video": {"kind": "fixture"}, "image": {"kind": "fixture"}}
    return base


def create_round(round_id, config: dict):
    """Create a round. `config` is a worldharness-round-v1 document (see configs/round.json)."""
    identifier(round_id)
    root = rounds_root() / round_id
    require(not (root / "round.json").exists(), f"Round exists: {root}")
    require(bool(config.get("world")) != bool(config.get("scene")), "A round needs exactly one of world or scene")
    config = deepcopy(config)
    config.setdefault("design", {})
    config.setdefault("profile", "round1")
    config.setdefault("training", {})
    config.setdefault("dataset", {})
    from .automation import configure
    configure(config)
    root.mkdir(parents=True, exist_ok=True)
    write(root / "round.json", seal({"schema": ROUND_SCHEMA, "id": round_id, "created_at": now(), **config}))
    state = initial_state()
    state.update(schema="worldharness-round-state-v1", stage="WORLD" if config.get("world") else "DESIGN",
                 history=[], outputs={}, runs={})
    devices = config.get("resources", {})
    if devices.get("training_gpus"):
        state["gpu_authorization"] = {"gpus": devices["training_gpus"], "source": "round.json",
                                      "evaluation_gpus": devices.get("evaluation_gpus", []), "at": now()}
    if config.get("scene"):
        from ... import scene as scenes
        state["scene"] = scenes.load(config["scene"]).id
    write(root / "state.json", state)
    return root


def authorize(round_id, *, gpus, actor, evidence, evaluation_gpus=None):
    """Record the user's GPU authorization for this round's training and evaluation."""
    require(gpus and actor and evidence, "GPU authorization needs gpus, actor and the actual words")
    r = Round(round_id)
    with r.store.transaction() as state:
        state["gpu_authorization"] = {"gpus": list(gpus), "actor": actor, "evidence": evidence, "at": now()}
        if evaluation_gpus is not None:
            require(not set(gpus) & set(evaluation_gpus), 'Training and inference GPUs must be separate')
            state['gpu_authorization']['evaluation_gpus'] = list(evaluation_gpus)
        Store.event(state, "AUTHORIZE", gpus=list(gpus), evaluation_gpus=evaluation_gpus, actor=actor)
    return r.status()
