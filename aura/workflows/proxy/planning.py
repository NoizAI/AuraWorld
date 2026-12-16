"""Plan slots and admit only distinct cases that respect the held-out split."""

from __future__ import annotations

import json
from collections import Counter

from ...contracts import validate_json
from ...core import Store, artifact, digest, ledger, now, read, require, seal, sealed, verified_read, verify, write, write_new
from . import library
from . import plan as plans


def merge_plans(cases, replies, *, introduction=""):
    """Combine planner chunks, keeping capability requests local to their originating call."""
    requests, budgets, notes = [], [], []
    for key, reply in replies:
        notes.append(reply["batch_check"])
        if not reply.get("capability_requests"):
            continue
        budgets.append(reply.get("builder_budget"))
        for request in reply["capability_requests"]:
            if "-c" in key:
                # Independent chunks can use the same ID for different scene changes.
                name = key + "--" + request["id"]
                if len(name) > 64:
                    name = name[:47] + "-" + digest(name)[:16]
                request = {**request, "id": name}
            requests.append(request)
    return {
        "cases": cases,
        "batch_check": introduction + " ".join(notes),
        "capability_requests": requests,
        "builder_budget": sum(budgets) if budgets and None not in budgets else None,
    }


class BatchPlanning:
    """Combine sampled camera motion with agent-planned interactions."""

    def _deferrable(self, slots, state, remaining=None, *, pending_calls=1):
        """A deferred slot needs another Planner call after the scene changes."""
        budgets = self.config["budgets"]
        calls = state["agent_calls"]
        builds = sum(key.startswith("scene-build-") for key in calls)
        rounds = len(state.get("capability_attempts", []))
        planner_calls = ledger.budget_used(state, "PROPOSE", ledger="agent_calls")
        for used, limit in (
            (builds, budgets.get("builder_calls", 0)),
            (rounds, budgets.get("max_build_rounds")),
            (planner_calls + pending_calls, self.planner_call_limit(state)),
        ):
            if limit is not None and used >= limit:
                return []
        if remaining is None:
            return [s["id"] for s in slots] if self.replan_limit(state) else []
        return [s["id"] for s in slots if remaining[s["id"]] > 1]

    def _planner_inputs(self, slots, previous: str = "", *, deferrable) -> tuple[str, list]:
        from .brief import actors, brief, exclusions, map_image, planner_brief

        folder = self.root / "planner-inputs"
        folder.mkdir(exist_ok=True)
        volume = self.volume()
        cats = sorted({p.parent.parent.name for p in library.root().glob("*/*/variant.json")})
        summary = brief(self.scene, self.support, volume, library_categories=cats, proxy=self.config["proxy"])
        summary["ambient_scene_motion"] = self.config.get("ambient_scene_motion", False)
        summary["human_motion_policy"] = self.config.get("human_motion_policy")
        from ...proxy.recipes import catalog as recipe_catalog

        summary["proxy_builder"] = {
            "enabled": self.config.get("proxy_builder", {}).get("mode") == "adaptive",
            "generic_recipes": recipe_catalog(),
            "motion_families": sorted({m["family"] for m in self.config.get("motion_sources", []) if m.get("family")}),
        }
        from . import actions

        summary["action_recipes"] = actions.choices(self, slots)
        from . import interaction_recipes

        summary["interaction_recipes"] = interaction_recipes.choices(self, slots)
        from .capabilities import planner_summary, target_catalog

        summary["verified_scene_capabilities"] = planner_summary(self)
        summary["capability_target_members"] = target_catalog(self, slots)
        summary["nature_only"] = bool((self.scene.spec.get("proxy_production") or {}).get("nature_only"))
        summary["coverage_scope"] = self.config.get("coverage_scope", "scene")
        summary["honor_scene_required"] = self.config.get("honor_scene_required", True)
        summary["deferred_environment_routes"] = self.config.get("deferred_environment_routes", [])
        if (summary["coverage_scope"] == "npc" or not summary["honor_scene_required"]) and summary.get("exploration"):
            requested = set(self.config.get("required_routes", []))
            summary["exploration"] = {
                **summary["exploration"],
                "routes": [
                    {**r, "scene_required": r.get("required", False), "required": r["id"] in requested}
                    for r in summary["exploration"].get("routes", [])
                ],
            }
        summary["production_notes"] = self.config.get("planning_notes", "")
        summary["split"] = self.config.get("split", "train")
        summary["difficulty_objectives"] = {
            "basic": "One clear observation or action, broad visibility and modest viewpoint change.",
            "medium": "Multiple connected phases, partial occlusion or a local interaction.",
            "hard": "A feasible combination of connected traversal, coordinated contacts, occlusion or changing states. "
            "Use the existing scene and action recipes; difficulty must not mean invalid geometry.",
        }
        summary["excluded_cases"] = exclusions(self._held_cases(), slots)
        summary["npcs"] = actors(summary.get("npcs"))
        if self.input_rules["subject_observation"] is not None:
            from ...proxy.shot_context import observation_policy

            summary["subject_observation"] = observation_policy(self.input_rules["subject_observation"])

        state = self.store.snapshot()
        summary["scene_builder"] = {
            "enabled": bool(deferrable),
            "eligible_case_ids": deferrable,
            "scope": ["scene_geometry", "scene_control", "scene_physics"],
            "requests": "Request only actual scene assembly/control/physics changes. Ordinary camera exploration or person locomotion needs no builder.",
        }
        summary["reported_scene_requests"] = {
            "level": "reported_unverified",
            "requests": [
                {
                    "key": row["key"],
                    "status": row["status"],
                    **{key: row["request"][key] for key in ("case_ids", "targets", "scene_change", "intent")},
                    "reason": row.get("reason", ""),
                }
                for row in state.get("capability_requests", [])
                if row["status"] in ("PENDING", "REJECTED")
            ],
            "interpretation": "These are unresolved requests and recorded reports from this batch, including other cases. "
            "They are not verified current scene facts or proof of impossibility, and do not authorize scene changes. "
            "Their source scene revision is not bound here; reassess against the current scene and execution evidence. "
            "Only verified_scene_capabilities.accepted_requests carry accepted execution evidence.",
        }
        requested_profiles = {s["person_profile"] for s in slots if s.get("person_profile")}
        unbound_human = any(
            s["content"] in ("human_environment", "human_object") and not s.get("person_profile") for s in slots
        )
        profiles = {
            k: p for k, p in self.config.get("subject_profiles", {}).items() if unbound_human or k in requested_profiles
        }
        summary["subject_profiles"] = {
            key: {"kind": p["kind"], "description": p["description"]} for key, p in profiles.items()
        }
        if self.config.get("person_identity_pool", {}).get("members"):
            summary["person_identity_assignment"] = {
                "count": len(self.config["person_identity_pool"]["members"]),
                "rule": "Unbound people and pooled profiles receive a randomly selected, balanced identity per case. "
                "Plan roles and actions without fixing their face or outfit. Each assigned identity stays "
                "the same through rendering and repair. Proxy colours are chosen for local scene contrast, "
                "independently of clothing in the identity picture.",
            }
        from ...scene.controls import declared

        summary["controls"] = declared(self.scene)
        summary["movable_parts"] = sorted(self.movable_parts())
        summary["joints"] = {
            k: {"limits": v.get("limits"), "kind": v.get("kind", "revolute")}
            for k, v in (self.scene.world.get("joints") or {}).items()
        }
        map_key = digest(
            {"world": artifact(self.scene.root / "world.json")["sha256"], "groups": summary["groups"], "volume": volume}
        )
        map_path = folder / "maps" / map_key / "map.png"
        if not map_path.is_file():
            map_path.parent.mkdir(parents=True, exist_ok=True)
            map_image(self.scene, self.support, volume, map_path, groups_rows=summary["groups"])
        write(folder / "brief.json", summary)
        # Keep local inventory in the diagnostic brief only.
        summary.pop("library_categories", None)
        env = self.config["environment"]
        shares = self.config["ratios"]["speed"]
        total = sum(shares.values()) or 1
        text = self.template("batch/planner").fill(
            duration=f"{self.duration:.2f}",
            style=self.scene.spec.get("style", ""),
            task=(
                self.template("batch/planner-augmentation").fill()
                if self.config.get("planning_task") == "augmentation"
                else ""
            ),
            brief=json.dumps(planner_brief(summary), ensure_ascii=False, separators=(",", ":")),
            extra_images="",
            slots="\n".join(json.dumps(s) for s in slots),
            physics_note="Choose a causal event from this scene's declared rules, materials and geometry. "
            "Do not introduce an arbitrary demonstration merely to fill the category. "
            "Outdoor batches default to zero physics; a nonzero share is an explicit override.",
            break_behaviour=" or break (indoors only)" if env == "indoor" else "",
            speed_shares=", ".join(f"{k} {100 * v / total:.0f}%" for k, v in shares.items()),
            previous=previous,
        )
        return text, [self.gt_photograph(), map_path] + [
            verify(p["reference"], self.root) for p in profiles.values() if p.get("identity_selection") != "pool"
        ]

    def _planner_chunks(self, slots, round_no):
        if not slots:
            return
        size = int(self.config.get("plan_chunk", 12)) if self.config.get("planning_mode") == "hybrid" else len(slots)
        starts = range(0, len(slots), size)
        for number, index in enumerate(starts):
            suffix = f"-c{number + 1:02d}" if len(starts) > 1 else ""
            yield f"plan-r{round_no:02d}{suffix}", slots[index : index + size], len(starts) - number

    def _planner_call(self, key, slots, agents, *, system, prompt, deferrable, images=()):
        return self._charged_agent(
            key,
            "planner",
            system=system,
            prompt=prompt,
            schema=plans.schema(
                [s["id"] for s in slots],
                coordinated=True,
                npcs=self.scene.npcs,
                deferrable=deferrable,
            ),
            images=images,
            agents=agents,
            stage="PROPOSE",
        )

    def plan(self, agents: dict, providers: dict | None = None) -> bool:
        """Sample eligible slots first or explicitly request one joint plan."""
        self._require_extension_retention()
        if providers is not None and self.config.get("split") != "test":
            self.clean_gt(providers)
        state = self.store.snapshot()
        if state["stage"] == "BLOCKED":
            return False
        slots = [slot for slot in self.config["slots"] if not state["cases"].get(slot["id"], {}).get("retained_from")]
        if not slots:
            self._set("SUBJECTS")
            return True
        if self.config.get("planning_mode") == "hybrid":
            return self._hybrid_plan(slots, agents)
        require(self.config["planning_mode"] == "whole_batch", "Unsupported proxy planning mode")
        deferrable = self._deferrable(slots, state)
        output = self._planner_call(
            "plan-r00", slots, agents,
            system="Plan this entire batch together. Answer with JSON only.",
            prompt=lambda: self._planner_inputs(slots, deferrable=deferrable),
            deferrable=deferrable,
        )
        if self.store.snapshot()["stage"] == "BLOCKED":
            return False
        self._adopt_plan(output or {"cases": [], "batch_check": "Whole-batch planner failed"}, slots, round_no=0)
        return True

    def _sample_slots(self, slots, *, round_no=0, accepted=()):
        from .compile import Compiler
        from .sampling import Sampler, eligible, overview

        if not any(eligible(slot) for slot in slots):
            return [], list(slots)
        import time

        begin = time.perf_counter()
        compiler = Compiler(self.scene, self.support, self.config["proxy"], seed=self.config["seed"])
        sampler = Sampler(
            compiler,
            self.config.get("subject_profiles", {}),
            seed=self.config["seed"],
            environment=self.config["environment"],
            held=self._held_cases(),
        )
        proposals = []
        remaining = []
        attempts = {}
        ordinal = {s["id"]: i for i, s in enumerate(self.config["slots"])}
        try:
            for slot in slots:
                proposal, evidence = sampler.sample(
                    slot, ordinal=ordinal[slot["id"]], round_no=round_no, accepted=list(accepted) + proposals
                )
                attempts[slot["id"]] = evidence
                if proposal is None:
                    remaining.append(slot)
                else:
                    proposals.append(proposal)
        finally:
            sampler.close()
        state = self.store.snapshot()
        path = self.root / "sampling" / f"{len(state.get('sampling_reports', [])):03d}-r{round_no:02d}.json"
        write_new(
            path,
            seal(
                {
                    "overview": overview(self.config["slots"], self.scene, self.config["seed"]),
                    "procedural_plans": proposals,
                    "model_slots": [s["id"] for s in remaining],
                    "attempts": attempts,
                    "elapsed_seconds": time.perf_counter() - begin,
                    "model_calls": 0,
                }
            ),
        )
        with self.store.transaction() as st:
            st.setdefault("sampling_reports", []).append(artifact(path, self.root))
        return proposals, remaining

    def _hybrid_plan(self, slots, agents):
        from .brief import fixed_plans
        from .sampling import overview

        fixed = [r["plan"] for r in self.store.snapshot()["cases"].values() if r["status"] == "READY"]
        proposals, remaining = self._sample_slots(slots, accepted=fixed)
        replies = []
        sources = {p["id"]: "procedural" for p in proposals}
        batch_overview = json.dumps(overview(self.config["slots"], self.scene, self.config["seed"])) if remaining else ""
        for key, chunk, pending_calls in self._planner_chunks(remaining, 0):
            context = (
                "\n## Shared batch overview\n"
                + batch_overview
                + "\nFixed observation and camera summaries already selected across all earlier chunks and sampling; "
                "compare every new case against all of them, not just this chunk. "
                "Reuse verified implementations and events when the observation adds value; "
                "do not repeat the camera and observation. Respect explicit user reuse guidance. "
                "Near duplicates are rejected by the shared batch policy:\n"
                + json.dumps(fixed_plans(fixed + proposals), ensure_ascii=False)
            )
            deferrable = self._deferrable(chunk, self.store.snapshot(), pending_calls=pending_calls)
            output = self._planner_call(
                key, chunk, agents,
                system="Plan complex cases against the entire shared overview. JSON only.",
                prompt=lambda: self._planner_inputs(chunk, context, deferrable=deferrable),
                deferrable=deferrable,
            )
            if self.store.snapshot()["stage"] == "BLOCKED":
                return False
            if output:
                proposals.extend(output["cases"])
                replies.append((key, output))
        self._adopt_plan(
            merge_plans(proposals, replies, introduction="Hybrid sampling and contextual model planning. "),
            slots,
            round_no=0,
        )
        with self.store.transaction() as st:
            for cid, row in st["cases"].items():
                if not row.get("retained_from"):
                    row["planning_source"] = sources.get(cid, "model")
        return True

    def _adopt_plan(self, output, slots, *, round_no):
        groups = self._groups()
        parts = self.movable_parts()
        entities = {e["id"] for e in self.scene.world["entities"]}
        by_slot = {s["id"]: s for s in slots}
        returned = Counter(c["id"] for c in output["cases"])
        with self.store.transaction() as state:
            from .capabilities import queue

            deferred, request_problems = queue(self, state, output, slots, round_no)
            for case in output["cases"]:
                slot = by_slot.get(case["id"])
                if slot is None:
                    continue
                from . import actions

                recipe_problems = []
                try:
                    case = actions.apply(self, case, slot)
                    from . import interaction_recipes

                    case = interaction_recipes.apply(self, case, slot, previous=state["cases"].get(case["id"]))
                except ValueError as error:
                    recipe_problems.append(f"Action recipe: {error}")
                problems = recipe_problems + plans.check_case(
                    case,
                    slot,
                    duration=self.duration,
                    environment=self.config["environment"],
                    groups=groups,
                    parts=parts,
                    entities=entities,
                    joints=self.scene.world.get("joints") or {},
                    exploration=self.scene.exploration,
                    npcs=self.scene.npcs,
                    events=self.scene.events,
                    allow_nature_only=bool((self.scene.spec.get("proxy_production") or {}).get("nature_only")),
                )
                if case.get("construction"):
                    from .proxy_builder import enabled as construction_enabled
                    from .proxy_builder_tools import check_intent

                    try:
                        require(construction_enabled(self), "Proxy construction is disabled for this frozen batch")
                        check_intent(case, slot, self.scene.world)
                        problems = recipe_problems
                    except ValueError as error:
                        problems.append(str(error))
                if returned[case["id"]] != 1:
                    problems.append("Planner returned this case ID more than once")
                if not case.get("shot"):
                    problems.append("Whole-batch plan requires executable shot metadata")
                if slot.get("difficulty"):
                    case["difficulty"] = slot["difficulty"]
                row = state["cases"].setdefault(case["id"], {"slot": slot, "history": []})
                if row.get("plan"):
                    row["history"].append(
                        {
                            "plan": row["plan"],
                            "problems": row.get("problems", []),
                            "status": row.get("status"),
                            **(
                                {"proxy_build_acceptance": row["proxy_build_acceptance"]}
                                if row.get("proxy_build_acceptance")
                                else {}
                            ),
                            **(
                                {"retained_from": row["retained_from"], "folder": row.get("folder")}
                                if row.get("retained_from")
                                else {}
                            ),
                        }
                    )
                if row.pop("retained_from", None):
                    row["planning_source"] = "model"
                row.update(
                    plan=case, round=round_no, problems=problems, status="PLANNED" if not problems else "PLAN_REJECTED"
                )
                row.pop("proxy_build_waiting_scene", None)
                row.pop("proxy_build_acceptance", None)
                row.pop("proxy_build_repair", None)
            missing = sorted(by_slot.keys() - returned.keys())
            for cid in missing:
                row = state["cases"].setdefault(cid, {"slot": by_slot[cid], "history": []})
                row.update(
                    status="PLAN_REJECTED", problems=["the planner returned no case for this slot"], round=round_no
                )
            for cid, problems in request_problems.items():
                row = state["cases"][cid]
                row.update(status="PLAN_REJECTED", problems=row.get("problems", []) + problems)
            state["rounds"].append(
                {"round": round_no, "at": now(), "cases": sorted(by_slot), "batch_check": output.get("batch_check", "")}
            )
            for cid in deferred - request_problems.keys():
                if cid in state["cases"]:
                    state["cases"][cid].update(
                        status="CAPABILITY_PENDING", problems=["Awaiting scene capability construction"]
                    )
            # A capability request blocks its cases, not independent plans using
            # the current frozen scene. Finish those before the scene switch.
            runnable = any(r["status"] == "PLANNED" for r in state["cases"].values())
            state["stage"] = "CAPABILITY_BUILD" if deferred and not runnable else "SUBJECTS"
        self._check_diversity("plan")

    def _held_cases(self, *, with_scope=False):
        cases = []
        seen = set()
        for binding in self.config.get("holdouts", []):
            manifest = sealed(verified_read(binding, self.root))
            scope = manifest.get("apply_to_case_ids")
            for row in manifest["cases"]:
                path = verify(row["case"])
                key = row["case"]["sha256"], tuple(scope or ()) if with_scope else ()
                if key in seen:
                    continue
                seen.add(key)
                case = self._held_routes.read(path, content_sha256=key[0])
                cases.append((case, scope) if with_scope else case)
        return cases

    @staticmethod
    def _overlap(cid, case, others):
        from ...proxy.testsets import overlap_reason

        for other, scope in others:
            if scope is not None and cid not in scope:
                continue
            reason = overlap_reason(case, other)
            if reason:
                return reason, other["case_id"]

    def _fixed_overlap(self, cid, case, held):
        # Holdouts are frozen in batch.json and verified by _held_cases at each barrier.
        # Reuse comparisons only for the same executed motion, fingerprint and camera.
        if not held:
            return None
        key = digest(case)
        previous = self._holdout_checks.get(cid)
        if previous and previous[0] == key:
            return previous[1]
        match = self._overlap(cid, case, held)
        self._holdout_checks[cid] = key, match
        return match

    def _check_diversity(self, phase):
        """Assess the entire current batch, including accepted cases during bounded repair."""
        if not self.config.get("diversity_policy"):
            return
        from .diversity import assess

        state = self.store.snapshot()
        eligible = ("PLANNED", "COMPILED", "READY") if phase == "plan" else ("COMPILED", "READY")
        rows = {
            cid: row
            for cid, row in state["cases"].items()
            if row["status"] in eligible and not (phase == "plan" and row["plan"].get("construction"))
        }
        compiled = (
            {cid: read(self.root / row["folder"] / "case.json") for cid, row in rows.items()}
            if phase == "compile"
            else None
        )
        report = assess(
            {cid: row["plan"] for cid, row in rows.items()},
            duration=self.duration,
            policy=self.config["diversity_policy"],
            compiled=compiled,
            preferred=[cid for cid, row in rows.items() if row["status"] == "READY"],
        )
        if phase == "compile":
            from ...proxy.testsets import comparison_case

            held_cases = self._held_cases(with_scope=True)
            peers = []
            # Keep accepted cases first so a repair cannot displace an earlier winner.
            for cid in sorted(compiled, key=lambda k: (rows[k]["status"] != "READY", k)):
                if cid in report["issues"]:
                    continue
                case = comparison_case(compiled[cid])
                match = self._fixed_overlap(cid, case, held_cases) or self._overlap(cid, case, peers)
                if match:
                    reason, other = match
                    correction = {
                        "camera_route": "choose a different camera route",
                        "executed_motion": "change the executable action arrangement; camera, identity, timing or motion scaling alone is insufficient",
                        "fingerprint": "construct an independent input instead of reusing the same fingerprint",
                    }[reason]
                    report["issues"][cid] = [f"Proxy {reason} overlap with {other}. Please {correction}."]
                elif self.input_rules["motion_exclusion"]:
                    peers.append((case, None))
        report["enforced"] = self.config["diversity_policy"].get("enforce", True)
        path = (
            self.root
            / "diversity"
            / f"{len(state.get('diversity_reports', [])):03d}-r{state['round']:02d}-{phase}.json"
        )
        write(path, seal(report))
        with self.store.transaction() as st:
            st.setdefault("diversity_reports", []).append(artifact(path, self.root))
            for cid, issues in report["issues"].items():
                if report["enforced"]:
                    st["cases"][cid].update(
                        status="PLAN_REJECTED" if phase == "plan" else "COMPILE_REJECTED", problems=issues
                    )

    def readopt_plan(self, call_id: str, *, actor: str, reason: str, case_ids=None):
        """Check a paid planner answer again after a harness fix (no call is sent; the event is recorded)."""
        import hashlib
        import re

        state = self.store.snapshot()
        require(state["agent_calls"].get(call_id, {}).get("status") == "SUCCEEDED", f"{call_id} has no paid answer")
        require(actor and reason.strip(), "Re-adoption records who asked and why")
        require(
            not state.get("decision")
            and not any(row["status"] in ledger.OPEN + ("UNCERTAIN",) for row in state["agent_calls"].values()),
            "Re-adopt only after all calls have settled",
        )
        match = re.fullmatch(r"plan-r(\d+)(?:-c\d+)?(?:-retry\d+)?", call_id)
        require(match is not None, "Expected a planner round/chunk call ID")
        invocation_path = self.root / "calls" / call_id / "invocation.json"
        invocation = read(invocation_path)
        schema = invocation["input"]["schema"]
        intent = read(self.root / "calls" / call_id / "send-intent.json")
        require(
            invocation["request"] == intent["request"]
            and hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
            == intent["request"]["schema_sha256"],
            "Planner assignment differs from its send intent",
        )
        ids = schema["properties"]["cases"]["items"]["properties"]["id"]["enum"]
        require(
            ids and len(ids) == len(set(ids)) and set(ids) <= state["cases"].keys(),
            "Frozen planner assignment has invalid slot IDs",
        )
        output = read(self.root / "calls" / call_id / "output.json")
        validate_json(output, schema)
        if case_ids is not None:
            selected = list(case_ids)
            require(
                selected and len(selected) == len(set(selected)) and set(selected) <= set(ids),
                "Re-adoption subset must belong to the recorded planner assignment",
            )
            require(not output.get("capability_requests"), "Re-adopt coordinated scene requests as one assignment")
            ids = selected
            output = {**output, "cases": [row for row in output["cases"] if row["id"] in ids]}
        round_no = int(match.group(1))
        slots = [state["cases"][cid]["slot"] for cid in ids]
        with self.store.transaction() as st:
            Store.event(
                st,
                "PLAN_READOPTED",
                call=call_id,
                actor=actor,
                reason=reason,
                slots=ids,
                assignment=artifact(invocation_path, self.root),
            )
            st["round"] = round_no
            st["waiting"] = None
        self._adopt_plan(output, slots, round_no=round_no)
