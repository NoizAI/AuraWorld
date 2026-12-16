"""Track repair budgets and freeze the remaining work before replanning."""

from __future__ import annotations

import json
from pathlib import Path

from ...core import Store, artifact, ledger, now, read, require, seal, sealed, verified_read, verify, write_new
from .interaction_recipes import planner_case
from .planning import merge_plans

REJECTED = frozenset((
    "PLAN_REJECTED", "COMPILE_REJECTED", "CHECK_REJECTED", "RENDER_FAILED", "SUBJECT_FAILED", "VISUAL_REWORK"
))


class BatchRepairs:
    """Preserve successful cases across partial retries."""

    def replan_limit(self, state=None):
        limit = int(self.config["budgets"]["max_replans"])
        state = self.store.snapshot() if state is None else state
        for binding in state.get("replan_authorizations", []):
            row = sealed(verified_read(binding, self.root))
            require(
                row["actor"] == "user" and row["evidence"] and row["previous_limit"] == limit,
                "Invalid quality-round authorization chain",
            )
            require(
                row["frozen_config"] == artifact(self.root / "batch.json", self.root),
                "Quality-round authorization belongs to another frozen batch",
            )
            require(row["max_replans"] > limit, "Quality-round authorization must increase the limit")
            limit = row["max_replans"]
        return limit

    def authorize_replans(self, max_replans, *, actor, evidence):
        """Append an explicit user amendment; frozen inputs and model-send limits stay unchanged."""
        previous = self.replan_limit()
        require(actor == "user" and str(evidence).strip(), "An explicit user reply is required")
        require(type(max_replans) is int and max_replans > previous, "New quality-round limit must increase")
        with self.store.transaction() as state:
            bindings = state.setdefault("replan_authorizations", [])
            if bindings:
                require(
                    verified_read(bindings[-1], self.root)["max_replans"] == previous,
                    "Quality-round authorization changed; recheck before amending",
                )
            target = self.root / "authorizations" / f"replans-{len(bindings) + 1:03d}.json"
            write_new(
                target,
                seal(
                    {
                        "actor": actor,
                        "evidence": evidence,
                        "previous_limit": previous,
                        "max_replans": max_replans,
                        "frozen_config": artifact(self.root / "batch.json", self.root),
                        "at": now(),
                    }
                ),
            )
            bindings.append(artifact(target, self.root))
            state.update(stage="REPLAN", waiting=None)
            Store.event(state, "REPLAN_LIMIT_AUTHORIZED", max_replans=max_replans, evidence=bindings[-1])
        return target

    def repair_accounting(self, state):
        """Count actual case assignments, not batch rounds or transport retries.

        Old partial chunks are reconstructed from their bound send schemas. Only
        records without dispatch evidence fall back to their recorded case set.
        """
        import hashlib
        import re

        rounds = {}
        for row in state.get("rounds", []):
            if row["round"] > 0 and "rebuild" not in row:
                rounds.setdefault(row["round"], []).append(row)
        sent = {}
        evidence = {}
        for key, call in state.get("agent_calls", {}).items():
            match = re.fullmatch(r"plan-r(\d+)(?:-c\d+)?(?:-retry\d+)?", key)
            if not match or int(match[1]) == 0:
                continue
            number = int(match[1])
            folder = self.root / "calls" / key
            if not (folder / "send-intent.json").is_file():
                continue
            invocation_path = folder / "invocation.json"
            intent = read(folder / "send-intent.json")
            if not invocation_path.is_file():
                reserved = any(r.get("repair") and r.get("cases") for r in rounds.get(number, []))
                pending = call["status"] in ledger.OPEN
                failed_before_send = call["status"] == "FAILED" and "error" in call
                # The sender may still be preparing inputs, or have definitively
                # failed before recording an invocation. Its prior reservation
                # already counts this opportunity; incomplete dispatch is no evidence.
                if (
                    reserved
                    and (pending or failed_before_send)
                    and not call.get("receipt")
                    and not (folder / "receipt.json").exists()
                ):
                    continue
                require(False, "Repair dispatch lacks invocation evidence")
            invocation = read(invocation_path)
            if call["status"] in ("SUCCEEDED", "FAILED"):
                require(call.get("receipt"), "Settled repair call lacks a bound receipt")
            if call.get("receipt"):
                receipt = verified_read(call["receipt"], self.root)
                bound = verify(receipt["invocation"])
                require(
                    bound.resolve() == invocation_path.resolve() and receipt["request"] == intent["request"],
                    "Repair receipt belongs to another invocation or request",
                )
            schema = invocation["input"]["schema"]
            require(
                invocation["request"] == intent["request"]
                and hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
                == intent["request"]["schema_sha256"],
                "Repair assignment differs from send intent",
            )
            ids = schema["properties"]["cases"]["items"]["properties"]["id"]["enum"]
            require(
                ids and len(ids) == len(set(ids)) and set(ids) <= state["cases"].keys(),
                "Invalid historical repair assignment",
            )
            sent.setdefault(number, set()).update(ids)
            evidence.setdefault(number, []).append(artifact(folder / "invocation.json", self.root))
        for binding in state.get("sampling_reports", []):
            path = verify(binding, self.root)
            match = re.search(r"-r(\d+)\.json$", path.name)
            if not match or int(match[1]) == 0:
                continue
            number = int(match[1])
            report = sealed(read(path))
            require(set(report["attempts"]) <= state["cases"].keys(), "Sampling repair names unknown cases")
            sent.setdefault(number, set()).update(report["attempts"])
            evidence.setdefault(number, []).append(binding)
        usage = {cid: set() for cid in state["cases"]}
        records = []
        builder_folders = set()
        for row in state.get("rounds", []):
            for cid, baseline in row.get("rebuild", {}).get("preserved_repairs", {}).items():
                count = baseline["count"]
                require(
                    cid in usage and type(count) is int and count >= 0, "Invalid preserved historical repair baseline"
                )
                # Stable unknown tokens survive repeated rebuilds and remain separate
                # from subsequently dispatched repair rounds; never take max(counts).
                usage[cid].update("unknown:" + str(i) for i in range(count))
                records.append(
                    {
                        "cases": [cid],
                        "source": "preserved_unattributed",
                        "count": count,
                        "rebuild_round": row["round"],
                        "baseline": baseline,
                    }
                )
        for number in sorted(set(rounds) | set(sent)):
            rows = rounds.get(number, [])
            reservations = [r for r in rows if "repair" in r]
            if reservations:
                ids = {cid for r in reservations for cid in r["cases"]} | sent.get(number, set())
                source = "reserved"
                for row in reservations:
                    builder_folders.update(
                        (cid, folder) for cid, folder in row["repair"].get("source_folders", {}).items()
                    )
            elif number in sent:
                ids = sent[number]
                source = "frozen_dispatch"
            else:
                ids = {cid for row in rows for cid in row.get("cases", state["cases"])}
                source = "legacy_round"
            for cid in ids:
                if cid in usage:
                    usage[cid].add("round:" + str(number))
            records.append(
                {"round": number, "cases": sorted(ids), "source": source, "evidence": evidence.get(number, [])}
            )
        # Count replaced formal candidates once. Internal drafts have no formal folder.
        for cid, row in state["cases"].items():
            for index, old in enumerate(row.get("history", [])):
                folder = old.get("folder")
                if (
                    folder
                    and old.get("status") == "PLANNED"
                    and old.get("problems")
                    and (cid, folder) not in builder_folders
                    and row.get("proxy_build_attempts")
                ):
                    key = "legacy-builder:" + folder
                    if key not in usage[cid]:
                        records.append(
                            {"cases": [cid], "source": "legacy_builder", "folder": folder, "history_index": index}
                        )
                    usage[cid].add(key)
        for cid, row in state["cases"].items():
            if (
                row.get("round", 0) > 0
                and not usage[cid]
                and not any(cid in r.get("cases", []) for r in state.get("rounds", []))
                and not any(cid in r["cases"] for r in records)
            ):
                # Missing assignment records cannot justify additional repairs.
                count = min(row["round"], self.replan_limit(state))
                usage[cid].update("unknown:" + str(i) for i in range(count))
                records.append({"cases": [cid], "source": "legacy_unattributed", "count": count})
        return {cid: len(keys) for cid, keys in usage.items()}, records

    def _remaining_repairs(self, state):
        counts, _ = self.repair_accounting(state)
        limit = self.replan_limit(state)
        return {
            cid: limit - counts[cid]
            for cid, row in sorted(state["cases"].items())
            if row["status"] in REJECTED and counts[cid] < limit
        }

    def repair_case_ids(self, state):
        return list(self._remaining_repairs(state))

    def _reserve_repairs(self, state, ids, round_no, source):
        """Called inside the coordinator transaction; a case/round is reserved once."""
        counts, history = self.repair_accounting(state)
        existing = {
            cid for r in state.get("rounds", []) if r["round"] == round_no and "repair" in r for cid in r["cases"]
        }
        ids = sorted(set(ids) - existing)
        if not ids:
            return
        dispatched = {
            cid
            for r in history
            if r.get("round") == round_no and r["source"] in ("reserved", "frozen_dispatch")
            for cid in r["cases"]
        }
        # A dispatched assignment already consumed one opportunity.
        before = {cid: counts[cid] - int(cid in dispatched) for cid in ids}
        require(max(before.values()) < self.replan_limit(state), "Case repair opportunities exhausted")
        state["rounds"].append(
            {
                "round": round_no,
                "at": now(),
                "cases": ids,
                "repair": {
                    "source": source,
                    "counts_before": before,
                    "accounting": history,
                    "assignment": state.get("repair_planning"),
                    "source_folders": {cid: state["cases"][cid].get("folder") for cid in ids},
                },
            }
        )

    def settle_failed_repair(self, assignment, *, actor, reason):
        """Close an exhausted failed assignment without restoring spent opportunities."""
        from .repair_planning import settle_failed

        return settle_failed(self, assignment, actor=actor, reason=reason)

    def replan(self, agents: dict) -> bool:
        from .proxy_builder import queue_repairs
        from .repair_planning import overlap

        state = self.store.snapshot()
        if state["stage"] == "BLOCKED":
            return False
        if not state.get("repair_planning"):
            if queue_repairs(self):
                return True
            state = self.store.snapshot()
        if state.get("repair_planning") or self.repair_case_ids(state):
            overlap(self, agents, lambda: None)
            return self.store.snapshot()["stage"] != "BLOCKED"
        pending = {row["status"] for row in state["cases"].values()}
        stage = "SUBJECTS" if "PLANNED" in pending else "RENDER" if "COMPILED" in pending else "PAGE"
        self._set(
            stage,
            waiting="Repair rounds capped; unresolved cases remain rejected"
            if stage == "PAGE" and pending & REJECTED
            else None,
        )
        return False

    def _adopt_replan(self, packet):
        with self.store.transaction() as state:
            state["round"] = max(state["round"], packet["round"])
        self._adopt_plan(packet["output"], packet["slots"], round_no=packet["round"])

    def _prepare_replan(self, agents, state):
        """Prepare against a snapshot; case adoption and stage changes belong to the coordinator."""
        from .brief import fixed_plans

        remaining = self._remaining_repairs(state)
        failed = list(remaining)
        round_no = state["round"] + 1
        sampled = []
        original_failed = list(failed)
        if self.config.get("planning_mode") == "hybrid":
            simple = [
                state["cases"][cid]["slot"]
                for cid in failed
                if state["cases"][cid].get("planning_source") == "procedural"
                and not state["cases"][cid].get("visual_feedback")
            ]
            accepted = [
                r["plan"]
                for r in state["cases"].values()
                if r["status"] in ("READY", "PLANNED", "COMPILED") and r.get("plan")
            ]
            if simple:
                with self.store.transaction() as current:
                    self._reserve_repairs(current, [slot["id"] for slot in simple], round_no, "procedural")
                sampled, _ = self._sample_slots(simple, round_no=round_no, accepted=accepted)
                sampled_ids = {p["id"] for p in sampled}
                failed = [cid for cid in failed if cid not in sampled_ids]
            if not failed:
                return {
                    "output": {"cases": sampled, "batch_check": "Seeded procedural repair; no model send"},
                    "slots": [state["cases"][cid]["slot"] for cid in original_failed],
                    "round": round_no,
                }
        slots = [state["cases"][cid]["slot"] for cid in failed]
        feedback_lines = {}
        findings = {}
        for cid in failed:
            row = state["cases"][cid]
            feedback = {"id": cid, "previous_case": planner_case(row.get("plan")), "problems": row["problems"][:8]}
            if row.get("visual_feedback"):
                finding = sealed(verified_read(row["visual_feedback"][-1], self.root))
                findings[cid] = finding
                feedback["visual_feedback"] = {k: finding[k] for k in ("actor", "issues", "evidence")}
            folder = self.root / row["folder"] if row.get("folder") else None
            if folder and folder.name == f"r{row.get('round', 0):02d}" and (folder / "case.json").is_file():
                compiled = read(folder / "case.json")
                feedback["execution_context"] = {
                    "source_case": artifact(
                        folder / "case.json",
                        self.root if folder.resolve().is_relative_to(self.root.resolve()) else None,
                    ),
                    "camera_start": (compiled.get("camera", {}).get("eye") or [[0, None]])[0][1],
                    "npc_start_time_s": (compiled.get("npc_simulation") or {}).get("start_time_s"),
                    "native_start": {
                        name: {
                            k: v for k, v in role["frames"][0].items() if k in ("position", "world_time_s", "activity")
                        }
                        for name, role in compiled.get("scene_subjects", {}).items()
                        if role.get("frames")
                    },
                }
            feedback_lines[cid] = json.dumps(feedback, ensure_ascii=False)
        kept = [
            planner_case(row["plan"])
            for cid, row in sorted(state["cases"].items())
            if row["status"] in ("READY", "PLANNED", "COMPILED") and row.get("plan")
        ]
        repair_header = (
            "\n## Repair\n\nThese cases failed the harness's checks. Keep the slot assignments, "
            "but the rejected creative plan is replaceable. Fix concrete execution issues; when its "
            "mechanism is unavailable, redesign a different useful action satisfying the same slot or "
            "request a genuinely different implementation with explicit remodel_entities when needed. "
            "Exact permitted source IDs for previously requested targets are in capability_target_members. "
            "Do not treat an unsupported old idea as proof that no alternative can satisfy the slot. "
            "Keep paths supported, reaches feasible, subjects separated and cameras clear. The cases already accepted "
            "are listed after them; do not duplicate them.\n"
        )
        replies = []
        selected = list(sampled)
        participating_ids = {row["id"] for row in sampled}
        for key, chunk, pending_calls in self._planner_chunks(slots, round_no):
            current = self.store.snapshot()
            limit = self.planner_call_limit(current)
            if (
                key not in current["agent_calls"]
                and limit is not None
                and ledger.budget_used(current, "PROPOSE", ledger="agent_calls") >= limit
            ):
                break
            previous = (
                repair_header
                + "\n".join(feedback_lines[s["id"]] for s in chunk)
                + "\nFixed observation and camera summaries from accepted cases and earlier repair chunks; "
                "compare across the entire batch, not just this call. Reuse verified models and events "
                "when the observation adds value; do not repeat the camera and observation. "
                "Respect explicit user reuse guidance:\n"
                + json.dumps(fixed_plans(kept + selected), ensure_ascii=False)
                + "\n"
            )
            deferrable = self._deferrable(chunk, current, remaining, pending_calls=pending_calls)
            prompt, images = self._planner_inputs(chunk, previous, deferrable=deferrable)
            evidence_count = 0
            for slot in chunk:
                cid = slot["id"]
                record = findings.get(cid)
                if not record or evidence_count >= 4:
                    continue
                frames = [e for e in record["evidence"] if Path(e["path"]).suffix.lower() in (".png", ".jpg", ".jpeg")]
                if frames:
                    images.append(verify(frames[0], self.root))
                    evidence_count += 1
                    prompt += (
                        f"\nImage {len(images)} is sampled rendered evidence for {cid}, round {record['round']}; "
                        "use it with the listed findings, without treating sampling as whole-clip acceptance.\n"
                    )
            with self.store.transaction() as current:
                self._reserve_repairs(current, [slot["id"] for slot in chunk], round_no, "planner")
            result = self._planner_call(
                key, chunk, agents,
                system="You plan proxy clips for a 3D scene. Answer with JSON only.",
                prompt=prompt,
                deferrable=deferrable,
                images=images,
            )
            if self.store.snapshot()["stage"] == "BLOCKED":
                return None
            if not result:
                self._set(
                    "BLOCKED",
                    waiting=f"{key} exhausted technical attempts or configured budget; unresolved repair assignment retained",
                )
                return None
            replies.append((key, result))
            selected.extend(result["cases"])
            participating_ids.update(slot["id"] for slot in chunk)
        if not participating_ids:
            return None
        output = merge_plans(selected, replies) if replies else {
            "cases": sampled, "batch_check": "Model repair unavailable; preserving procedural repairs"
        }
        return {
            "output": output,
            "slots": [state["cases"][cid]["slot"] for cid in original_failed if cid in participating_ids],
            "round": round_no,
        }
