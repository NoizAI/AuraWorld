"""Reconcile interrupted sends against the durable ledger and verified outputs."""

from __future__ import annotations

from pathlib import Path

from ...core import artifact, ledger, now, read, require, sealed, sha256_file, tasks, verify
from .attempts import _alive, _interruption_text, _iso, fail_case, note_send_failure, settlement_evidence


class RunRecovery:
    """Resolve interrupted work without resending a call or refunding its budget."""

    def settle_own_failure(self, call_id, error):
        """Settle a provider error witnessed by the sender.

        A complete verified VIDEO can proceed to review even if the provider raised.
        Otherwise record the failure and keep the original send charged.
        """
        state = self.store.snapshot()
        call = state.get("calls", {}).get(call_id)
        if not call or call["status"] not in ledger.OPEN + ("UNCERTAIN",):
            return None
        return self._settle_one(
            call_id,
            call,
            settlement_evidence("provider_receipt", pid=call.get("pid"), reason=f"{type(error).__name__}: {error}"),
        )

    def settle_calls(self, *, host_exit_codes=None):
        """Resolve interrupted calls using local process evidence or provider receipts.
        Leave ambiguous outcomes for manual reconciliation to avoid duplicate charges."""
        host_exit_codes = dict(host_exit_codes or {})
        state = self.store.snapshot()
        settled = []
        for call_id, call in sorted(state.get("calls", {}).items()):
            if call["status"] not in ledger.OPEN + ("UNCERTAIN",):
                continue
            evidence = self._interruption_evidence(call_id, call, host_exit_codes)
            if evidence is None:
                continue
            settled.append(self._settle_one(call_id, call, evidence))
        settled.extend(self._carry_settled_verdicts())
        from ...agents.ledgered import settle_receipts

        settled.extend(settle_receipts(self.store))
        self._resume_completed_reviews()
        return settled

    def _resume_completed_reviews(self):
        """Consume a dead sender's saved reply through normal review validation without a new call."""
        from ...core import file_lock
        from ...review import execute
        from . import images as I

        snapshot = self.store.snapshot()
        latest = {}
        for key, call in snapshot.get("agent_calls", {}).items():
            if call.get("stage") != "REVIEW":
                continue
            agent_folder = Path(call["folder"])
            folder = next((p for p in agent_folder.parents if p.parent == self.root / "reviews"), None)
            if folder is None or folder.name in snapshot.get("reviews", {}):
                continue
            if folder not in latest or call["intent_at"] >= latest[folder][1]["intent_at"]:
                latest[folder] = (key, call)
        for folder, (key, call) in latest.items():
            if call["status"] not in ("SUCCEEDED", "FAILED"):
                continue
            if call.get("host") != ledger.host() or call.get("pid") is None or ledger.process_alive(call["pid"]):
                continue
            agent_folder = Path(call["folder"])
            with file_lock(folder / ".recover.lock"):
                if folder.name in self.store.snapshot().get("reviews", {}):
                    continue
                try:
                    packet = sealed(read(folder / "assignment.json"))
                    receipt_binding = call.get("receipt")
                    receipt = read(verify(receipt_binding, self.root))
                    for binding in packet["evidence"]:
                        verify(binding, self.root)
                    if (folder / "outcome.json").exists():
                        outcome = read(folder / "outcome.json")
                        require(outcome["agent_receipt"] == receipt_binding, "Recovery receipt differs from review")
                        if outcome["status"] == "SUBMITTED":
                            from ...review import validate

                            validate(packet, read(verify(outcome["result"], self.root)))
                    else:
                        outcome = execute(
                            self.root,
                            packet,
                            {"transport": receipt["transport"]},
                            templates=self.template,
                            cached_agent={
                                "call_id": key,
                                "receipt": receipt_binding,
                                "intent": artifact(agent_folder / "send-intent.json", self.root),
                            },
                        )
                except (ValueError, OSError, KeyError):
                    continue  # Incomplete evidence stays pending; never replace it with a paid call.
                case_id, attempt_id = call["case_id"], call["attempt"]
                row = self.store.snapshot()["cases"][case_id]
                if packet["stage"] == "VIDEO":
                    attempt = next(a for a in row["attempts"] if a["id"] == attempt_id)
                    self._record_review_outcome(
                        case_id,
                        attempt_id,
                        packet,
                        outcome,
                        reopen=attempt.get("reopen"),
                        retry=int(attempt.get("review_failures") or 0),
                    )
                elif packet["stage"] == "IMAGE":
                    image_id, _, crop_id = attempt_id.partition("-")
                    image = next(i for i in row["images"] if i["id"] == image_id)
                    with self.store.transaction() as state:
                        state["reviews"][packet["token"]] = {
                            k: outcome.get(k) for k in ("status", "verdict", "failing_checks", "reason", "reviewer")
                        }
                        state["reviews"][packet["token"]].update(
                            case_id=case_id,
                            attempt=image_id,
                            stage="IMAGE",
                            purpose=image["purpose"],
                            **({"crop": crop_id, "scope": "crop"} if crop_id else {}),
                        )
                    if crop_id:
                        I.record_crop_review(self, case_id, image_id, crop_id, packet["token"])
                    else:
                        I.record_review(self, case_id, image_id, packet["token"])
                    I.note_review_failure(self, case_id, image_id, outcome, packet["token"], crop_id=crop_id or None)

    def _carry_settled_verdicts(self):
        """Apply settled call outcomes to pending attempts once. Return the repaired records."""
        state = self.store.snapshot()
        found = []
        for call_id, call in sorted(state.get("calls", {}).items()):
            if call["status"] not in ("SUCCEEDED", "FAILED") or not call.get("attempt"):
                continue
            if call.get("stage") != "VIDEO":
                continue
            row = state["cases"].get(call.get("case_id"))
            if row is None:
                continue
            attempt = next((a for a in row["attempts"] if a.get("call_id") == call_id), None)
            if attempt is None or attempt["status"] not in ("PREPARED", "RUNNING", "INTENT", "UNCERTAIN"):
                continue
            reason = (
                call.get("settlement_reason")
                or call.get("error")
                or f"carried from the call's own {call['status']} verdict"
            )
            with self.store.transaction() as state:
                row, attempt = (
                    state["cases"][call["case_id"]],
                    next(a for a in state["cases"][call["case_id"]]["attempts"] if a.get("call_id") == call_id),
                )
                if call["status"] == "SUCCEEDED":
                    candidate = next(
                        (c for c in ("video.mp4", "video-long.mp4") if (Path(call["folder"]) / c).is_file()), None
                    )
                    output = artifact(Path(call["folder"]) / candidate, self.root) if candidate else None
                    attempt.update(status="GENERATED", output=output, real_model=True, settled_from_evidence=True)
                    row["status"] = "GENERATED"
                else:
                    self._carry_video_send_failure(state, call, attempt, reason, call.get("settlement_evidence"))
                self.store.event(
                    state,
                    "CARRY_SETTLED_VERDICT",
                    case_id=call["case_id"],
                    call_id=call_id,
                    attempt=attempt["id"],
                    status=call["status"],
                )
            found.append({"call_id": call_id, "attempt": attempt["id"], "status": call["status"]})
        return found

    def _interruption_evidence(self, call_id, call, host_exit_codes):
        """A PID or exit code from this host cannot settle another host's call."""
        if call.get("host") not in (None, ledger.host()):
            return None
        if call_id in host_exit_codes:
            return settlement_evidence(
                "process_exit",
                pid=call.get("pid"),
                exit_code=host_exit_codes[call_id],
                reason="the controller's own worker process exited",
            )
        if call.get("pid") is None:
            return None
        if ledger.process_alive(call["pid"]):
            return None
        return settlement_evidence("pid_gone", pid=call["pid"], reason="the sending process is gone on this host")

    def _settle_one(self, call_id, call, evidence):
        """Settle one call from `evidence`, verifying its output first and keeping the ledger rules."""
        folder = Path(call["folder"])
        output, reason = None, f"Call ended without complete output ({_interruption_text(evidence)})"
        if call.get("stage") == "VIDEO":
            output = self._verified_video(folder)
        elif call.get("stage") == "IMAGE":
            output = self._verified_image(folder)
        status = "SUCCEEDED" if output else "FAILED"
        if output:
            reason = ""
        with self.store.transaction() as state:
            record = ledger.settle(
                state, call_id, status, evidence=evidence, output=output, reason=reason, folder=folder
            )
            self._apply_settlement(state, call, call_id, status, output, evidence, reason)
            self.store.event(
                state,
                "SETTLE_FROM_EVIDENCE",
                call_id=call_id,
                status=status,
                evidence_kind=evidence["kind"],
                case_id=call.get("case_id"),
                attempt=call.get("attempt"),
            )
        return record

    def _carry_video_send_failure(self, state, call, attempt, reason, evidence):
        """Record a failed VIDEO send without consuming a quality round.

        Restore the previous case status for a new attempt within the retry budget.
        After exhaustion, wait for an operator decision.
        """
        row = state["cases"][call["case_id"]]
        budget = self.review_retry_budget()
        count = note_send_failure(row, attempt, reason, evidence, budget=budget)
        row["status"] = attempt.get("from_status") or "PROXY_READY"
        if count > budget:
            fail_case(
                row,
                stage="generation",
                failures=count,
                budget=budget,
                reason=f"the VIDEO send failed {count} times ({attempt['call_id']}): {reason}",
                attempt=attempt["id"],
                from_status=attempt.get("from_status") or "PROXY_READY",
                sends=[f["call_id"] for a in row["attempts"] for f in a.get("failed_sends", [])],
            )
            self.store.event(state, "GENERATION_SKIP", case_id=call["case_id"], attempt=attempt["id"], failures=count)

    def _apply_settlement(self, state, call, call_id, status, output, evidence, reason):
        """Carry a settled call onto its attempt and its task, as a normal dispatch or a reconcile would."""
        if status == "SUCCEEDED" and call.get("stage") == "VIDEO":
            row = state["cases"][call["case_id"]]
            attempt = next(a for a in row["attempts"] if a.get("call_id") == call_id)
            attempt.update(status="GENERATED", output=output, real_model=True, settled_from_evidence=True)
            row["status"] = "GENERATED"
        if status == "SUCCEEDED" and call.get("stage") == "IMAGE":
            from .images import open_image

            image = open_image(state["cases"][call["case_id"]], call_id)
            if image is not None and image["status"] in ("PREPARED", "RUNNING", "UNCERTAIN"):
                image.update(status="GENERATED", output=output, real_model=True, settled_from_evidence=True)
        if status == "FAILED" and call.get("stage") == "VIDEO":
            row = state["cases"][call["case_id"]]
            attempt = next((a for a in row["attempts"] if a.get("call_id") == call_id), None)
            if attempt is not None and attempt["status"] in ("PREPARED", "RUNNING", "INTENT", "UNCERTAIN"):
                self._carry_video_send_failure(state, call, attempt, reason, evidence)
        if status == "FAILED" and call.get("stage") == "IMAGE":
            from .images import open_image

            image = open_image(state["cases"][call["case_id"]], call_id)
            if image is not None and image["status"] in ("PREPARED", "RUNNING", "UNCERTAIN"):
                receipt = Path(call["folder"]) / "provider-receipt.json"
                billed = bool(
                    call.get("possibly_billed") or (receipt.is_file() and read(receipt).get("possibly_billed"))
                )
                image.update(status="FAILED", error=reason[:500], settled_from_evidence=True, possibly_billed=billed)
        task_id = f"{'video' if call.get('stage') == 'VIDEO' else 'image'}:{call_id}"
        if state["tasks"].get(task_id, {}).get("status") in ("CLAIMED", "RUNNING"):
            tasks.finish(state, task_id, status, settled_from_evidence=True)

    def _verified_video(self, folder: Path):
        """(output binding, "") when the call folder holds a complete, decodable video of the request."""
        from ...proxy.media import inspect_video

        request = folder / "request.json"
        path = folder / "video.mp4"
        if not (request.is_file() and path.is_file() and path.stat().st_size):
            return None
        try:
            asked = read(request)
            if (folder / "video-long.mp4").is_file() and not (folder / "retime.json").is_file():
                return None  # a long generation that was never sampled back: not reviewable as it is
            inspect_video(
                path,
                frames=asked.get("target_frames") or asked.get("frames"),
                fps=asked.get("fps"),
                size=asked.get("size"),
            )
        except Exception:  # noqa: BLE001 - an unverifiable output is not evidence of success
            return None
        return artifact(path, self.root)

    def _verified_image(self, folder: Path):
        """Verify image dimensions and bytes. A missing provider response precludes success."""
        receipt = folder / "provider-receipt.json"
        if receipt.is_file():
            result = read(receipt)
            if result.get("possibly_billed") or result.get("status") == "FAILED":
                return None
        path = folder / "image.png"
        if not path.is_file() or not path.stat().st_size:
            return None
        try:
            from PIL import Image

            with Image.open(path) as image:
                width, height = image.size
                image.verify()
        except Exception:  # noqa: BLE001
            return None
        if not (64 <= width <= 16384 and 64 <= height <= 16384):
            return None
        return artifact(path, self.root)

    def recover(self):
        """Collect evidence of interrupted work for reconciliation without changing the run."""
        state = self.store.snapshot()
        calls = []
        for book in ("calls", "agent_calls"):
            for call_id, call in sorted(state.get(book, {}).items()):
                if call["status"] in ("SUCCEEDED", "FAILED"):
                    continue  # settled (a reconciled one was settled by an operator)
                calls.append(
                    {
                        "ledger": book,
                        "call_id": call_id,
                        "case_id": call.get("case_id"),
                        "stage": call.get("stage"),
                        "attempt": call.get("attempt"),
                        "status": call["status"],
                        "intent_at": call.get("intent_at"),
                        "settled_at": call.get("settled_at"),
                        "error": call.get("error"),
                        "needs_reconciliation": call["status"] == "UNCERTAIN",
                        "evidence": self._call_evidence(Path(call["folder"])),
                    }
                )
        leases = [
            {
                "task": t["id"],
                "kind": t["kind"],
                "status": t["status"],
                "owner": t.get("lease", {}).get("owner"),
                "expired_at": _iso(t.get("lease", {}).get("expires_at")),
                "payload": t.get("payload"),
            }
            for t in tasks.expired(state)
        ]
        open_intents = [f"{b}:{c}" for b, c, _ in ledger.open_calls(state)]
        settled = self._settled_calls(state)
        return {
            "schema": "worldharness-recovery-report-v1",
            "run": self.config["id"],
            "at": now(),
            "read_only": True,
            "expired_leases": leases,
            "open_calls": open_intents,
            "reconciled": {
                f"{b}:{c}": v.get("status")
                for b in ("calls", "agent_calls")
                for c, v in state.get(b, {}).items()
                if v.get("reconciled")
            },
            "settled_from_evidence": settled,
            "settled_count": len(settled),
            "calls": calls,
            "budgets": {
                "calls_used": ledger.budget_used(state),
                "max_sends": self.send_limit(state=state),
                "frozen_max_sends": self.config["budgets"]["max_sends"],
                "agent_calls": {
                    stage: ledger.budget_used(state, stage, ledger="agent_calls")
                    for stage in ("REVIEW", "PROPOSE", "BUILD")
                },
            },
            "guidance": [
                "An UNCERTAIN call stays charged and is never resent automatically. Decide from the "
                "evidence below, then record it with `aw run reconcile`.",
                "An expired lease means a worker stopped heartbeating; its call is UNCERTAIN until "
                "reconciled. Reconciling never refunds the budget or adds a generation allowance.",
                "FAILED calls are definite: fix the cause and prepare a new attempt (charged again).",
            ],
        }

    def _settled_calls(self, state):
        """The calls the harness settled by itself, with the evidence, for `recover` (read-only)."""
        rows = []
        for name, call_id, call in ((b, k, c) for b in ledger.BOOKS for k, c in sorted(state.get(b, {}).items())):
            if not call.get("settled_from_evidence"):
                continue
            rows.append(
                {
                    "ledger": name,
                    "call_id": call_id,
                    "case_id": call.get("case_id"),
                    "stage": call.get("stage"),
                    "attempt": call.get("attempt"),
                    "status": call["status"],
                    "kind": (call.get("settlement_evidence") or {}).get("kind"),
                    "evidence": call.get("settlement_evidence"),
                    "reason": call.get("settlement_reason", ""),
                    "record": call["settled_from_evidence"],
                }
            )
        return rows

    def _call_evidence(self, folder: Path):
        evidence = {"folder": str(folder), "exists": folder.is_dir()}
        intent = folder / "send-intent.json"
        if intent.is_file():
            value = read(intent)
            pid = value.get("pid")
            evidence["send_intent"] = {
                "at": value.get("at"),
                "pid": pid,
                "automatic_retry": value.get("automatic_retry"),
                "request": value.get("request"),
                "process_alive": _alive(pid) if pid else None,
            }
        for name in (
            "provider-request.json",
            "provider-receipt.json",
            "reconciliation.json",
            "request.json",
            "prompt.txt",
            "conditioning-trace.json",
            "references.jsonl",
            "retime.json",
            "invocation.json",
            "receipt.json",
            "settlement.json",
            "output.json",
            "events.jsonl",
            "stderr.log",
        ):
            path = folder / name
            if path.is_file():
                evidence.setdefault("files", {})[name] = (
                    {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
                    if path.stat().st_size
                    else {"size_bytes": 0}
                )
        for name in ("video.mp4", "video-long.mp4", "image.png"):
            path = folder / name
            if path.is_file():
                evidence.setdefault("outputs", {})[name] = artifact(path)
        return evidence

    def reconcile_call(self, call_id, *, status, evidence, operator, ledger_name=None):
        """Settle an UNCERTAIN call from evidence; never refunds, never resends.

        Reconciling to SUCCEEDED requires the call's output file to exist; its hash is
        recorded and, for a VIDEO call, the case's attempt is marked generated so the
        normal review path can continue.
        """
        require(status in ("SUCCEEDED", "FAILED"), "Reconcile to SUCCEEDED or FAILED")
        require(evidence and operator, "Reconciliation needs evidence and an operator")
        state = self.store.snapshot()
        found = [(name, state[name][call_id]) for name in ("calls", "agent_calls") if call_id in state.get(name, {})]
        require(found, f"Unknown call: {call_id}")
        name, call = found[0]
        require(ledger_name in (None, name), f"{call_id} is in the {name} ledger")
        if call["status"] in ledger.OPEN:
            # A killed sender can leave an open call without recording UNCERTAIN.
            require(
                not _alive(call.get("pid")),
                f"{call_id} is still running (pid {call.get('pid')}); stop it or wait for its lease to lapse",
            )
            with self.store.transaction() as state:
                ledger.mark(
                    state,
                    call_id,
                    "UNCERTAIN",
                    ledger=name,
                    reason=f"process {call.get('pid')} is gone; recorded by reconcile",
                )
                self.store.event(state, "MARK_UNCERTAIN", call_id=call_id, ledger=name, operator=operator)
            call = self.store.snapshot()[name][call_id]
        folder = Path(call["folder"])
        output = None
        if status == "SUCCEEDED":
            for candidate in ("video.mp4", "image.png", "output.json"):
                path = folder / candidate
                if path.is_file():
                    output = artifact(path, self.root) if path.is_relative_to(self.root) else artifact(path)
                    break
            require(output, f"{call_id}: no output file in {folder}; reconcile it as FAILED")
            if call["stage"] == "VIDEO" and output["path"].endswith(".mp4"):
                self._accept_reconciled_video(call_id, call, folder, output)
        with self.store.transaction() as state:
            ledger.reconcile(state, call_id, status, evidence=evidence, operator=operator, ledger=name, output=output)
            # Propagate the failure to the attempt so the scheduler cannot dispatch it again.
            # Image attempts are reconciled by images.sync.
            if status == "FAILED" and call.get("stage") == "VIDEO":
                attempt = next(
                    (a for a in state["cases"][call["case_id"]]["attempts"] if a.get("call_id") == call_id), None
                )
                if attempt is not None and attempt["status"] in ("PREPARED", "RUNNING", "INTENT", "UNCERTAIN"):
                    self._carry_video_send_failure(state, call, attempt, str(evidence)[:500], None)
            if call["stage"] == "VIDEO" and call.get("attempt"):
                task_id = f"video:{call_id}"
                if state["tasks"].get(task_id, {}).get("status") in ("CLAIMED", "RUNNING"):
                    tasks.finish(state, task_id, "SUCCEEDED" if status == "SUCCEEDED" else "FAILED", reconciled=True)
            self.store.event(state, "RECONCILE", call_id=call_id, ledger=name, status=status, operator=operator)
        return read(folder / "reconciliation.json")

    def _accept_reconciled_video(self, call_id, call, folder, output):
        """A reconciled SUCCEEDED video becomes this attempt's output, as a normal dispatch would."""
        require(
            "video-long.mp4" not in {p.name for p in folder.iterdir()} or (folder / "retime.json").is_file(),
            "Long video without a retime map; inspect it first",
        )
        with self.store.transaction() as state:
            row = state["cases"][call["case_id"]]
            attempt = next(a for a in row["attempts"] if a.get("call_id") == call_id)
            require(attempt["status"] in ("PREPARED", "REVIEW_UNCERTAIN"), f"{call_id} is {attempt['status']}")
            attempt.update(status="GENERATED", output=output, real_model=True, reconciled=True)
            row["status"] = "GENERATED"
