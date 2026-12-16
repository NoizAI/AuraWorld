"""Proxy gates, repair decisions and independent video review for a production run."""

from __future__ import annotations

from pathlib import Path

from ...core import artifact, digest, now, read, require, seal, verify, write
from ...core import templates as prompt_templates
from ...core.results import waiting_for
from .attempts import (
    DEFAULT_PROXY_REPAIR_ROUNDS,
    ENCODER_PRODUCTS,
    REVIEW_FAILED_STATES,
    fail_case,
    live_videos,
    send_retryable,
)


class RunReviews:
    """Apply review outcomes without treating a technical failure as a quality verdict."""

    def reopen_review(self, case_id, *, evidence_path, reason, actor):
        """Queue a review of the latest reviewed VIDEO with supplemental evidence.

        Keep the existing verdict and budgets. Adoption waits for the new review.
        """
        text = Path(evidence_path).read_text()
        require(text.strip() and len(text.encode()) <= 12000, "Reopen evidence must be 1-12000 UTF-8 bytes")
        require(20 <= len(reason) <= 1200, "Reopen reason must be 20-1200 characters")
        require(actor, "Reopen needs the actor")
        state = self.store.snapshot()
        row = state["cases"][case_id]
        reviewed = [a for a in row["attempts"] if a["stage"] == "VIDEO" and a.get("review")]
        require(reviewed, f"{case_id} has no reviewed VIDEO")
        attempt = reviewed[-1]
        require(
            attempt is row["attempts"][-1] or attempt["id"] == row["attempts"][-1]["id"],
            f"{case_id}: only the latest attempt can be reopened",
        )
        require(
            (case_id, attempt["id"]) not in self._adopted_attempts(state),
            f"{case_id} {attempt['id']} is adopted; reopen applies to unadopted videos only",
        )
        require(not attempt.get("reopen"), f"{case_id} {attempt['id']} already awaits a re-review")
        folder = self.root / "reviews" / "reopen" / f"{case_id}-{attempt['id']}-{len(attempt.get('reopened', [])) + 1}"
        folder.mkdir(parents=True)
        (folder / "evidence.txt").write_text(text)
        request = seal(
            {
                "schema": "worldharness-review-reopen-v1",
                "case_id": case_id,
                "attempt": attempt["id"],
                "previous_review": attempt["review"],
                "previous_result": artifact(self.root / "reviews" / attempt["review"] / "result.json", self.root),
                "evidence": artifact(folder / "evidence.txt", self.root),
                "reason": reason,
                "actor": actor,
                "note": "A report to verify, not a verdict; the frozen checks and tolerances are unchanged.",
                "at": now(),
            }
        )
        write(folder / "request.json", request)
        with self.store.transaction() as state:
            row = state["cases"][case_id]
            current = next(a for a in row["attempts"] if a["id"] == attempt["id"])
            current["reopen"] = {"request": artifact(folder / "request.json", self.root), "from_status": row["status"]}
            row["status"] = "REVIEW_REOPENED"
            self.store.event(state, "REVIEW_REOPEN", case_id=case_id, attempt=attempt["id"], actor=actor)
        return request

    def review_input(self, case_id, agent_settings=None):
        """Record the bound proxy check locally. Missing evidence blocks approval."""
        from ...review import gate

        state = self.store.snapshot()
        row = state["cases"][case_id]
        require(row["status"] in ("PROXY_READY", "PROXY_REWORK"), f"{case_id} has no rendered proxy")
        binding = (row.get("bindings") or {}).get("proxy_check")
        outcome = gate.decide(self.root, case_id, binding=binding)
        with self.store.transaction() as state:
            state["reviews"][outcome["token"]] = {
                "status": outcome["status"],
                "verdict": outcome.get("verdict"),
                "failing_checks": outcome.get("failing_checks") or [],
                "reason": outcome.get("reason"),
                "reviewer": "code:proxy-check",
                "case_id": case_id,
                "attempt": "input",
                "stage": "INPUT",
            }
            record = {
                "token": outcome["token"],
                "status": outcome["status"],
                "verdict": outcome.get("verdict"),
                "proxy_sha256": (row.get("bindings") or {}).get("proxy", {}).get("sha256"),
            }
            if outcome.get("issues"):
                record["issues"] = outcome["issues"]
            state["cases"][case_id].setdefault("input_reviews", []).append(record)
        return outcome

    def input_reviews(self, case_ids, agent_settings=None):
        """Return each case's program gate verdict or status, reusing results for identical proxy bytes."""
        state = self.store.snapshot()
        out = {}
        for case_id in case_ids:
            row = state["cases"][case_id]
            sha = (row.get("bindings") or {}).get("proxy", {}).get("sha256")
            done = next((r for r in reversed(row.get("input_reviews", [])) if r.get("proxy_sha256") == sha), None)
            if done:
                out[case_id] = done.get("verdict") or done["status"]
                continue
            outcome = self.review_input(case_id, agent_settings)
            out[case_id] = outcome.get("verdict") or outcome["status"]
        return out

    def proxy_repair_budget(self) -> int:
        """How many re-render-and-review rounds the INPUT repair loop may spend."""
        return int(self.config["budgets"].get("max_proxy_repair_rounds", DEFAULT_PROXY_REPAIR_ROUNDS))

    def proxy_repair_rounds_spent(self, state=None) -> int:
        """The repair rounds spent on this run's proxies, read back from the case records."""
        state = state or self.store.snapshot()
        return max((len(row.get("proxy_repairs") or []) for row in state["cases"].values()), default=0)

    @staticmethod
    def proxy_content_signature(bindings) -> str:
        """Hash rendered content without H.264 files, whose bytes can differ for identical frames."""
        excluded = {"proxy"} | {name for _file, name in ENCODER_PRODUCTS}
        return digest({name: art["sha256"] for name, art in (bindings or {}).items() if name not in excluded})

    def proxy_review_round(self, case_id, state=None):
        """Return the one-based proxy round, including every recorded repair."""
        state = state or self.store.snapshot()
        return len(state["cases"][case_id].get("proxy_repairs") or []) + 1

    def _record_proxy_repair(
        self,
        case_id,
        *,
        round_index,
        state_after,
        previous_sha,
        verdict=None,
        failing_checks=(),
        review=None,
        reviewed_signature=None,
        content_signature=None,
    ):
        """Append the superseded verdict and both render signatures to the case's repair history."""
        record = {
            "round": round_index,
            "at": now(),
            "state": state_after,
            "previous_proxy_sha256": previous_sha,
            "verdict_before": verdict,
            "failing_checks_before": list(failing_checks),
            "review": review,
            "reviewed_signature": reviewed_signature,
            "content_signature": content_signature,
            "note": "One automatic INPUT repair round: the proxy was rendered again and reviewed afresh.",
        }
        with self.store.transaction() as state:
            state["cases"][case_id].setdefault("proxy_repairs", []).append(record)
            self.store.event(
                state,
                "PROXY_REPAIR_ROUND",
                case_id=case_id,
                round=round_index,
                repair_state=state_after,
                previous_proxy_sha256=previous_sha,
            )
        return record

    def repair_input_reviews(self, case_ids, agent_settings):
        """Repair failed proxy checks within the per-case budget.
        Compare content as well as bytes to stop on unchanged renders despite encoder variation.
        Missing reports block review because they cannot establish a quality defect."""
        budget = self.proxy_repair_budget()
        return {case_id: self._repair_one_input(case_id, agent_settings, budget) for case_id in case_ids}

    def _judged_proxy_content(self, case_id):
        """Read content signatures from previous repair rounds so resumed runs skip identical renders."""
        signatures = set()
        for repair in self.store.snapshot()["cases"][case_id].get("proxy_repairs") or []:
            signatures |= {repair.get("reviewed_signature"), repair.get("content_signature")}
        return signatures - {None}

    def _repair_one_input(self, case_id, agent_settings, budget):
        """The bounded INPUT repair loop of one case (see `repair_input_reviews`)."""
        judged = self._judged_proxy_content(case_id)
        while True:
            row = self.store.snapshot()["cases"][case_id]
            before = row.get("bindings") or {}
            before_sha = before.get("proxy", {}).get("sha256")
            before_content = self.proxy_content_signature(before)
            spent = len(row.get("proxy_repairs") or [])
            if before_content in judged:
                # Re-encoding identical frames leaves their content signature unchanged.
                return self._stop_repair(case_id, "UNCHANGED", spent, before_sha, before_content, budget)
            verdict = self.input_reviews([case_id], agent_settings)[case_id]
            judged.add(before_content)
            if verdict == "PASS":
                return "PASS"
            if verdict != "REWORK":
                return "BLOCKED"  # no quality verdict: not the proxy's fault
            # Refresh the review token and failed checks after the gate decision.
            row = self.store.snapshot()["cases"][case_id]
            spent = len(row.get("proxy_repairs") or [])
            if spent >= budget:
                return "CAPPED"
            latest = next((r for r in reversed(row.get("input_reviews", []))), None)
            failing = list(
                self.store.snapshot().get("reviews", {}).get((latest or {}).get("token"), {}).get("failing_checks")
                or []
            )
            self.render_proxies([case_id])
            after = self.store.snapshot()["cases"][case_id].get("bindings") or {}
            after_content = self.proxy_content_signature(after)
            record = dict(
                round_index=spent + 1,
                previous_sha=before_sha,
                verdict=verdict,
                failing_checks=failing,
                review=(latest or {}).get("token"),
                reviewed_signature=before_content,
                content_signature=after_content,
            )
            if not self._report_usable(case_id):
                # A readable report with failed checks can still proceed to the next round.
                self._record_proxy_repair(case_id, state_after="CPU_CHECK_FAILED", **record)
                return "CPU_CHECK_FAILED"
            if after_content in judged:
                self._record_proxy_repair(case_id, state_after="UNCHANGED", **record)
                return "UNCHANGED"
            self._record_proxy_repair(case_id, state_after="RE_RENDERED", **record)

    def _report_usable(self, case_id) -> bool:
        """Check that the bound proxy report is readable and contains an issues list."""
        binding = (self.store.snapshot()["cases"][case_id].get("bindings") or {}).get("proxy_check")
        try:
            path = verify(binding, self.root) if binding else None
            return bool(path) and read(path).get("issues") is not None
        except Exception:  # noqa: BLE001 - an unusable report is a failure of the measurement
            return False

    def _stop_repair(self, case_id, state_after, spent, before_sha, content, budget):
        """Stop a repair loop at a proxy whose content is already judged, recording why."""
        if spent < budget:
            self._record_proxy_repair(
                case_id,
                round_index=spent + 1,
                state_after=state_after,
                previous_sha=before_sha,
                reviewed_signature=content,
            )
        return state_after

    def input_review_failures(self, case_ids, state=None):
        """Return the latest verdict, status, round and failing checks for each case.

        Prefer a matching proxy hash. A re-encode can change the hash while leaving
        the verdict and failures applicable.
        """
        state = state or self.store.snapshot()
        out = {}
        for case_id in case_ids:
            row = state["cases"][case_id]
            sha = (row.get("bindings") or {}).get("proxy", {}).get("sha256")
            reviews = row.get("input_reviews", [])
            record = next((r for r in reversed(reviews) if r.get("proxy_sha256") == sha), None) or (
                reviews[-1] if reviews else None
            )
            if not record:
                continue
            review = state.get("reviews", {}).get(record.get("token"), {})
            out[case_id] = {
                "verdict": record.get("verdict") or record.get("status"),
                "status": record.get("status"),
                "round": self.proxy_review_round(case_id, state),
                "failing_checks": list(review.get("failing_checks") or []),
            }
        return out

    def review(self, case_id, attempt_id, agent_settings):
        """Review one attempt and apply its quality label. Only technical failures may be retried."""
        state = self.store.snapshot()
        attempt = next(a for a in state["cases"][case_id]["attempts"] if a["id"] == attempt_id)
        reopen = attempt.get("reopen")
        require(attempt["status"] == "GENERATED" or reopen, "Only a generated or reopened attempt can be reviewed")
        return self._one_review(case_id, attempt, agent_settings, reopen=reopen, retry=0)

    def _one_review(self, case_id, attempt, agent_settings, *, reopen=None, retry=0):
        """One charged review call on this attempt and the state it leaves behind."""
        from ...review import assign, execute
        from .imported import identity_evidence

        self = self.for_case(case_id)
        state = self.store.snapshot()
        require(
            not self.pending_agent_calls(case_id, state),
            "Execution failed; earlier agent results are pending settlement",
        )
        row = state["cases"][case_id]
        reviewer = f"{agent_settings['transport']}:{agent_settings.get('model', agent_settings['transport'])}"
        packet = assign(
            self.root,
            case=self.case(case_id),
            attempt=attempt,
            policy=self.config["policy"],
            stage="VIDEO",
            reviewer=reviewer,
            producer="generator:" + self.config["renderer"]["name"],
            media={
                "video": self.root / attempt["output"]["path"],
                "proxy": self.root / row["bindings"]["proxy"]["path"],
                "gt": self.scene.reference,
                **(
                    {"controls": verify(row["bindings"]["controls"], self.root)}
                    if row["bindings"].get("controls")
                    else {}
                ),
            },
            frames=self.config["proxy"]["frames"],
            fps=self.config["proxy"]["fps"],
            reopen=read(self.root / reopen["request"]["path"]) if reopen else None,
            semantics=self.scene.semantics,
            extra_evidence=identity_evidence(self, case_id),
        )
        runner = self.charged_agent(
            f"review-{packet['token']}", stage="REVIEW", limit=None, case_id=case_id, attempt=attempt["id"]
        )
        outcome = execute(self.root, packet, agent_settings, call_agent=runner, templates=self.template)
        self._record_review_outcome(case_id, attempt["id"], packet, outcome, reopen=reopen, retry=retry)
        if outcome.get("verdict") == "REWORK" and agent_settings.get("transport") != "fixture":
            self._note_lessons(case_id, attempt["id"], outcome, agent_settings)
        return outcome

    def _note_lessons(self, case_id, attempt_id, outcome, agent_settings):
        """Track recurring defects. A failed clarification leaves the verdict intact."""
        from ...agents import AgentCall
        from ...review import lessons

        def wording(structure, error_type, reasons, existing):
            from ...core import digest

            key = digest([structure, error_type, reasons])[:12]
            runner = self.charged_agent(
                f"clarify-{key}", stage="REVIEW", limit=None, case_id=case_id, attempt=attempt_id
            )
            template = self.generation_templates.optional(lessons.TEMPLATE) or prompt_templates.load(lessons.TEMPLATE)
            call = AgentCall(
                role="reviewer",
                system=template.fill(),
                schema=lessons.SCHEMA,
                templates=[template.binding],
                prompt=lessons.clarifier_request(self.scene, structure, error_type, reasons, existing),
            )
            result = runner(call, agent_settings, self.root / "lessons" / f"clarify-{key}")
            require(result.status == "SUCCEEDED", f"clarifier call {result.status}")
            return result.output["text"] if result.output.get("add") else None

        try:
            added = lessons.note_review(self, case_id, read(self.root / outcome["result"]["path"]), wording=wording)
        except Exception as error:  # noqa: BLE001 - a lesson is never a reason to lose a verdict
            with self.store.transaction() as state:
                self.store.event(state, "LESSON_NOT_RECORDED", case_id=case_id, reason=str(error)[:300])
            return
        if added:
            with self.store.transaction() as state:
                self.store.event(state, "SCENE_CLARIFICATION_ADDED", case_id=case_id, ids=[a["id"] for a in added])

    def _record_review_outcome(self, case_id, attempt_id, packet, outcome, *, reopen, retry):
        """Apply the outcome to the review, attempt and case.

        Submitted verdicts assign PASS or REWORK. A technical failure leaves the case
        unlabeled and awaiting a retry or, after budget exhaustion, operator input.
        """
        with self.store.transaction() as state:
            state["reviews"][packet["token"]] = {
                k: outcome.get(k) for k in ("status", "verdict", "failing_checks", "reason", "reviewer")
            }
            state["reviews"][packet["token"]].update(case_id=case_id, attempt=attempt_id)
            row = state["cases"][case_id]
            attempt = next(a for a in row["attempts"] if a["id"] == attempt_id)
            if reopen:
                done = attempt.pop("reopen")
                attempt.setdefault("reopened", []).append(
                    {**done, "review": packet["token"], "status": outcome["status"]}
                )
            if outcome["status"] == "SUBMITTED":
                # The reviewer decides; its verdict labels the attempt and the case.
                verdict = outcome["verdict"]
                attempt.update(status=verdict, review=packet["token"])
                row["status"] = verdict
                row.pop("failure", None)
                row["capped"] = verdict == "REWORK" and len(live_videos(row)) >= self.config["budgets"]["max_rounds"]
                return
            # FAILED and UNCERTAIN reviews carry no quality label; an UNCERTAIN one also blocks a
            # new review of this attempt until it is reconciled. Each further failure on this same
            # attempt is one retry; past the budget the case is skipped.
            failures = int(attempt.get("review_failures") or 0) + 1
            history = attempt.setdefault("failed_reviews", [])
            history.append(
                {
                    "review": packet["token"],
                    "status": outcome["status"],
                    "reason": str(outcome.get("reason", ""))[:500],
                    "retry": retry,
                }
            )
            attempt.update(
                review_failures=failures,
                status="REVIEW_UNCERTAIN" if outcome["status"] == "UNCERTAIN" else "REVIEW_FAILED",
            )
            budget = self.review_retry_budget()
            fail_case(
                row,
                stage="review",
                failures=failures,
                budget=budget,
                attempt=attempt_id,
                reason=f"the review call failed {failures} times ({', '.join(h['status'] for h in history)})",
                reviews=[h["review"] for h in history],
            )
            if failures > budget:
                self.store.event(state, "REVIEW_SKIP", case_id=case_id, attempt=attempt_id, failures=failures)

    def retryable_sends(self, state=None):
        """The cases whose VIDEO send failed definitely and are within the send-retry budget."""
        state = state or self.store.snapshot()
        adopted = self._adopted_attempts(state)
        return [
            case_id
            for case_id in sorted(state["cases"])
            if send_retryable(self, case_id, state)
            and (case_id, state["cases"][case_id]["attempts"][-1]["id"]) not in adopted
        ]

    def review_retry_budget(self) -> int:
        return int(self.config["budgets"].get("review_retry_budget", 2))

    def failed_review_attempt(self, case_id, state=None):
        """The latest attempt whose review call failed technically, or None.

        Only the latest attempt can be re-reviewed (the same rule as `reopen_review`).
        """
        state = state or self.store.snapshot()
        attempts = state["cases"][case_id]["attempts"]
        if not attempts:
            return None
        attempt = attempts[-1]
        if attempt["stage"] != "VIDEO" or attempt["status"] not in REVIEW_FAILED_STATES:
            return None
        return attempt

    def review_retryable(self, case_id, state=None) -> bool:
        """Check whether a failed review can retry within the current attempt's allowance."""
        state = state or self.store.snapshot()
        row = state["cases"][case_id]
        if waiting_for(row) != "retry" or (row.get("failure") or {}).get("stage", "review") != "review":
            return False
        attempt = self.failed_review_attempt(case_id, state)
        if not attempt or self.pending_agent_calls(case_id, state):
            return False
        for failure in attempt.get("failed_reviews", []):
            if failure["status"] != "UNCERTAIN":
                continue
            prefix = f"review-{failure['review']}"
            calls = [
                c for key, c in state.get("agent_calls", {}).items() if key == prefix or key.startswith(prefix + "-t")
            ]
            if not calls or any(c["status"] != "FAILED" for c in calls):
                return False  # A recovered success must be consumed, never replaced by a new judgement.
        return int(attempt.get("review_failures") or 0) <= self.review_retry_budget()

    def retryable_reviews(self, state=None):
        """The cases whose review failed technically, are within budget and are not adopted."""
        state = state or self.store.snapshot()
        adopted = self._adopted_attempts(state)
        out = []
        for case_id in sorted(state["cases"]):
            if not self.review_retryable(case_id, state):
                continue
            attempt = self.failed_review_attempt(case_id, state)
            if (case_id, attempt["id"]) not in adopted:
                out.append(case_id)
        return out

    def retry_review(self, case_id, agent_settings, *, retry=None):
        """Charge a new review for a definite failure. Resolve uncertain calls first."""
        self.settle_calls()
        state = self.store.snapshot()
        require(
            self.review_retryable(case_id, state),
            f"{case_id} has no review retry due (status {state['cases'][case_id]['status']}, "
            f"budget {self.review_retry_budget()})",
        )
        attempt = self.failed_review_attempt(case_id, state)
        return self._one_review(
            case_id,
            attempt,
            agent_settings,
            reopen=None,
            retry=int(attempt.get("review_failures") or 0) if retry is None else retry,
        )

    def unskip_review(self, case_id, *, actor, reason):
        """Put a FAILED review that waits for the user back into the review queue with a fresh budget.

        The earlier failed reviews and the skip stay in the records as history. The video is
        unchanged, so this asks a new review question of the same bytes; it grants nothing.
        """
        require(actor and reason, "Unskipping a review needs an actor and a reason")
        state = self.store.snapshot()
        row = state["cases"][case_id]
        require(
            waiting_for(row) == "user" and (row.get("failure") or {}).get("stage", "review") == "review",
            f"{case_id} is not a review failure waiting for the user ({row['status']})",
        )
        attempt = self.failed_review_attempt(case_id, state)
        require(attempt, f"{case_id} has no technically failed review to retry")
        with self.store.transaction() as state:
            row = state["cases"][case_id]
            current = next(a for a in row["attempts"] if a["id"] == attempt["id"])
            # The budget is per attempt and a skip exhausted it; the operator restarts the count
            # (the failures themselves stay in `failed_reviews`).
            current["review_failures"] = 0
            fail_case(
                row,
                stage="review",
                failures=0,
                budget=self.review_retry_budget(),
                attempt=attempt["id"],
                reason="reopened for review by " + actor,
                waiting="retry",
            )
            row.setdefault("unskipped", []).append(
                {"actor": actor, "reason": reason, "attempt": attempt["id"], "at": now()}
            )
            self.store.event(state, "REVIEW_UNSKIP", case_id=case_id, attempt=attempt["id"], actor=actor)
        return {"case_id": case_id, "attempt": attempt["id"], "status": "FAILED", "waiting": "retry"}
