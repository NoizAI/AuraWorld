"""Prepare reusable identities, meshes and reference images for planned subjects."""

from __future__ import annotations

import random
from pathlib import Path
from threading import Event

from ...core import HarnessError, Store, artifact, read, require, sealed, verified_read, verify
from ...core.paths import data_root
from . import library


class ImageServiceUnavailable(HarnessError):
    """A service outage leaves the subject plan valid for a later advance."""


class BatchSubjects:
    """Resolve subject assets before rendering any case that uses them."""

    def _groups(self):
        return {e.get("parent") or e["id"].split("/")[0] for e in self.scene.world["entities"]}

    def _assign_person(self, state, cid, subject):
        """Balance the frozen catalog across cases and bind the description with the identity."""
        pool = self.config["person_identity_pool"]
        key = f"{cid}/{subject['id']}"
        member = library.choose_person(
            pool,
            state["subjects"],
            seed=self.config["seed"],
            key=key,
            order=state["cases"][cid].get("slot", {}).get("person_identity_ids", []),
        )
        state["subjects"][key] = {
            "variant": member["id"],
            "folder": member["folder"],
            "identity_pool": True,
            "reused": True,
            "existing": len(pool["members"]),
        }
        subject["description"] = member["description"]

    def prepare_subject_geometry(self, case_ids):
        """Match assigned proxy geometry to its plan, preserving reference identity and provenance."""
        state = self.store.snapshot()
        for cid in sorted(case_ids):
            for subject in state["cases"][cid]["plan"]["subjects"]:
                if subject["kind"] == "person":
                    continue
                key = f"{cid}/{subject['id']}"
                previous = state["subjects"][key]
                record = {**sealed(read(Path(previous["folder"]) / "variant.json")), "folder": previous["folder"]}
                revised = library.prepare_variant(record, subject.get("shape"), subject["size_m"])
                if revised:
                    with self.store.transaction() as st:
                        st["subjects"][key] = {
                            **previous,
                            "variant": revised["id"],
                            "folder": revised["folder"],
                            "previous_assignment": previous,
                            "proxy_upgrade": revised["provenance"]["topology"],
                        }
                        Store.event(
                            st,
                            "SUBJECT_TEMPLATE_UPGRADED",
                            subject=key,
                            previous=previous["variant"],
                            current=revised["id"],
                            model_calls=0,
                        )

    def subjects(self, agents: dict, providers: dict) -> bool:
        """A library variant for every subject of every planned case (reused, or made now).

        Reuse-or-new is decided case by case in a fixed order (deterministic for the seed); the new
        variants are then made in parallel, each one image call plus, for animals and objects, either
        a code-assembled shape (default) or one charged mesh call (`subject_mesh: "agent"`)."""
        if self.config.get("split") != "test":
            self.clean_gt(providers)
        state = self.store.snapshot()
        rng = random.Random(f"{self.config['seed']}-{state['round']}-subjects")
        pending, jobs = {}, []
        for cid, row in sorted(state["cases"].items()):
            if row["status"] != "PLANNED":
                continue
            for s in row["plan"]["subjects"]:
                key = f"{cid}/{s['id']}"
                if key in state["subjects"]:
                    continue
                category = library.category_key(s["category"])
                profile = self.config.get("subject_profiles", {}).get(category)
                pool = self.config.get("person_identity_pool", {})
                if (
                    s["kind"] == "person"
                    and pool.get("members")
                    and (not profile or profile.get("identity_selection") == "pool")
                ):
                    with self.store.transaction() as st:
                        bound = next(
                            person for person in st["cases"][cid]["plan"]["subjects"] if person["id"] == s["id"]
                        )
                        self._assign_person(st, cid, bound)
                    continue
                if profile is not None:
                    require(s["kind"] == "person", "Bound appearance profile requires a person")
                    if profile.get("variant"):
                        pinned = sealed(verified_read(profile["variant"], self.root))
                        verify(pinned["reference"])
                        with self.store.transaction() as st:
                            st["subjects"][key] = {
                                "variant": pinned["id"],
                                "folder": profile["variant_folder"],
                                "reused": True,
                                "profile": category,
                                "existing": 1,
                            }
                        continue
                    existing = next(
                        (r for r in self.store.snapshot()["subjects"].values() if r.get("profile") == category), None
                    )
                    if existing:
                        with self.store.transaction() as st:
                            st["subjects"][key] = {**existing, "reused": True}
                    else:
                        made = self._new_variant(cid, s, agents, providers)
                        if made is None:
                            with self.store.transaction() as st:
                                if st["stage"] == "BLOCKED":
                                    return False
                                st["cases"][cid].update(
                                    status="SUBJECT_FAILED",
                                    problems=[f"Bound profile {category} could not be generated"],
                                )
                            continue
                        with self.store.transaction() as st:
                            st["subjects"][key] = {
                                "variant": made["id"],
                                "folder": made["folder"],
                                "reused": False,
                                "profile": category,
                                "existing": 0,
                            }
                    continue
                choice = library.choose(
                    category,
                    s["kind"],
                    rng,
                    pending=pending.get(category, 0),
                    rule=self.config["library_rule"],
                    shape=s.get("shape") if self.config.get("human_motion_policy") == "contact-phases-v2" else None,
                )
                if "reuse" in choice:
                    variant = choice["reuse"]
                    with self.store.transaction() as st:
                        st["subjects"][key] = {
                            "variant": variant["id"],
                            "folder": variant["folder"],
                            "reused": True,
                            "existing": choice["existing"],
                        }
                else:
                    pending[category] = pending.get(category, 0) + 1
                    jobs.append((cid, s, key, choice["existing"]))

        stopped = Event()

        def make(job):
            if stopped.is_set():
                return
            cid, s, key, existing = job
            try:
                made = self._new_variant(cid, s, agents, providers)
            except ImageServiceUnavailable:
                stopped.set()
                raise
            except Exception as error:  # noqa: BLE001 - recorded on the case; other subjects go on
                made, why = None, f"{type(error).__name__}: {error}"[:500]
            else:
                why = "no reference or proxy could be made within the allowed calls"
            with self.store.transaction() as st:
                if made is None:
                    if st["stage"] == "BLOCKED":
                        stopped.set()
                        return
                    st["cases"][cid].update(status="SUBJECT_FAILED", problems=[f"subject {s['id']}: {why}"])
                else:
                    st["subjects"][key] = {
                        "variant": made["id"],
                        "folder": made["folder"],
                        "reused": False,
                        "existing": existing,
                    }

        if jobs:
            from concurrent.futures import ThreadPoolExecutor
            from ...providers import require_image

            require_image(providers)
            with ThreadPoolExecutor(max(1, min(len(jobs), int(self.config.get("subject_workers", 8))))) as pool:
                list(pool.map(make, jobs))
        state = self.store.snapshot()
        if state["stage"] != "BLOCKED":
            self.prepare_subject_geometry(
                [cid for cid, row in state["cases"].items() if row["status"] == "PLANNED"]
            )
            from .proxy_builder import ready as construction_ready

            self._set("PROXY_BUILD" if construction_ready(self) else "COMPILE", waiting=None)
        return True

    def _new_variant(self, cid, s, agents, providers) -> dict | None:
        key = f"{cid}-{s['id']}-r{self.store.snapshot()['round']:02d}"
        size = "x".join(f"{v:.2f}" for v in s["size_m"]) + " m (width x depth x height)"
        pose = (
            "Standing upright, arms relaxed at the sides, facing three-quarters to the viewer. "
            if s["kind"] == "person"
            else "Standing in its natural resting pose, side-on to three-quarter view. "
            if s["kind"] == "animal"
            else ""
        )
        prompt = self.template("batch/subject-reference").fill(
            kind=s["kind"], description=s["description"], size=size, pose=pose
        )
        profile = self.config.get("subject_profiles", {}).get(library.category_key(s["category"]))
        request = {"schema": "worldharness-image-request-v1", "mode": "generate", "prompt": prompt, "size": "1024x1024"}
        if profile:
            request.update(
                mode="edit",
                images=[str(verify(profile["reference"], self.root))],
                prompt=prompt
                + "\nUse the supplied identity reference as authoritative: preserve its face, hair, clothing and accessories. "
                "Produce one full-body standing person, not a collage or multiple people. " + profile["description"],
            )
        image = self._image(f"reference-{key}", request, providers)
        if image is None:
            return None
        asset, mesh_call = None, None
        if s["kind"] != "person":
            if self.config.get("subject_mesh", "template") == "agent":
                asset, mesh_call = self._mesh(key, s, image, agents), f"mesh-{key}"
            else:
                from .templates import build

                asset = build(s.get("shape") or "box", s["size_m"], image, artifact(image))
            if asset is None:
                return None
        return library.add(
            category=s["category"],
            kind=s["kind"],
            description=s["description"],
            size_m=s["size_m"],
            reference=image,
            rgba=library.dominant_rgba(image),
            asset=asset,
            provenance={
                "batch": self.config["id"],
                "case": cid,
                "subject": s["id"],
                "image_call": f"reference-{key}",
                "mesh_call": mesh_call,
                "shape": s.get("shape"),
                "profile": profile,
            },
        )

    def gt_subject(self) -> dict | None:
        """The photograph's own subject as the world build traced it (module/layout.json `subject`)."""
        layout = self.root / "inputs" / "scene" / "module" / "layout.json"
        return (read(layout).get("subject") or None) if layout.is_file() else None

    def gt_photograph(self) -> Path | None:
        """Prefer the unobstructed reference when one is available."""
        clean = self.first_frame()
        return clean if clean is not None else self.scene.photograph

    def first_frame(self) -> Path | None:
        """Avoid showing a traced foreground subject twice in the opening frame."""
        if self.scene.photograph is None:
            return None
        if self.scene.spec.get("video_reference") or self.gt_subject() is None:
            return self.scene.reference
        from ...core import sha256_file

        path = data_root() / "gt-clean" / sha256_file(self.scene.photograph) / "aligned.png"
        return path if path.is_file() else None

    def clean_gt(self, providers) -> Path | None:
        """Create a clean reference only for a traced subject missing a packaged edit."""
        if self.scene.photograph is None or self.scene.spec.get("video_reference") or self.gt_subject() is None:
            return self.first_frame()
        from ..world import people

        subject = self.gt_subject()
        # A resumed batch must use the prompt it froze, even after a template move.
        key = "worldbuild/subject-removal"
        if key not in self.config["prompt_templates"]:
            key = "batch/gt-clean"
        prompt = self.template(key).fill(subject=subject.get("label") or subject.get("kind", "person"))
        made, why = people.without_subject(
            self.scene.photograph,
            people.subject_pixels(subject, self.scene.spec["gt_camera"]),
            lambda request: self._image("gt-clean", request, providers),
            prompt,
        )
        if made is None:
            with self.store.transaction() as state:
                state["gt_clean_error"] = why
        return made

    def _mesh(self, key, s, image: Path, agents) -> dict | None:
        from .mesh import JSON_SCHEMA, compile_recipe, fits

        size = f"[{s['size_m'][0]:.3f}, {s['size_m'][1]:.3f}, {s['size_m'][2]:.3f}] m"
        pose_note = (
            "An animal stands on its feet in a neutral pose; legs reach z = 0."
            if s["kind"] == "animal"
            else "An object rests in its natural upright orientation."
        )
        prompt = self.template("batch/subject-mesh").fill(
            kind=s["kind"], description=s["description"], size=size, pose_note=pose_note
        )
        feedback = ""
        for attempt in range(2):
            output = self._charged_agent(
                f"mesh-{key}" + (f"-fix{attempt}" if attempt else ""),
                "subject_builder",
                system="You build coarse 3D proxies from reference images. Answer with JSON only.",
                prompt=prompt + feedback,
                schema=JSON_SCHEMA,
                images=[image],
                agents=agents,
                stage="BUILD",
            )
            if output is None:
                return None
            try:
                asset = compile_recipe(output, reference=artifact(image))
            except ValueError as error:
                feedback = f"\n\nYour previous recipe was refused: {error}. Fix it."
                continue
            wrong = fits(asset, s["size_m"])
            if not wrong:
                return asset
            feedback = "\n\nYour previous recipe has the wrong size: " + "; ".join(wrong) + ". Fix it."
        return None

    def variant(self, cid, sid, *, state=None) -> dict:
        """A case subject's library variant, resolved for the compiler."""
        if state is None:
            state = self.store.snapshot()
        record = state["subjects"][f"{cid}/{sid}"]
        folder = Path(record["folder"])
        row = sealed(read(folder / "variant.json"))
        plan = state["cases"][cid]["plan"]
        planned = next(s for s in plan["subjects"] if s["id"] == sid)
        out = {
            "id": row["id"],
            "kind": row["kind"],
            "size_m": planned["size_m"] if row["kind"] == "person" else row["size_m"],
            "reference": {"path": str(folder / "reference.png"), "sha256": row["reference"]["sha256"]},
            "rgba": row["rgba"],
            "reused": record["reused"],
        }
        if row["kind"] == "person":
            if self.config.get("person_proxy_colour_policy") == "nearby-contrast-v1":
                positions = [k["at"] for p in plan.get("people", []) if p["subject"] == sid for k in p.get("path", [])]
                actor = plan.get("interaction_execution", {}).get("definition", {}).get("actor", {})
                if not positions and actor.get("id") == sid:
                    positions = [k["position"] for k in actor.get("keys", [])]
                if getattr(self, "_colour_scene", None) is not self.scene:
                    self._colour_bounds = library.colour_bounds(self.scene.world)
                    self._colour_scene = self.scene
                out["rgba"] = library.person_proxy_rgba(
                    self._colour_bounds, positions, seed=self.config["seed"], key=f"{cid}/{sid}"
                )
            if record.get("identity_pool"):
                verify(row["reference"])
                out.update(identity_pool=True, description=row["description"])
        if row.get("asset"):
            out["asset_record"] = sealed(read(folder / "asset.json"))
        return out
