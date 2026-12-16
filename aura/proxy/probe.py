"""Check camera clearance and subject penetration against the exported scene meshes.

Oriented boxes conservatively bound rounded parts, so shallow contacts have a
tolerance. A ray parity test catches complete enclosures that surface queries miss.
"""
from __future__ import annotations

import numpy as np

from ..core import require
from ..world.geometry import rotate

try:  # pybullet is an optional "render" dependency
    import pybullet as p
except ImportError:  # pragma: no cover - reported by `aw doctor`
    p = None

HIDDEN = [0, 0, -1000]


def bind_first_person_eye(case, *, gt_eye=None):
    """Bind an intended self view to its tracked head when independent interpolators drift apart.

    Only a single non-following actor whose camera stays within half a metre is eligible. Distant
    observers and ambiguous views retain their original camera. The GT first frame remains exact.
    """
    if case.get('proxy_viewpoint') != 'first_person' or case.get('proxy_follow') is not False:
        return None
    people = [m['id'] for m in case.get('motion_subjects', []) if m.get('kind') == 'articulated_person']
    if len(people) != 1:
        return None
    owner = people[0]
    track = case.get('entity_tracks', {}).get(owner+'-head', {})
    keys = case.get('camera', {}).get('eye', [])
    poses, times = track.get('poses', []), track.get('times', [])
    if not keys or len(keys) != len(poses) or len(times) != len(keys):
        return None
    if not np.allclose([t for t,_ in keys], times, atol=1e-7) or any(not p.get('exists',True) for p in poses):
        return None
    positions = np.asarray([p['position'] for p in poses])
    distances = np.linalg.norm(np.asarray([v for _,v in keys])-positions, axis=1)
    if distances.max() > .5 or np.median(distances) > .25:
        return None
    # The mesh centre is below the eye and its lower boundary touches the upper torso. Position
    # the eye in the upper face so the camera clearance sphere does not clip its own neck.
    case['camera']['eye'] = [[t,(p+[0.,0.,.08]).tolist()] for (t,_),p in zip(keys,positions)]
    if case.get('start') == 'gt' and gt_eye is not None:
        case['camera']['eye'][0][1] = list(gt_eye)
    binding = {'owner':owner,'max_original_offset_m':float(distances.max()),
               'head_to_eye_offset_m':[0.,0.,.08],
               'source':'tracked head; exact GT opening preserved'}
    case['camera_owner_binding'] = binding
    return binding


def first_person_self_entities(case):
    """Only the tracked head containing this single-person viewpoint for the whole clip.

    Following another person, external views, and ambiguous multi-person views keep every contact.
    Other body parts, other actors and environment geometry remain collidable.
    """
    if case.get('proxy_viewpoint') != 'first_person' or case.get('proxy_follow') is not False:
        return set()
    people = [m['id'] for m in case.get('motion_subjects', []) if m.get('kind') == 'articulated_person']
    if len(people) != 1:
        return set()
    owner = people[0]
    head = next((e for e in case.get('additions', [])
                 if e['id'] == owner+'-head' and e.get('motion_subject') == owner), None)
    if not head:
        return set()
    track = case.get('entity_tracks', {}).get(head['id']) or {}
    keys = case.get('camera', {}).get('eye', [])
    poses, times = track.get('poses', []), track.get('times', [])
    if not keys or len(keys) != len(poses) or len(times) != len(keys):
        return set()
    if not np.allclose([t for t, _ in keys], times, atol=1e-7):
        return set()
    if any(not p.get('exists', True) for p in poses):
        return set()
    distances = np.linalg.norm(np.asarray([v for _, v in keys])-np.asarray([p['position'] for p in poses]), axis=1)
    return {head['id']} if np.all(distances <= .22) else set()


def _collidable(e) -> bool:
    return e.get("collision", True) and e.get("scope") != "background"


def _closed_mesh(triangles):
    """Ray parity is a volume predicate only for a watertight triangle mesh."""
    _, welded=np.unique(np.round(np.asarray(triangles).reshape(-1,3),7),axis=0,return_inverse=True)
    faces=welded.reshape(-1,3)
    edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
    _,counts=np.unique(edges,axis=0,return_counts=True)
    return bool(len(counts) and np.all(counts==2))


def _inside(point, triangles, *, ray=None) -> bool:
    """Test a world point against a closed mesh by ray parity using a fixed off-axis ray."""
    direction = np.asarray(ray if ray is not None else (-0.3121, 0.7751, 0.5503), float)
    direction = direction / np.linalg.norm(direction)
    edge1, edge2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    h = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, h)
    usable = np.abs(determinant) > 1e-12
    if not usable.any():
        return False
    inverse = np.where(usable, 1.0 / np.where(usable, determinant, 1.0), 0.0)
    offset = np.asarray(point, float) - triangles[:, 0]
    u = np.einsum("ij,ij->i", offset, h) * inverse
    q = np.cross(offset, edge1)
    v = (q @ direction) * inverse
    distance = np.einsum("ij,ij->i", edge2, q) * inverse
    hits = usable & (u >= 0) & (v >= 0) & (u + v <= 1) & (distance > 1e-9)
    return bool(int(hits.sum()) % 2)


def _material_point(triangles, *, closed=True):
    """Find a local material witness, including an off-centre or nonconvex solid.

    A bounds centre may lie in a concavity or between disconnected components. Try face-normal
    offsets instead and verify them against the actual mesh; winding need not be consistent.
    This search runs once per part, only when surface contact cannot settle an enclosure query.
    """
    vertices=triangles.reshape(-1,3)
    centre=(vertices.min(0)+vertices.max(0))/2
    if closed and _inside(centre,triangles):
        return centre
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    areas=np.linalg.norm(normals,axis=1)
    extent=float(np.ptp(vertices,axis=0).max())
    for index in np.argsort(-areas,kind='stable'):
        if areas[index]<=1e-15:
            continue
        face=triangles[index];normal=normals[index]/areas[index]
        if not closed:
            return face.mean(0)  # Actual surface material, without inventing an open mesh's volume.
        offset=min(extent*1e-4,float(np.linalg.norm(face-np.roll(face,1,axis=0),axis=1).min())/4)
        for scale in (1.,.01,.0001):
            for direction in (-1,1):
                point=face.mean(0)+direction*offset*scale*normal
                if _inside(point,triangles):
                    return point
    require(False,'Subject mesh has no verified material point')


class Probe:
    """Collision-only world: trimeshes, with boxes or declared convex hulls for subject parts.

    `subjects`: {group id: [entity, ...]} -- the introduced subjects whose parts are tested against
    everything else that is collidable (including other subjects, never their own group).
    """

    def __init__(self, world, additions=(), *, probe_radius=0.06, subjects=None, fluid_contacts=None, collision_proxies=None):
        require(p is not None, "pybullet is required for the collision probe (pip install '.[render]')")
        self.entities = list(world["entities"]) + list(additions)
        overrides=collision_proxies or {}
        require(set(overrides)<={e['id']for e in self.entities},'Collision calibration names an unknown entity')
        require(all(v=={'shape':'convex'}for v in overrides.values()),'Collision calibration only supports an actual-vertex convex hull')
        self.client = p.connect(p.DIRECT)
        self.entities=[{**e,'collision_proxy':overrides[e['id']]}if e['id']in overrides else e for e in self.entities]
        self.bodies, self.parts = {}, {}
        self.group = {}
        self.fluid_contacts=fluid_contacts or {}
        self._closed={}
        self._interiors={}
        self._poses, self._bounds = {}, {}
        self._extents = {e["id"]: np.ptp(np.asarray(e["vertices"], float), axis=0) for e in self.entities}
        for group, members in (subjects or {}).items():
            for e in members:
                self.group[e["id"]] = group
        try:
            for e in self.entities:
                if not _collidable(e):
                    continue
                shape = p.createCollisionShape(p.GEOM_MESH, vertices=e["vertices"], indices=e["indices"],
                                               flags=p.GEOM_FORCE_CONCAVE_TRIMESH, physicsClientId=self.client)
                self.bodies[e["id"]] = p.createMultiBody(0, shape, -1, e["position"],
                                                         e.get("quaternion", [0, 0, 0, 1]),
                                                         physicsClientId=self.client)
            for e in self.entities:
                if e["id"] not in self.group:
                    continue
                local = np.asarray(e["vertices"], float)
                lo, hi = local.min(0), local.max(0)
                half = np.maximum((hi - lo) / 2, 1e-4)
                if (e.get('collision_proxy') or {}).get('shape') == 'convex':
                    # A local bounding box can overlap an adjacent, disjoint slanted part.
                    # Use the declared hull for the narrow phase, retaining the same candidate
                    # filtering, support bands and penetration threshold.
                    shape = p.createCollisionShape(p.GEOM_MESH, vertices=e['vertices'],
                                                   physicsClientId=self.client)
                else:
                    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half.tolist(),
                                                   collisionFramePosition=((hi + lo) / 2).tolist(),
                                                   physicsClientId=self.client)
                self.parts[e["id"]] = p.createMultiBody(0, shape, -1, e["position"],
                                                        e.get("quaternion", [0, 0, 0, 1]),
                                                        physicsClientId=self.client)
            # Each entity's triangles, decoded once; `subjects()` poses them with the frame's own
            # transform, so the parity test reads exactly the geometry that frame rendered.
            self.triangles = {}
            for e in self.entities:
                if e["id"] in self.bodies or e["id"] in self.parts:
                    index = np.asarray(e["indices"]).reshape(-1, 3)
                    self.triangles[e["id"]] = np.asarray(e["vertices"], float)[index]
            sphere = p.createCollisionShape(p.GEOM_SPHERE, radius=probe_radius, physicsClientId=self.client)
            self.camera_body = p.createMultiBody(0, sphere, -1, physicsClientId=self.client)
        except Exception:
            self.close()
            raise

    def apply(self, state):
        objects = state["objects"]
        for table in (self.bodies, self.parts):
            for name, body in table.items():
                obj = objects.get(name)
                if obj is None:
                    continue
                position = obj["position"] if obj["exists"] else HIDDEN
                pose = (tuple(position), tuple(obj["quaternion"]))
                if self._poses.get(body) != pose:
                    p.resetBasePositionAndOrientation(body, position, obj["quaternion"], physicsClientId=self.client)
                    self._poses[body] = pose
                    self._bounds.pop(body, None)
        p.resetBasePositionAndOrientation(self.camera_body, state["camera"]["eye"], [0, 0, 0, 1],
                                          physicsClientId=self.client)

    def lines_of_sight(self, eyes, targets, *, allowed=()):
        """Check sampled sight lines against current collision geometry, not visual transparency.

        A hit on the intended entity/group counts as seeing that target. Other early hits block it.
        This is a conservative geometric prefilter, not rendered visibility acceptance.
        """
        require(len(eyes)==len(targets),'Sight lines need paired eyes and targets')
        p.resetBasePositionAndOrientation(self.camera_body,HIDDEN,[0,0,0,1],physicsClientId=self.client)
        names={body:name for table in (self.bodies,self.parts) for name,body in table.items()}
        groups={e['id']:e.get('parent') or e['id'].split('/')[0] for e in self.entities}
        hits=p.rayTestBatch([list(v) for v in eyes],[list(v) for v in targets],physicsClientId=self.client)
        return [hit[0]<0 or hit[2]>=.98 or names.get(hit[0]) in allowed
                or groups.get(names.get(hit[0])) in allowed for hit in hits]

    def _boxes(self, objects):
        names, boxes = [], []
        for name, body in self.bodies.items():
            if not objects[name]["exists"]:
                continue
            if body not in self._bounds:
                self._bounds[body] = p.getAABB(body, physicsClientId=self.client)
            names.append(name)
            boxes.append(self._bounds[body])
        return names, np.asarray(boxes, float).reshape(-1, 2, 3)

    def camera(self, state):
        """Conservative AABB candidates, then the original exact contact query in world order."""
        self.apply(state)
        names, boxes = self._boxes(state["objects"])
        low, high = p.getAABB(self.camera_body, physicsClientId=self.client)
        candidates = np.flatnonzero(np.all(boxes[:, 0] <= high, axis=1)
                                   & np.all(boxes[:, 1] >= low, axis=1))
        return [names[i] for i in candidates
                if p.getClosestPoints(self.camera_body, self.bodies[names[i]], 0, physicsClientId=self.client)]

    def subjects(self, state, *, support_band, penetration=0.05):
        """Return the deepest penetration in metres per subject group and obstacle.

        Ignore support contacts below the group's height threshold and surface grazes
        shallower than `penetration`.
        """
        self.apply(state)
        objects = state["objects"]
        names, boxes = self._boxes(objects)
        posed_meshes = {}
        out = {}
        for part, body in self.parts.items():
            if part not in objects or not objects[part]["exists"]:
                continue
            group = self.group[part]
            floor = support_band[group]
            extent = self._extents[part]
            if body not in self._bounds:
                self._bounds[body] = p.getAABB(body, physicsClientId=self.client)
            low,high = self._bounds[body]
            candidates = np.flatnonzero(np.all(boxes[:, 0] <= high, axis=1)
                                       & np.all(boxes[:, 1] >= low, axis=1))
            for index in candidates:
                name = names[index]
                if name in self.fluid_contacts.get(group,[]) or self.group.get(name) == group:
                    continue
                other = self.bodies[name]
                contacts=p.getClosestPoints(body, other, 0, physicsClientId=self.client)
                deepest = 0.0
                for point in contacts:
                    if point[5][2] <= floor:      # positionOnA is in world coordinates
                        continue
                    deepest = max(deepest, -float(point[8]))
                if deepest >= penetration:
                    hits = out.setdefault(group, {})
                    hits[name] = max(hits.get(name, 0.0), deepest)
                if contacts:
                    continue  # Support and shallow surface contact are not full enclosure.
                if name not in self._closed:self._closed[name]=_closed_mesh(self.triangles[name])
                if not self._closed[name]:
                    continue
                if part not in self._interiors:
                    if part not in self._closed:self._closed[part]=_closed_mesh(self.triangles[part])
                    self._interiors[part]=_material_point(self.triangles[part],closed=self._closed[part])
                local=self._interiors[part]
                point=rotate(objects[part]['quaternion'],[local])[0]+objects[part]['position']
                if name not in posed_meshes:
                    mesh = self.triangles[name]
                    posed_meshes[name] = rotate(objects[name]["quaternion"], mesh.reshape(-1, 3)).reshape(mesh.shape) \
                        + objects[name]["position"]
                if _inside(point, posed_meshes[name]):
                    hits = out.setdefault(group, {})
                    hits[name] = max(hits.get(name, 0.0), float(extent.max() / 2))
        return out

    def close(self):
        if self.client is not None:
            p.disconnect(self.client)
            self.client = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
