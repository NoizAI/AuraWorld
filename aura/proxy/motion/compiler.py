"""CPU dynamics and articulated controls; no scene coordinates or runtime assets."""
from copy import deepcopy
import math
import re

import numpy as np

from ...core import digest, require
from ...world.geometry import primitive, rotate, state_at, multiply, axisquat
from .recipes import validate_recipes, event_dynamics, fluid_surfaces, dynamics_options
from . import object_assets
from .locomotion import NaturalGait

SCHEMA = 'worldharness-motion-spec-v1'


def _vec(value, n=3):
    a = np.asarray(value, dtype=float)
    require(a.shape == (n,) and np.isfinite(a).all(), 'Expected finite vector')
    return a


def _check(name, ok=None, **detail):
    return {'name': name, 'status': 'NOT_APPLICABLE' if ok is None else ('PASS' if ok else 'FAIL'), **detail}


def _quat(direction):
    d = _vec(direction); d /= np.linalg.norm(d)
    if d[2] < -0.999999:
        return [1., 0., 0., 0.]
    q = np.array([-d[1], d[0], 0., 1 + d[2]])
    return (q / np.linalg.norm(q)).tolist()


def _ik(root, target, length, pole):
    delta = target - root; distance = float(np.linalg.norm(delta))
    axis = delta / max(distance, 1e-12)
    if distance < 1e-12:
        axis = np.array([0., 0., -1.])
    bend = pole - axis * np.dot(pole, axis)
    if np.linalg.norm(bend) < 1e-8:
        fallback = np.array([1., 0., 0.]) if abs(axis[1]) > .9 else np.array([0., 1., 0.])
        bend = np.cross(axis, fallback)
    bend /= np.linalg.norm(bend)
    d = min(max(distance, 1e-7), 2 * length - 1e-7)
    middle = root + axis * (d / 2) + bend * math.sqrt(max(0., length ** 2 - d ** 2 / 4))
    end = root + axis * d
    angle = math.degrees(2 * math.acos(d / (2 * length)))
    return middle, end, angle, abs(distance - d)


def _body_entity(body):
    name = body['id']; pos = _vec(body['position']).tolist()
    rgba = _vec(body.get('rgba', [.55, .55, .55, 1]), 4).tolist()
    require(all(0 <= x <= 1 for x in rgba), 'Invalid rgba')
    size = _vec(body['size']); require((size > 0).all(), 'Invalid body size')
    if body['shape'] == 'convex':
        vertices = [_vec(v).tolist() for v in body['vertices']]
        indices = body['indices']
        require(len(vertices) >= 4 and len(indices) % 3 == 0 and all(isinstance(i, int) and 0 <= i < len(vertices) for i in indices), 'Invalid convex mesh')
        entity = {'id': name, 'vertices': vertices, 'indices': indices, 'position': pos,
                  'rgba': rgba, 'scope': 'declared_completion', 'motion': 'fixed', 'collision': True}
    else:
        require(body['shape'] in ('sphere', 'box', 'cylinder'), 'Unsupported body shape')
        if body['shape'] == 'sphere':
            require(np.ptp(size) < 1e-9, 'Dynamics sphere must have equal diameters')
        if body['shape'] == 'cylinder':
            require(abs(size[0] - size[1]) < 1e-9, 'Dynamics cylinder must be circular')
        entity = primitive(body['shape'], name, pos, size.tolist(), rgba, scope='declared_completion')
    q = _vec(body.get('quaternion', [0, 0, 0, 1]), 4)
    require(abs(np.linalg.norm(q) - 1) < 1e-6, 'Quaternion must be normalized')
    entity['quaternion'] = q.tolist()
    return entity


def _dynamics(world, bodies, count, fps, substeps, gravity, *, time_compression=1, seed=0):
    if time_compression != 1 or any(any(k in b for k in ('fracture','buoyancy','aerodynamics','fluid'))for b in bodies):
        return event_dynamics(world, bodies, count, fps, substeps, gravity,
                              time_compression=time_compression, seed=seed, entity_builder=_body_entity)
    import pybullet as p
    client = p.connect(p.DIRECT)
    tracks = {b['id']: [] for b in bodies}; events = []; checks = []; velocities = {b['id']: [] for b in bodies}
    try:
        dt = 1 / fps / substeps
        p.setGravity(*gravity, physicsClientId=client)
        p.setTimeStep(dt, physicsClientId=client)
        p.setPhysicsEngineParameter(deterministicOverlappingPairs=1, numSolverIterations=80, physicsClientId=client)
        names = {}; dynamic = {}
        for e in world['entities']:
            if not e.get('collision', True) or e.get('scope') == 'background' or e.get('motion') == 'asset':
                continue
            collision = {} if (e.get('collision_proxy') or {}).get('shape')=='convex' else {
                'indices':e['indices'], 'flags':p.GEOM_FORCE_CONCAVE_TRIMESH}
            shape = p.createCollisionShape(p.GEOM_MESH, vertices=e['vertices'], physicsClientId=client, **collision)
            uid = p.createMultiBody(0, shape, basePosition=e['position'], baseOrientation=e.get('quaternion', [0, 0, 0, 1]), physicsClientId=client)
            p.changeDynamics(uid, -1, restitution=1, lateralFriction=1, physicsClientId=client)
            names[uid] = e['id']
        for b in bodies:
            e = _body_entity(b); size = b['size']; kind = b['shape']
            args = {'sphere': {'radius': size[0] / 2}, 'box': {'halfExtents': [s / 2 for s in size]}, 'cylinder': {'radius': size[0] / 2, 'height': size[2]}, 'convex': {'vertices': e['vertices']}}[kind]
            shape = p.createCollisionShape({'sphere': p.GEOM_SPHERE, 'box': p.GEOM_BOX, 'cylinder': p.GEOM_CYLINDER, 'convex': p.GEOM_MESH}[kind], physicsClientId=client, **args)
            mass = float(b.get('mass', 1)); restitution = float(b.get('restitution', .5)); friction = float(b.get('friction', .5))
            require(math.isfinite(mass) and mass > 0 and 0 <= restitution <= 1 and 0 <= friction <= 10, 'Invalid dynamics parameters')
            uid = p.createMultiBody(mass, shape, basePosition=e['position'], baseOrientation=e['quaternion'], physicsClientId=client)
            p.changeDynamics(uid, -1, restitution=restitution, lateralFriction=friction, **dynamics_options(b), physicsClientId=client)
            p.resetBaseVelocity(uid, _vec(b.get('linear_velocity', [0, 0, 0])).tolist(), _vec(b.get('angular_velocity', [0, 0, 0])).tolist(), physicsClientId=client)
            names[uid] = b['id']; dynamic[uid] = b
        # An authored seam may stay fixed until its scheduled frame. It remains a
        # collidable source-shaped body throughout; activation changes mass, not pose.
        scheduled = {}
        for uid, b in dynamic.items():
            release = b.get('release_frame', 0)
            require(type(release) is int and 0 <= release < count, 'Invalid release frame')
            if release:
                require(not any(k in b for k in ('fracture', 'fluid', 'buoyancy', 'aerodynamics')),
                        'Scheduled release with additional recipes is unsupported')
                scheduled[uid] = release
                p.changeDynamics(uid, -1, mass=0, physicsClientId=client)
                p.resetBaseVelocity(uid, [0, 0, 0], [0, 0, 0], physicsClientId=client)
        staged = any('release_frame' in b for b in bodies)
        previous = set(); step = 0; contact_normals = {}; worst_penetration = 0.; worst_contact = None
        p.performCollisionDetection(physicsClientId=client)
        worst_penetration = max([0.] + [-c[8] for c in p.getContactPoints(physicsClientId=client)])
        def capture():
            for uid, b in dynamic.items():
                pos, quat = p.getBasePositionAndOrientation(uid, physicsClientId=client)
                tracks[b['id']].append({'position': list(pos), 'quaternion': list(quat), 'exists': True})
                v, w = p.getBaseVelocity(uid, physicsClientId=client)
                velocities[b['id']].append({'linear': list(v), 'angular': list(w)})
        capture()
        for frame in range(1, count):
            for uid, release in list(scheduled.items()):
                if release == frame - 1:
                    b = dynamic[uid]
                    p.changeDynamics(uid, -1, mass=b['mass'], physicsClientId=client)
                    p.resetBaseVelocity(uid, b.get('linear_velocity', [0, 0, 0]),
                                        b.get('angular_velocity', [0, 0, 0]), physicsClientId=client)
                    events.append({'kind': 'release', 'subject': b['id'], 'frame': release,
                                   'time': release / fps, 'gravity': gravity.tolist(),
                                   'linear_velocity': b.get('linear_velocity', [0, 0, 0]),
                                   'angular_velocity': b.get('angular_velocity', [0, 0, 0])})
                    del scheduled[uid]
            for _ in range(substeps):
                before = {u: np.asarray(p.getBaseVelocity(u, physicsClientId=client)[0]) for u in dynamic}
                before_angular = {u: list(p.getBaseVelocity(u, physicsClientId=client)[1]) for u in dynamic}
                p.stepSimulation(physicsClientId=client); step += 1; current = set()
                for c in p.getContactPoints(physicsClientId=client):
                    if -c[8] > worst_penetration:
                        worst_penetration = -c[8]
                        worst_contact = {'frame':frame, 'substep':step, 'a':names[c[1]], 'b':names[c[2]],
                                         'point':list(c[6]), 'normal':list(c[7])}
                    for u, other, normal in ((c[1], c[2], np.asarray(c[7])), (c[2], c[1], -np.asarray(c[7]))):
                        if u not in dynamic:
                            continue
                        pair = (u, other); name = names[u]
                        if not staged or c[9]>0: current.add(pair)
                        if pair not in previous and (not staged or c[9]>0):
                            events.append({'kind': 'contact', 'subject': name, 'other': names[other], 'time': step * dt, 'normal': normal.tolist(), 'normal_force': c[9],
                                           'point_on_subject': list(c[5] if u == c[1] else c[6]),
                                           'point_on_other': list(c[6] if u == c[1] else c[5]),
                                           'frame': frame, 'substep': step, 'distance_m': c[8],
                                           'normal_impulse_ns': c[9] * dt,
                                           'velocity_before': before[u].tolist(), 'angular_velocity_before': before_angular[u],
                                           'velocity_after': list(p.getBaseVelocity(u, physicsClientId=client)[0]),
                                           'angular_velocity_after': list(p.getBaseVelocity(u, physicsClientId=client)[1])})
                            if np.dot(before[u], normal) < -.05:
                                events.append({'kind': 'impact', 'subject': name, 'other': names[other], 'time': step * dt})
                                contact_normals[u] = normal
                for u, normal in list(contact_normals.items()):
                    after = np.asarray(p.getBaseVelocity(u, physicsClientId=client)[0])
                    if np.dot(after, normal) > .05:
                        events.append({'kind': 'rebound', 'subject': names[u], 'time': step * dt})
                        del contact_normals[u]
                previous = current
            capture()
        checks.append(_check('rigid_body_penetration', worst_penetration <= .03, max_depth_m=worst_penetration, worst_contact=worst_contact))
        for b in bodies:
            name = b['id']; rows = tracks[name]; vv = velocities[name]
            moved = max(np.linalg.norm(np.asarray(r['position']) - rows[0]['position']) for r in rows) > 1e-4
            tail = vv[-max(2, int(fps * .25)):]
            settled = len(vv) >= max(2, int(fps * .25)) and all(np.linalg.norm(v['linear']) < .03 and np.linalg.norm(v['angular']) < .03 for v in tail) and any(e['kind'] == 'contact' and e['subject'] == name for e in events)
            if settled:
                events.append({'kind': 'settle', 'subject': name, 'time': (count - 1) / fps})
            for kind in b.get('expect', []):
                require(kind in ('motion', 'contact', 'impact', 'rebound', 'settle'), 'Unknown body expectation')
                ok = moved if kind == 'motion' else any(e['kind'] == kind and e['subject'] == name for e in events)
                checks.append(_check(name + ':' + kind, ok))
        return tracks, events, checks, velocities, {'engine': 'pybullet', 'api_version': p.getAPIVersion(), 'dt': dt, 'steps': step, 'solver_iterations': 80}
    finally:
        p.disconnect(client)


# Asset coordinates are fractions of person height, about each binding origin.
SUBJECT_PARTS = frozenset({'torso', 'pelvis', 'head'} | {
    side + '_' + part for side in ('left', 'right')
    for part in ('upperarm', 'forearm', 'thigh', 'shin', 'hand', 'foot')})
SUBJECT_ASSET_SCHEMA = 'worldharness-rig-asset-v1'


def _subject_asset(asset):
    """Validate an inline asset resolved from frozen inputs by the caller.

    This validates geometry, never identity or reference-image likeness. Each mesh
    uses a bone-local +Z longitudinal axis, +X projected person-right, +Y forward
    on vertical segments. Mesh and offset units are fractions of person height.
    """
    require(isinstance(asset, dict) and asset.get('schema') == SUBJECT_ASSET_SCHEMA
            and asset.get('units') == 'height', 'Subject asset schema/units mismatch')
    meshes = asset.get('meshes')
    require(isinstance(meshes, list) and 15 <= len(meshes) <= 256, 'Subject mesh budget exceeded')
    ids = set(); parts = set(); vertex_count = triangle_count = 0
    for mesh in meshes:
        require(isinstance(mesh, dict), 'Invalid subject mesh')
        name = mesh.get('id')
        require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,80}', name)
                and name not in ids, 'Subject mesh ids must be unique safe identifiers')
        ids.add(name); part = mesh.get('part')
        require(part in SUBJECT_PARTS, 'Unknown subject binding part')
        parts.add(part)
        vertices = np.asarray(mesh.get('vertices'), dtype=float)
        require(vertices.ndim == 2 and vertices.shape[1] == 3 and 3 <= len(vertices) <= 60000
                and np.isfinite(vertices).all() and np.abs(vertices).max() <= 2,
                'Invalid subject vertices or height scale')
        indices = mesh.get('indices')
        require(isinstance(indices, list) and 3 <= len(indices) <= 360000 and len(indices) % 3 == 0
                and all(type(i) is int and 0 <= i < len(vertices) for i in indices), 'Invalid subject indices')
        tris = vertices[np.asarray(indices).reshape(-1, 3)]
        require((np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) > 1e-12).all(), 'Degenerate subject triangles')
        rgba = _vec(mesh.get('rgba'), 4)
        require(((rgba >= 0) & (rgba <= 1)).all() and rgba[3] > 0, 'Invalid subject rgba')
        offset = _vec(mesh.get('offset', [0, 0, 0]))
        require(np.abs(offset).max() <= 2, 'Invalid subject offset scale')
        q = _vec(mesh.get('quaternion', [0, 0, 0, 1]), 4)
        require(abs(np.linalg.norm(q) - 1) < 1e-6, 'Subject quaternion must be normalized')
        vertex_count += len(vertices); triangle_count += len(indices) // 3
    require(vertex_count <= 60000 and triangle_count <= 120000, 'Subject geometry budget exceeded')
    require(parts == SUBJECT_PARTS, 'Subject asset must cover all rig binding parts')
    return meshes


def _binding_quat(direction, lateral, forward):
    """Align +Z to bone and +X to projected right; use forward at singularity."""
    q = _quat(direction)
    local_right = rotate([-q[0], -q[1], -q[2], q[3]], [lateral])[0]
    if np.linalg.norm(local_right[:2]) < 1e-7:
        local_right = rotate([-q[0], -q[1], -q[2], q[3]], [forward])[0]
    twist = math.degrees(math.atan2(local_right[1], local_right[0]))
    return multiply(q, axisquat([0, 0, 1], twist))


def _sole_geometry(meshes):
    """Derive support points from exact immutable geometry in foot binding space.

    Foot-local +Z is down. All foot components, including rotated decorations,
    participate; no author-supplied offset can hide geometry below the sole.
    """
    result = {}
    for side in ('left', 'right'):
        vertices = np.concatenate([rotate(m.get('quaternion', [0, 0, 0, 1]), m['vertices'])
                                   + _vec(m.get('offset', [0, 0, 0]))
                                   for m in meshes if m['part'] == side + '_foot'])
        z = float(vertices[:, 2].max())
        sole = vertices[np.abs(vertices[:, 2] - z) < 1e-9].mean(axis=0)
        result[side] = sole
    return result


def _source_triangles(world):
    triangles = []
    for entity in world['entities']:
        if not entity.get('collision', True) or entity.get('scope') == 'background' or entity.get('motion') == 'asset':
            continue
        vertices = rotate(entity.get('quaternion', [0, 0, 0, 1]), entity['vertices']) + _vec(entity['position'])
        triangles.append(vertices[np.asarray(entity['indices']).reshape(-1, 3)])
    return np.concatenate(triangles) if triangles else np.empty((0, 3, 3))


def _surface_normal(tris, point):
    """Nearest surface at authored contact XY; orient only, never snap its height."""
    origins = tris[:, 0]
    b, c = tris[:, 1] - origins, tris[:, 2] - origins
    det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    valid = np.abs(det) > 1e-12
    divisor = np.where(valid, det, 1.)
    delta = point[:2] - origins[:, :2]
    u = (delta[:, 0] * c[:, 1] - delta[:, 1] * c[:, 0]) / divisor
    v = (b[:, 0] * delta[:, 1] - b[:, 1] * delta[:, 0]) / divisor
    ids = np.flatnonzero(valid & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7))
    if not len(ids):
        return np.array([0., 0., 1.])
    heights = origins[ids, 2] + u[ids] * b[ids, 2] + v[ids] * c[ids, 2]
    i = ids[np.argmin(np.abs(heights - point[2]))]
    normal = np.cross(b[i], c[i]); normal /= np.linalg.norm(normal)
    return normal if normal[2] >= 0 else -normal


def _support_fitted_root(body_root, natural_frame, lateral, forward, soles, height, terrain, knee):
    """Vertical-only geometric retargeting, never feet/terrain edits or rigid-body dynamics."""
    distance = 2 * height * .245 * math.cos(math.radians(knee) / 2)
    upper, lower, ankles = [], [], []
    for side, sign in (('left', -1), ('right', 1)):
        target = natural_frame['feet'][side]['target']
        normal = _surface_normal(terrain, target)
        q = _binding_quat(-normal, lateral, forward)
        ankle = target - rotate(q, [soles.get(side, np.zeros(3)) * height])[0]
        hip = body_root + lateral * height * .09 * sign
        horizontal_squared = float(np.sum((hip[:2] - ankle[:2]) ** 2))
        require(horizontal_squared < distance ** 2,
                'Support posture has impossible horizontal leg reach; revise stride or route')
        vertical = math.sqrt(distance ** 2 - horizontal_squared)
        lower.append(float(ankle[2] - vertical)); upper.append(float(ankle[2] + vertical))
        ankles.append(float(ankle[2]))
    ceiling = min(upper)
    require(max(lower + ankles) < ceiling,
            'Support posture has no common upright pelvis interval; revise foot heights or route')
    fitted = body_root.copy()
    fitted[2] = ceiling - height * .46
    return fitted


def _grounded_root(point, triangles, maximum=.25):
    """Resolve a coarse controller's Z hint onto a nearby real support surface."""
    require(triangles is not None and len(triangles), 'Grounded control needs actual scene collision triangles')
    a = triangles[:, 0]; b = triangles[:, 1] - a; c = triangles[:, 2] - a
    det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    valid = np.abs(det) > 1e-12
    divisor = np.where(valid, det, 1.)
    delta = point[:2] - a[:, :2]
    u = (delta[:, 0] * c[:, 1] - delta[:, 1] * c[:, 0]) / divisor
    v = (b[:, 0] * delta[:, 1] - b[:, 1] * delta[:, 0]) / divisor
    ids = np.flatnonzero(valid & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7))
    require(len(ids), 'Coarse controller leaves supporting scene geometry')
    heights = a[ids, 2] + u[ids] * b[ids, 2] + v[ids] * c[ids, 2]
    height = heights[np.argmin(np.abs(heights - point[2]))]
    require(abs(height - point[2]) <= maximum, 'Coarse controller support is more than 0.25 m from the authored height hint')
    grounded = point.copy(); grounded[2] = height
    return grounded


def _coarse_person(person, count, fps, terrain=None):
    """Rigid control figure: record root movement without claiming articulated quality."""
    name = person['id']; height = float(person['height']); controls = person['controls']
    width_scale = float(person.get('width_scale', 1.))
    require(math.isfinite(width_scale) and .5 <= width_scale <= 2., 'Invalid proxy width scale')
    duration = (count - 1) / fps
    require(math.isfinite(height) and .1 <= height <= 10, 'Invalid rig height')
    require(len(controls) >= 2 and controls[0]['time'] == 0 and abs(controls[-1]['time'] - duration) < 1e-8,
            'Controls must span clip seconds')
    require(all(math.isfinite(c['time']) and math.isfinite(c.get('yaw', 0)) for c in controls)
            and all(a['time'] < b['time'] for a, b in zip(controls, controls[1:])), 'Invalid controls')
    require(all(math.isfinite(c.get('body_lean_deg', 0)) and abs(c.get('body_lean_deg', 0)) <= 60 for c in controls),
            'Coarse body lean must be finite and within 60 degrees')
    roots = []; rows = []; grounding_correction = 0.
    require(person.get('grounding') in (None, 'surface'), 'Unknown coarse grounding policy')
    for frame in range(count):
        t = frame / fps
        a, b = next(((a, b) for a, b in zip(controls, controls[1:]) if a['time'] <= t <= b['time'] + 1e-9),
                    (controls[-2], controls[-1]))
        u = (t - a['time']) / (b['time'] - a['time'])
        root = _vec(a.get('position', person['position'])) * (1-u) + _vec(b.get('position', person['position'])) * u
        if person.get('grounding') == 'surface':
            authored = root.copy()
            root = _grounded_root(root, terrain)
            grounding_correction = max(grounding_correction, abs(float(root[2] - authored[2])))
        yaw = float(a.get('yaw', 0)) * (1-u) + float(b.get('yaw', 0)) * u
        lean = float(a.get('body_lean_deg', 0)) * (1-u) + float(b.get('body_lean_deg', 0)) * u
        activity = float(a.get('climb_activity', bool(a.get('climbing')))) * (1-u) + float(b.get('climb_activity', bool(b.get('climbing')))) * u
        lateral = [math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.]
        roots.append(root.tolist()); rows.append({'time': t, 'root': root.tolist(), 'yaw': yaw,
            'body_lean_deg': lean, 'body_rotation': axisquat(lateral, -lean),
            'climb_activity': activity,
            'feet': {'root_point': {'support_candidate': True, 'ankle': root.tolist(), 'support_point': root.tolist()}}})
    # Distance sets swing phase and speed sets amplitude. Untargeted arms counter-swing.
    swing = [0.] * count
    climbing = any(c.get('climbing') for c in controls)
    if person.get('swing'):
        travelled = np.concatenate([[0.], np.cumsum([float(np.linalg.norm(np.subtract(b, a) if climbing else np.subtract(b, a)[:2]))
                                                     for a, b in zip(roots, roots[1:])])])
        speeds = np.gradient(travelled) * fps
        k = max(1, int(fps * .3))
        speeds = np.convolve(speeds, np.ones(k) / k, 'same')
        amplitude = np.clip(speeds / 1.2, 0, 1) * 28.
        swing = (amplitude * np.sin(2 * math.pi * travelled / (.8 * height))).tolist()
    additions = []; tracks = {}
    for part, shape, offset, size in (
        ('body', 'box', [0, 0, .63], [.25 * width_scale, .16, .46]),
        ('head', 'sphere', [0, 0, .93], [.14 * width_scale, .14, .14])):
        eid = name + '-' + part
        poses = [{'position': (np.asarray(root) + rotate(row['body_rotation'], [np.asarray(offset)*height])[0]).tolist(),
                  'quaternion': multiply(row['body_rotation'], axisquat([0, 0, 1], row['yaw'])),
                  'exists': True} for root, row in zip(roots, rows)]
        entity = primitive(shape, eid, poses[0]['position'], (np.asarray(size)*height).tolist(),
                           person.get('rgba', [.55, .55, .55, 1]), scope='declared_completion')
        entity.update(parent=name, motion_subject=name)
        additions.append(entity); tracks[eid] = poses
    # A full-height block intersects inclined support even with a grounded root.
    # Rigid legs express support without claiming gait or joint coordination.
    for side, sign in (('left', -1), ('right', 1)):
        poses = []; nominal_length = height * .55
        for root, row, angle in zip(roots, rows, swing):
            yaw = math.radians(row['yaw'])
            lateral = np.array([math.cos(yaw), math.sin(yaw), 0.])
            stance = np.asarray(root) + lateral * sign * height * .075 * width_scale
            if person.get('grounding') == 'surface':
                stance = _grounded_root(stance, terrain)
            require(abs(float(stance[2] - root[2])) <= height * .15 + 1e-6,
                    'Coarse leg support exceeds simple stance range')
            # Rotate the fixed-length leg about the hip to keep it attached during swing.
            hip = stance + rotate(row['body_rotation'], [[0, 0, nominal_length]])[0]
            activity = row['climb_activity']
            leg_angle = -max(0, 10. + angle * sign) * activity + angle * sign * (1 - activity)
            theta = math.radians(leg_angle if climbing else angle * sign)
            q = multiply(row['body_rotation'], [float(v) for v in (lateral * math.sin(theta / 2)).tolist() + [math.cos(theta / 2)]])
            down = rotate(q, [[0, 0, -1.]])[0]
            centre = hip + down * nominal_length / 2
            poses.append({'position': [float(v) for v in centre], 'quaternion': q, 'exists': True})
        eid = name + '-' + side + '-leg'
        entity = primitive('cylinder', eid, poses[0]['position'],
                           [height * .06 * width_scale, height * .06 * width_scale, nominal_length],
                           person.get('rgba', [.55, .55, .55, 1]), scope='declared_completion')
        entity.update(parent=name, motion_subject=name)
        additions.append(entity); tracks[eid] = poses
    # Optional single-segment arms express interaction targets without IK/coordination requirements.
    for side, sign in (('left', -1), ('right', 1)):
        key = side + '_hand'
        if not any(key in control for control in controls) and not person.get('swing'):
            continue
        poses = []
        for root, row, angle in zip(roots, rows, swing):
            t = row['time']; yaw = math.radians(row['yaw'])
            lateral = np.array([math.cos(yaw), math.sin(yaw), 0.])
            shoulder = np.asarray(root) + rotate(row['body_rotation'], [lateral*sign*height*.15*width_scale + [0, 0, height*.76]])[0]
            a, b = next(((a,b) for a,b in zip(controls,controls[1:]) if a['time'] <= t <= b['time']+1e-9),
                        (controls[-2],controls[-1]))
            u = (t-a['time'])/(b['time']-a['time'])
            theta = math.radians(-angle * sign)
            forward = np.array([-math.sin(yaw), math.cos(yaw), 0.])
            fallback = shoulder + rotate(row['body_rotation'], [forward * math.sin(theta) - np.array([0, 0, 1.]) * math.cos(theta)])[0] * height * .3
            hand = _vec(a.get(key, fallback))*(1-u) + _vec(b.get(key, fallback))*u
            length = float(np.linalg.norm(hand-shoulder))
            require(length > 1e-6, 'Coarse arm target coincides with shoulder')
            poses.append({'position': (shoulder + (hand-shoulder)/length * height*.15).tolist(),
                          'quaternion': _quat(hand-shoulder), 'exists': True})
        eid = name + '-' + side + '-arm'
        entity = primitive('cylinder', eid, poses[0]['position'], [height*.07*width_scale, height*.07*width_scale, height*.3],
                           person.get('rgba', [.55, .55, .55, 1]), scope='declared_completion')
        entity.update(parent=name, motion_subject=name)
        additions.append(entity); tracks[eid] = poses
    if (person.get('gait') or {}).get('profile') in ('planted-v1','simple-supported-v1'):
        from .steps import apply as apply_steps
        ground=(lambda x,y,near: float(_grounded_root(np.array([x,y,near]),terrain)[2])) if terrain is not None and len(terrain) else None
        apply_steps(additions,tracks,rows,height,width_scale,person.get('rgba',[.55,.55,.55,1]),ground=ground,controls=controls,
                    simple=person['gait']['profile']=='simple-supported-v1')
    if person.get('seat_height_m') is not None:
        from ..seating import seated_pose
        seated_pose(additions, tracks, rows, height, float(person['seat_height_m']))
    contact_checks = []
    connection = person.get('connection') or {}
    if connection.get('contact_animation'):
        require(connection.get('mode') in ('climb', 'step') and person.get('seat_height_m') is None,
                'Contact animation requires a supported movement connection')
        from .climbing import apply
        contact_checks = apply(additions, tracks, rows, height, connection, ik=_ik, quat=_quat)
        roots = [row['root'] for row in rows]
    speed = max((np.linalg.norm(np.asarray(b)-a)*fps for a,b in zip(roots,roots[1:])), default=0.)
    moved = any(np.linalg.norm(np.asarray(p['position'])-track[0]['position']) > 1e-4 or abs(np.dot(p['quaternion'], track[0]['quaternion'])) < 1-1e-8 or p.get('scale') != track[0].get('scale') for track in tracks.values() for p in track)
    require(set(person.get('expect', [])) <= {'motion'}, 'Unknown person expectation')
    checks = [_check(name + ':root_speed', speed <= 3., max_speed_m_s=float(speed)), *contact_checks]
    if 'motion' in person.get('expect', []): checks.append(_check(name + ':motion', moved))
    from .climbing import controller_digest
    return additions, tracks, {'id': name, 'kind': 'coarse_control_proxy', 'identity_verified': False,
        'observed_motion': moved, 'frames': rows, 'articulation_assessed': bool(contact_checks),
        **({'animation_recipe': {'profile': connection['contact_animation']['profile'],
                                'controller_sha256': controller_digest(),
                                'binding_sha256': digest(connection['contact_animation']),
                                'level': 'program_verified' if all(c['status']=='PASS' for c in contact_checks) else 'program_rejected'}}
           if contact_checks else {}),
        'support_geometry': 'calibrated_contacts' if contact_checks else ('connection_proximity' if person.get('connection') else 'root_point'),
        **({'seated_support': person['seat_entity']} if person.get('seat_entity') else {}),
        **({'connection': person['connection']} if person.get('connection') else {}),
        'grounding': {'mode': person.get('grounding', 'authored'), 'maximum_applied_m': grounding_correction,
                      'maximum_allowed_m': .25}}, checks, roots


def _person(person, count, fps, terrain=None):
    if person.get('proxy_mode') == 'coarse-v1':
        return _coarse_person(person, count, fps, terrain=terrain)
    name = person['id']; height = float(person['height'])
    if person.get('identity') is not None:
        require(all(isinstance(person['identity'].get(k), str) and person['identity'][k] for k in ('reference', 'condition_id')), 'Identity requires reference and condition_id bindings')
    require(math.isfinite(height) and .1 <= height <= 10, 'Invalid rig height')
    controls = person['controls']; duration = (count - 1) / fps
    require(2 <= len(controls) <= 1800 and all(math.isfinite(c['time']) and math.isfinite(c.get('yaw', 0)) for c in controls), 'Invalid controls')
    require(len(controls) >= 2 and controls[0]['time'] == 0 and abs(controls[-1]['time'] - duration) < 1e-8, 'Controls must span clip seconds')
    require(all(a['time'] < b['time'] for a, b in zip(controls, controls[1:])), 'Controls must be ordered')
    initial_yaw = math.radians(float(controls[0].get('yaw', 0)))
    initial_lateral = np.array([math.cos(initial_yaw), math.sin(initial_yaw), 0.])
    base = _vec(person['position']); rgba = person.get('rgba', [.55, .55, .55, 1])
    lengths = {'leg': height * .245, 'arm': height * .18}
    asset = person.get('subject_asset')
    meshes = _subject_asset(asset) if 'subject_asset' in person else None
    soles = _sole_geometry(meshes) if meshes is not None else {}
    terrain = np.empty((0, 3, 3)) if terrain is None else terrain
    gait = person.get('gait') or {}
    require(gait.get('profile') in (None, 'natural-v1'), 'Unknown gait profile')
    natural = NaturalGait(person, terrain, duration) if gait.get('profile') == 'natural-v1' else None
    require(gait.get('posture_profile') is None or natural is not None,
            'Support posture requires the natural-v1 gait profile')
    support_fit = gait.get('posture_profile') == 'support-fit-v1'
    if support_fit:
        require(not any(key in control for control in controls for key in ('left_foot', 'right_foot')),
                'Support posture uses natural gait feet; explicit foot controls need authored root calibration')
    additions = []; tracks = {}; skeleton = []; errors = []; angles = []; contacts = []; slide = []
    previous_feet = {}; previous_support = {}; roots = []
    for frame in range(count):
        t = frame / fps
        a, b = next(((a, b) for a, b in zip(controls, controls[1:]) if a['time'] <= t <= b['time'] + 1e-9), (controls[-2], controls[-1]))
        u = (t - a['time']) / (b['time'] - a['time'])
        root = _vec(a.get('position', base)) * (1 - u) + _vec(b.get('position', base)) * u
        yaw = math.radians(float(a.get('yaw', 0)) * (1 - u) + float(b.get('yaw', 0)) * u)
        lateral = np.array([math.cos(yaw), math.sin(yaw), 0.]); forward = np.array([-math.sin(yaw), math.cos(yaw), 0.])
        joints = {}; segments = []; frame_contacts = {}; foot_quats = {}
        natural_frame = natural.frame(t) if natural is not None else None
        body_root = root + natural_frame['body_offset'] if natural_frame is not None else root
        if support_fit:
            body_root = _support_fitted_root(body_root, natural_frame, lateral, forward, soles, height, terrain,
                                            float(gait.get('stance_knee_flexion_deg', 20)))
        roots.append((body_root if support_fit else root).tolist())
        pelvis = body_root + [0, 0, height * .46]; shoulder = body_root + [0, 0, height * .78]
        segments += [('torso', pelvis, shoulder, height * .12), ('head', shoulder + [0, 0, height * .05], body_root + [0, 0, height], height * .12)]
        for side, sign in (('left', -1), ('right', 1)):
            for limb, target_key, origin, spread in [('leg', side + '_foot', pelvis, .09), ('arm', side + '_hand', shoulder, .13)]:
                start = origin + lateral * height * spread * sign
                default = base + initial_lateral * height * .09 * sign if limb == 'leg' else start + np.array([0, 0, -height * .32])
                target = _vec(a.get(target_key, default)) * (1 - u) + _vec(b.get(target_key, default)) * u
                support = limb == 'leg'
                gait = person.get('gait')
                if natural_frame is not None and target_key not in a and target_key not in b:
                    if limb == 'leg':
                        target = natural_frame['feet'][side]['target'].copy()
                        support = natural_frame['feet'][side]['support']
                    else:
                        target += forward * sign * natural_frame['arm_swing_m']
                elif limb == 'leg' and gait and natural is None and target_key not in a and target_key not in b:
                    period = float(gait.get('period', 1)); require(math.isfinite(period) and period > 0, 'Invalid gait period')
                    lift = float(gait.get('lift', .06)); require(math.isfinite(lift) and 0 <= lift <= height, 'Invalid gait lift')
                    phase = t / period + (0 if sign < 0 else .5)
                    cycle = math.floor(phase); f = phase - cycle
                    stride = _vec(gait['stride']); anchor = base + initial_lateral * height * .09 * sign + stride * cycle
                    support = f < .6
                    swing = max(0., (f - .6) / .4)
                    target = anchor + stride * (swing * swing * (3 - 2 * swing)) + [0, 0, lift * math.sin(math.pi * swing)]
                contact_target = target.copy()
                sole_offset = np.zeros(3)
                if limb == 'leg' and meshes is not None:
                    normal = _surface_normal(terrain, contact_target)
                    foot_quats[side] = _binding_quat(-normal, lateral, forward)
                    sole_offset = rotate(foot_quats[side], [soles[side] * height])[0]
                    target = contact_target - sole_offset
                mid, end, angle, error = _ik(start, target, lengths[limb], forward)
                errors.append(error)
                lo, hi = person.get('joint_limits', {}).get('knee' if limb == 'leg' else 'elbow', [0, 170])
                angles.append(lo <= angle <= hi)
                joints[side + '_' + limb] = {'root': start.tolist(), 'middle': mid.tolist(), 'end': end.tolist(), 'target': target.tolist(), 'flexion_deg': angle, 'target_error_m': error}
                segments += [(side + '_' + limb + '_upper', start, mid, height * .045), (side + '_' + limb + '_lower', mid, end, height * .035)]
                if limb == 'leg':
                    # A stationary authored sole is a support candidate; terrain contact is checked separately.
                    support = support and (target_key not in a or np.linalg.norm(_vec(a[target_key]) - _vec(b.get(target_key, a[target_key]))) < 1e-7)
                    if support and previous_support.get(side):
                        slide.append(float(np.linalg.norm(end + sole_offset - previous_feet[side])))
                    previous_feet[side] = end + sole_offset; previous_support[side] = support
                    frame_contacts[side] = {'support_candidate': bool(support), 'ankle': end.tolist(), 'target': contact_target.tolist(),
                                            'support_point': (end + sole_offset).tolist(),
                                            'contact_geometry': 'mesh_sole' if meshes is not None else 'analytic_endpoint'}
        if meshes is not None:
            bindings = {}
            aliases = {'arm_upper': 'upperarm', 'arm_lower': 'forearm',
                       'leg_upper': 'thigh', 'leg_lower': 'shin'}
            for part, start, end, radius in segments:
                binding = part
                for source, destination in aliases.items():
                    if part.endswith('_' + source):
                        binding = part[:-len(source)] + destination
                bindings[binding] = (((start + end) / 2), _binding_quat(end - start, lateral, forward))
            bindings['pelvis'] = (pelvis, _binding_quat([0, 0, 1], lateral, forward))
            for side in ('left', 'right'):
                for tip, limb, segment in (('hand', 'arm', 'forearm'), ('foot', 'leg', 'shin')):
                    bindings[side + '_' + tip] = (np.asarray(joints[side + '_' + limb]['end']),
                                                   foot_quats[side] if tip == 'foot' else bindings[side + '_' + segment][1])
            for mesh in meshes:
                origin, bone_q = bindings[mesh['part']]
                entity_id = name + ':' + mesh['id']
                offset = _vec(mesh.get('offset', [0, 0, 0])) * height
                pose = {'position': (origin + rotate(bone_q, [offset])[0]).tolist(),
                        'quaternion': multiply(bone_q, mesh.get('quaternion', [0, 0, 0, 1])), 'exists': True}
                if frame == 0:
                    additions.append({'id': entity_id, 'vertices': (np.asarray(mesh['vertices']) * height).tolist(),
                                      'indices': list(mesh['indices']), 'rgba': list(mesh['rgba']),
                                      'position': pose['position'], 'quaternion': pose['quaternion'],
                                      'scope': 'declared_completion', 'motion': 'fixed', 'collision': False,
                                      'motion_subject': name, 'parent': name, 'rig_part': mesh['part']})
                    tracks[entity_id] = []
                tracks[entity_id].append(pose)
        else:
            for part, start, end, radius in segments:
                entity_id = name + ':' + part; length = float(np.linalg.norm(end - start))
                pose = {'position': ((start + end) / 2).tolist(), 'quaternion': _quat(end - start), 'exists': True}
                if frame == 0:
                    e = primitive('cylinder', entity_id, pose['position'], [radius * 2, radius * 2, length], rgba, scope='declared_completion')
                    e['quaternion'] = pose['quaternion']; e['motion_subject'] = name; e['parent'] = name
                    additions.append(e); tracks[entity_id] = []
                tracks[entity_id].append(pose)
        skeleton.append({'time': t, 'root': root.tolist(), 'yaw': math.degrees(yaw), 'joints': joints, 'feet': frame_contacts,
                         **({'body_root': body_root.tolist(), 'posture_profile': 'support-fit-v1'} if support_fit else {})})
        contacts.append(frame_contacts)
    checks = [_check(name + ':ik_reach', max(errors) < 1e-5, max_error_m=max(errors)),
              _check(name + ':joint_limits', all(angles)),
              _check(name + ':foot_slide', max(slide, default=0) < .002, max_slide_m=max(slide, default=0)),
              _check(name + ':bone_length', all(abs(np.linalg.norm(np.asarray(j['middle']) - j['root']) - lengths['leg' if k.endswith('leg') else 'arm']) < 1e-6 and abs(np.linalg.norm(np.asarray(j['end']) - j['middle']) - lengths['leg' if k.endswith('leg') else 'arm']) < 1e-6 for row in skeleton for k, j in row['joints'].items()))]
    require(set(person.get('expect', [])) <= {'motion'}, 'Unknown person expectation')
    moved = any(np.linalg.norm(np.asarray(p['position']) - v[0]['position']) > 1e-4 or abs(np.dot(p['quaternion'], v[0]['quaternion'])) < 1 - 1e-8 for v in tracks.values() for p in v)
    if 'motion' in person.get('expect', []):
        checks.append(_check(name + ':motion', moved))
    return additions, tracks, {'id': name, 'kind': 'articulated_ik_proxy', 'identity': person.get('identity'), 'identity_verified': False, 'subject_asset_sha256': digest(asset) if asset is not None else None, 'subject_asset_schema': SUBJECT_ASSET_SCHEMA if asset is not None else None, 'observed_motion': moved, 'sole_geometry': {side: {'point': point.tolist(), 'units': 'height', 'frame': 'foot_binding', 'derivation': 'mesh_support_plane_local_positive_z'} for side, point in soles.items()}, 'bone_lengths_m': lengths, 'frames': skeleton}, checks, roots


def _boundaries(boundaries, paths, fps):
    events = []; checks = []
    for b in boundaries:
        require(b['subject'] in paths, 'Boundary subject is not introduced')
        pts = np.asarray(paths[b['subject']]); kind = b['kind']
        if kind == 'plane':
            normal = _vec(b['normal']); require(np.linalg.norm(normal) > 1e-9, 'Invalid boundary normal')
            distances = pts @ normal - float(b['offset']); inside = distances <= 0
        elif kind == 'region':
            lo, hi = _vec(b['min']), _vec(b['max']); require((hi > lo).all(), 'Invalid region')
            inside = ((pts >= lo) & (pts <= hi)).all(axis=1)
        else:
            raise ValueError('Unsupported boundary kind')
        observed = []
        for i in range(1, len(pts)):
            transitions = []
            if kind == 'plane':
                if inside[i] != inside[i - 1]:
                    fraction = abs(distances[i - 1]) / (abs(distances[i - 1]) + abs(distances[i]))
                    transitions.append((fraction, 'enter' if inside[i] else 'exit'))
            else:
                # Slab intersection also detects complete transits between samples.
                delta = pts[i] - pts[i - 1]; entry, leave = 0., 1.; valid = True
                for axis in range(3):
                    if abs(delta[axis]) < 1e-12:
                        valid &= lo[axis] <= pts[i - 1, axis] <= hi[axis]
                    else:
                        aa, bb = sorted(((lo[axis] - pts[i - 1, axis]) / delta[axis], (hi[axis] - pts[i - 1, axis]) / delta[axis]))
                        entry = max(entry, aa); leave = min(leave, bb)
                if valid and entry < leave:
                    if not inside[i - 1] and 0 <= entry <= 1:
                        transitions.append((entry, 'enter'))
                    if not inside[i] and 0 <= leave <= 1:
                        transitions.append((leave, 'exit'))
            for fraction, event_kind in transitions:
                event = {'kind': event_kind, 'boundary': b['id'], 'subject': b['subject'], 'time': (i - 1 + fraction) / fps, 'time_precision': 'linear_segment'}
                if b['subject'] == '$camera':
                    event['measurement'] = 'sampled_camera_eye_geometry'
                events.append(event); observed.append(event_kind)
        for expected in b.get('expect', []):
            require(expected in ('enter', 'exit'), 'Unsupported boundary event expectation')
            detail = {'measurement': 'sampled_camera_eye_geometry'} if b['subject'] == '$camera' else {}
            checks.append(_check(b['id'] + ':' + expected, expected in observed, **detail))
    return events, checks



def _triangle_distance(point, triangles):
    """Closest Euclidean distance, including triangle interiors and finite edges."""
    if not len(triangles):
        return math.inf
    p = np.asarray(point, float)
    a, b, c = (triangles[:, i] for i in range(3))
    normal = np.cross(b - a, c - a)
    norm2 = (normal * normal).sum(1)
    signed = ((p - a) * normal).sum(1)
    projected = p - normal * (signed / np.maximum(norm2, 1e-18))[:, None]
    inside = norm2 > 1e-18
    distances = []
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        inside &= (np.cross(edge, projected - start) * normal).sum(1) >= -1e-9
        u = np.clip(((p - start) * edge).sum(1) / np.maximum((edge * edge).sum(1), 1e-18), 0, 1)
        distances.append(np.linalg.norm(p - start - u[:, None] * edge, axis=1))
    distances.append(np.where(inside, np.abs(signed) / np.sqrt(np.maximum(norm2, 1e-18)), math.inf))
    return float(np.min(distances))


def _terrain_contacts(world, rigs, tris=None):
    """Measure actual sole support distance to source triangles at its XY coordinate."""
    if not rigs:
        return []
    if tris is None:
        tris = _source_triangles(world)
    origins = tris[:, 0]
    edge_b, edge_c = tris[:, 1] - origins, tris[:, 2] - origins
    determinant = edge_b[:, 0] * edge_c[:, 1] - edge_b[:, 1] * edge_c[:, 0]
    valid = np.abs(determinant) > 1e-12
    divisor = np.where(valid, determinant, 1.)
    reports = []
    for rig in rigs:
        if rig.get('support_geometry') == 'calibrated_contacts':
            entities={e['id']:e for e in world['entities']}; triangles={}; distances=[]
            for frame in rig['frames']:
                for group,endpoint in (('feet','ankle'),('hands','hand')):
                    for contact in frame[group].values():
                        if not contact['planted']:continue
                        eid=contact['entity'];require(eid in entities,'Calibrated support geometry is missing')
                        if eid not in triangles:triangles[eid]=_source_triangles({'entities':[entities[eid]]})
                        distances.append(_triangle_distance(contact[endpoint],triangles[eid]))
            reports.append(_check(rig['id']+':contact_anchor_geometry',bool(distances) and max(distances)<=.06,
                measurement='actual_limb_endpoint_to_bound_source_surface',maximum_distance_m=max(distances,default=math.inf),
                samples=len(distances),kinematic_contacts_assessed=True,articulated_dynamics_assessed=False))
            continue
        if rig.get('seated_support'):
            entity = rig['seated_support']
            require(entity in {e['id'] for e in world['entities']}, 'Seated support geometry is missing')
            triangles = _source_triangles({**world,'entities':[e for e in world['entities'] if e['id']==entity]})
            distances = [_triangle_distance(row['seat_point'],triangles) for row in rig['frames']]
            reports.append(_check(rig['id']+':seated_support',max(distances)<=.08,
                                  measurement='seat_point_to_declared_surface',maximum_distance_m=max(distances),
                                  feet_grounding_assessed=False,samples=len(distances)))
            continue
        if rig.get('support_geometry') == 'connection_proximity':
            connection = rig['connection']
            ids = set(connection['contact_entities'])
            require(ids <= {e['id'] for e in world['entities']}, 'Connection contact geometry is missing')
            contacts = _source_triangles({**world, 'entities': [e for e in world['entities'] if e['id'] in ids]})
            distances = [_triangle_distance(row['root'], contacts) for row in rig['frames']]
            # A coarse controller has no articulated contact solver. This checks the root's
            # proximity to real declared geometry, not anatomical foot or hand placement.
            reports.append(_check(rig['id'] + ':connection_support', max(distances) <= .75,
                measurement='root_to_declared_geometry', maximum_distance_m=max(distances),
                anatomical_contact_assessed=False, samples=len(distances)))
            continue
        errors = []; count = 0
        for frame in rig['frames']:
            for foot in frame['feet'].values():
                if not foot['support_candidate']:
                    foot['contact'] = None
                    continue
                point = np.asarray(foot.get('support_point', foot['ankle']))
                delta = point[:2] - origins[:, :2]
                u = (delta[:, 0] * edge_c[:, 1] - delta[:, 1] * edge_c[:, 0]) / divisor
                v = (edge_b[:, 0] * delta[:, 1] - edge_b[:, 1] * delta[:, 0]) / divisor
                mask = valid & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
                heights = (origins[:, 2] + u * edge_b[:, 2] + v * edge_c[:, 2])[mask]
                distance = float(np.min(np.abs(point[2] - heights))) if heights.size else None
                contact = distance is not None and distance <= .025
                foot.update(contact=contact, surface_distance_m=distance)
                count += 1
                if not contact:
                    errors.append({'time': frame['time'], 'ankle': foot['ankle'], 'support_point': point.tolist(), 'distance_m': distance})
        reports.append(_check(rig['id'] + ':terrain_contact', not errors if count else None, samples=count, failures=errors))
        unsupported = [row['time'] for row in rig['frames'] if not any(foot.get('contact') for foot in row['feet'].values())]
        reports.append(_check(rig['id'] + ':support', not unsupported, unsupported_times=unsupported))
    return reports


def _collision_world(world, case, frames, *, reference_ids=()):
    """Pose static colliders and referenced environmental surfaces without changing flags."""
    sample_case = deepcopy(case)
    sample_case.setdefault('camera', {'eye': [[0, [0, 0, 1]], [1, [0, 0, 1]]], 'target': [[0, [0, 0, 0]], [1, [0, 0, 0]]]})
    initial = state_at(world, sample_case, 0)['objects']
    fractions = {i / (frames - 1) for i in range(frames)}
    for track in case.get('joints', {}).values():
        fractions.update(t for t, _ in track)
    for track in case.get('entity_tracks', {}).values():
        fractions.update(track['times'])
    for track in case.get('objects', {}).values():
        fractions.update(t for t, _ in track.get('translation', []))
    relevant = [e for e in world['entities'] if
                (e.get('collision', True) and e.get('scope') != 'background')
                or e['id'] in reference_ids]
    if case.get('joints') or case.get('objects') or case.get('articulations') or case.get('entity_tracks'):
        for fraction in sorted(fractions):
            state = state_at(world, sample_case, fraction)['objects']
            for entity in relevant:
                a, b = initial[entity['id']], state[entity['id']]
                require(a['exists'] == b['exists'] and np.allclose(a['position'], b['position'], atol=1e-8, rtol=0) and abs(abs(np.dot(a['quaternion'], b['quaternion'])) - 1) < 1e-8, 'Animated source collider needs a dynamic-world solver')
    source = deepcopy(world)
    source['entities'] = [{**e, 'position': initial[e['id']]['position'], 'quaternion': initial[e['id']]['quaternion'], 'motion': 'fixed'} for e in relevant if initial[e['id']]['exists']]
    source['joints'] = {}
    return source

def compile_motion(world, base_case, spec, *, frames, fps):
    """Return immutable-input compilation; positions in metres, controls in seconds.

    Boundary events describe subject centres or the reserved $camera eye samples.
    These are geometric crossings only. Visibility requires rendered masks and
    is intentionally NOT_APPLICABLE here. Physics uses fixed substeps and static
    source triangles; person motion is explicitly kinematic, not dynamics.
    """
    require(spec.get('schema') == SCHEMA and spec.get('units') == 'm', 'Motion schema/units mismatch')
    require(isinstance(spec.get('seed'), int), 'Explicit integer seed required')
    require(math.isfinite(fps), 'FPS must be finite')
    require(len(spec.get('boundaries', [])) <= 128, 'Boundary budget exceeded')
    require(isinstance(frames, int) and 2 <= frames <= 1800 and 0 < fps <= 240, 'Frame budget exceeded')
    substeps = spec.get('substeps', 4); require(isinstance(substeps, int) and 1 <= substeps <= 64, 'Substep budget exceeded')
    bodies, persons = spec.get('bodies', []), spec.get('persons', [])
    time_compression = spec.get('time_compression', 1)
    all_bodies = validate_recipes(bodies, {e['id'] for e in world['entities']}, time_compression)
    require(time_compression == 1 or not persons, 'Time compression with articulated controls is unsupported')
    for body in all_bodies:
        if 'release_frame' in body:
            require(type(body['release_frame']) is int and 0 <= body['release_frame'] < frames,
                    'Invalid release frame')
            require(time_compression == 1, 'Scheduled release requires real time')
        _body_entity(body)
        if body.get('object_asset'):
            bounds=object_assets.bounds(body['object_asset'],body.get('asset_scale',1))
            size=np.asarray(body['size'],float);extent=np.asarray(bounds['extent'])
            require(np.all(np.abs(extent-size)<=.05*np.maximum(size,1e-4)+1e-6),
                    'Object collision hull dimensions differ from its frozen photographic mesh; match size or subject_scale')
        _vec(body.get('linear_velocity', [0, 0, 0])); _vec(body.get('angular_velocity', [0, 0, 0]))
    if time_compression != 1 or any(any(k in b for k in ('fracture','buoyancy','aerodynamics','fluid'))for b in bodies):
        substeps = max(substeps, math.ceil(time_compression / fps / .02))
        require(substeps <= 64, 'Recipe physical timestep requires too many substeps')
    require(len(bodies) <= 64 and len(persons) <= 16 and frames * substeps <= 115200, 'Motion budget exceeded')
    boundaries = spec.get('boundaries', [])
    require(bodies or persons or boundaries, 'Motion spec is empty')
    if not bodies and not persons:
        require(all(b.get('subject') == '$camera' for b in boundaries), 'Boundary subject is not introduced')
    case = deepcopy(base_case); additions = case.setdefault('additions', []); tracks = case.setdefault('entity_tracks', {})
    require('fluid_interactions'not in case,'Fluid contact exceptions are compiler-owned')
    if any('fluid'in b for b in bodies):
        case['fluid_interactions']={b.get('group',b['id']):list(b['fluid']['surface_entities'])for b in bodies if 'fluid'in b}
    occupied = {e['id'] for e in world['entities'] + additions}; ids = [b['id'] for b in all_bodies + persons] + [b['buoyancy']['surface']['id'] for b in bodies if 'surface' in b.get('buoyancy', {})]
    require(all(isinstance(name, str) and name for name in ids), 'Motion ids must be nonempty strings')
    require('$camera' not in ids, '$camera is a reserved boundary subject')
    require(len(ids) == len(set(ids)) and not occupied.intersection(ids), 'Motion ids must be unique')
    for body in bodies:
        require(set(body.get('expect', [])) <= {'motion', 'contact', 'impact', 'rebound', 'settle', 'fracture', 'float'}, 'Unknown body expectation')
    for person in persons:
        require(set(person.get('expect', [])) <= {'motion'}, 'Unknown person expectation')
    fluid_references = {name for body in bodies for name in body.get('fluid', {}).get('surface_entities', [])}
    source_world = _collision_world(world, base_case, frames, reference_ids=fluid_references) if bodies or persons else deepcopy(world)
    events = []; checks = []; raw = {}; rigs = []; paths = {}; velocities = {}; solver = None
    fragment_parents = {f['id']: b['id'] for b in bodies for f in b.get('fracture', {}).get('fragments', [])}
    for b in all_bodies:
        entity = _body_entity(b)
        if b['id'] in fragment_parents:
            entity['motion_subject'] = fragment_parents[b['id']]; entity['parent'] = fragment_parents[b['id']]
        if b.get('group'):
            entity['motion_subject'] = b['group']; entity['parent'] = b['group']
        additions.append(entity)
    if bodies:
        requested_substeps = spec.get('substeps', 4)
        attempts, spent = [], 0
        while True:
            raw, events, checks, velocities, solver = _dynamics(source_world, bodies, frames, fps, substeps, _vec(spec.get('gravity', [0, 0, -9.81])), time_compression=time_compression, seed=spec['seed'])
            spent += solver['steps']
            penetration = next((c for c in checks if c['name'] == 'rigid_body_penetration'), {})
            attempts.append({'substeps': substeps, 'steps': solver['steps'],
                             'penetration': penetration})
            # Refine the integration step within the fixed budget and contact tolerances.
            if (penetration.get('status') != 'FAIL' or substeps >= 64
                    or spent + (frames - 1) * substeps * 2 > 115200):
                break
            substeps *= 2
        solver.update(requested_substeps=requested_substeps, effective_substeps=substeps,
                      numerical_attempts=attempts, total_simulation_steps=spent)

        paths.update({b['id']: [p['position'] for p in raw[b['id']]] for b in bodies})
        surface_entities, surface_poses = fluid_surfaces(bodies, solver.get('hydrostatics', {}))
        additions.extend(surface_entities); raw.update(surface_poses)
    terrain = _source_triangles(source_world) if persons else None
    for person in persons:
        if (person.get('connection') or {}).get('contact_animation'):
            from .climbing import validate_anchors
            validate_anchors(person['connection'], source_world, _triangle_distance)
        ents, person_tracks, rig, person_checks, roots = _person(person, frames, fps, terrain)
        require(not {e['id'] for e in ents}.intersection(occupied | set(raw)), 'Rig id collision')
        additions.extend(ents); raw.update(person_tracks); rigs.append(rig); checks.extend(person_checks); paths[person['id']] = roots
    for body in bodies:
        if not body.get('object_asset'):continue
        entities,posed=object_assets.expand(body['object_asset'],body['id'],raw[body['id']],
            scale=body.get('asset_scale',1),group=body.get('group'),identity=body.get('identity'))
        root=next(e for e in additions if e['id']==body['id'])
        entities[0]['collision_proxy']={'shape':body['shape'],'size':body['size'],
            'visual_geometry_separate':True,'source_entity_sha256':digest(root)}
        additions[:]=[e for e in additions if e['id']!=body['id']]+entities
        for name,poses in posed.items():
            require(name==body['id']or name not in raw,'Object detail id collision')
            raw[name]=poses
        for entity in additions:
            if entity.get('parent')==body['id']and entity.get('id')in fragment_parents:
                entity['subject_identity']=deepcopy(body.get('identity'))
                entity['object_asset_sha256']=digest(body['object_asset'])
    checks.extend(_terrain_contacts(source_world, rigs, terrain))
    times = [i / (frames - 1) for i in range(frames)]
    for name, poses in raw.items():
        require(name not in tracks, 'Motion track already exists')
        tracks[name] = {'times': times, 'poses': poses}
    if any(b.get('subject') == '$camera' for b in boundaries):
        camera = base_case.get('camera', {})
        eye_track = camera.get('eye', [])
        require(isinstance(eye_track, list) and len(eye_track) >= 2
                and all(isinstance(key, (list, tuple)) and len(key) == 2 for key in eye_track),
                'Camera eye needs a keyframe track')
        eye_times = np.asarray([key[0] for key in eye_track], dtype=float)
        require(np.isfinite(eye_times).all() and eye_times[0] == 0 and eye_times[-1] == 1
                and (np.diff(eye_times) > 0).all(), 'Camera eye times must increase across [0,1]')
        for _, eye in eye_track:
            _vec(eye)
        paths['$camera'] = [_vec(state_at(world, base_case, fraction)['camera']['eye']).tolist()
                            for fraction in times]
    boundary_events, boundary_checks = _boundaries(boundaries, paths, fps)
    events.extend(boundary_events); checks.extend(boundary_checks)
    checks += [_check('finite_poses', all(np.isfinite(p['position'] + p['quaternion']).all() for poses in raw.values() for p in poses)),
               _check('rendered_visibility'), _check('identity_recognition'), _check('articulated_dynamics')]
    case.setdefault('action_events', []).extend(deepcopy(events))
    case['motion_subjects'] = [{'id': b['id'], 'group': b.get('group', b['id']), 'kind': 'rigid_body'} for b in bodies] + [{'id': p['id'], 'group': p['id'], 'kind': 'articulated_person', 'height_reference': p['height']} for p in persons]
    for rig in rigs:
        if rig.get('animation_recipe'):
            case.setdefault('contact_animation_records', []).append({
                'subject':rig['id'], 'recipe':deepcopy(rig['animation_recipe']),
                'frames':[{'time':r['time'],'phase':r['contact_phase'],'root':r['root'],
                           'authored_root':r['authored_root'],'weight_transfer_offset_m':r['weight_transfer_offset_m'],
                           'feet':r['feet'],'hands':r['hands']} for r in rig['frames']]})
    for person, declaration in zip(persons, case['motion_subjects'][len(bodies):]):
        if person.get('seat_height_m') is not None:
            declaration.update(posture='seated', standing_height_reference=person['height'],
                               height_reference=person['seat_height_m'] + .6 * person['height'] + .005)
        if person.get('proxy_mode') == 'coarse-v1' and person['controls'][0].get('body_lean_deg', 0):
            pose = case['entity_tracks'][person['id'] + '-body']['poses'][0]
            declaration['height_axis'] = rotate(pose['quaternion'], [[0, 0, 1]])[0].tolist()
    motion = {'schema': 'worldharness-motion-v1', 'input': deepcopy(spec), 'input_sha256': digest(spec),
              'world_sha256': digest(world), 'collision_world_sha256': digest(source_world), 'base_case_sha256': digest(base_case), 'seed': spec['seed'], 'units': 'm',
              'frames': frames, 'fps': fps, 'duration_seconds': (frames - 1) / fps, 'time_compression': time_compression, 'physical_duration_seconds': (frames - 1) / fps * time_compression, 'solver': solver,
              'rigs': rigs, 'velocities': velocities, 'events': events,
              'coverage': {'rigid_bodies': [b['id'] for b in bodies], 'articulated_persons': [p['id'] for p in persons], 'articulated_motion': [r['id'] for r in rigs if r['observed_motion']], 'boundaries': [b['id'] for b in spec.get('boundaries', [])]},
              'checks': {'status': 'REWORK' if any(c['status'] == 'FAIL' for c in checks) else 'PASS', 'checks': checks}}
    return {'case': case, 'motion': motion}
