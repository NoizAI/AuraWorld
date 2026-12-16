"""Bounded contact fracture and upright heave recipes in SI units.

These are proxy physics models: convex collision for fragments and prescribed
upright/XY attitude for an ellipsoidal displacement hull, not fracture mechanics
or a fluid solver. Fracture time is observed; support release may be scheduled.
"""
import math

import numpy as np

from ...core import require
from ...world.geometry import rotate, multiply, box
from . import forcefields
from .forcefields import bounded_number as _number


def expanded_bodies(bodies):
    return [item for b in bodies for item in [b] + b.get('fracture', {}).get('fragments', [])]


def dynamics_options(body):
    """Only explicit overrides; omission retains the engine's existing defaults."""
    options = {}
    if 'damping' in body:
        damping = body['damping']
        require(isinstance(damping, dict) and set(damping) <= {'linear', 'angular'}, 'Invalid damping fields')
        for key in damping:
            options[key + 'Damping'] = _number(damping[key], 0, 1, key + ' damping')
    return options


def validate_recipes(bodies, source_ids, time_compression):
    _number(time_compression, 1, 32, 'time_compression')
    all_bodies = expanded_bodies(bodies)
    require(len(all_bodies) <= 128, 'Expanded body budget exceeded')
    ids = [b['id'] for b in all_bodies]
    require(len(ids) == len(set(ids)), 'Fragment and body ids must be unique')
    for body in all_bodies:
        dynamics_options(body)
    for body in bodies:
        forcefields.validate(body,source_ids)
        require('fracture' not in body.get('expect', []) or 'fracture' in body, 'Fracture expectation requires fracture recipe')
        require('float' not in body.get('expect', []) or 'buoyancy' in body or 'fluid'in body, 'Float expectation requires buoyancy recipe')
        if 'fracture' in body:
            f = body['fracture']; fragments = f.get('fragments', [])
            require(2 <= len(fragments) <= 32, 'Fragment count must be 2..32')
            targets = f.get('contact_entities', [])
            require(isinstance(targets, list) and targets and set(targets) <= source_ids, 'Fracture requires known source contact entities')
            _number(f.get('min_impact_energy_j'), 1e-9, 1e6, 'fracture threshold')
            _number(f.get('dispersion_energy_fraction', 0), 0, .5, 'dispersion fraction')
            mass = _number(body.get('mass', 1), 1e-6, 1e6, 'body mass')
            masses = []
            for piece in fragments:
                require(not any(k in piece for k in ('fracture', 'buoyancy', 'fluid', 'aerodynamics', 'expect', 'linear_velocity', 'angular_velocity', 'release_frame')), 'Nested fragment recipes or prescribed fragment velocities forbidden')
                masses.append(_number(piece.get('mass'), 1e-6, 1e6, 'fragment mass'))
                offset = np.asarray(piece['position'], float)
                require(offset.shape == (3,) and np.isfinite(offset).all() and np.linalg.norm(offset) <= max(body['size']) * 2, 'Invalid fragment local offset')
                require(len(piece.get('vertices', [])) <= 2048 and len(piece.get('indices', [])) <= 12288, 'Fragment mesh budget exceeded')
            require(abs(sum(masses) - mass) <= max(1e-9, mass * 1e-6), 'Fragment masses must conserve parent mass')
            centre = np.average([p['position'] for p in fragments], axis=0, weights=masses)
            require(np.linalg.norm(centre) <= 1e-6, 'Fragment mass centre must equal parent origin')
        if 'buoyancy' in body:
            require('fracture' not in body, 'Combined fracture and buoyancy unsupported')
            f = body['buoyancy']
            _number(f.get('fluid_density_kg_m3', 1000), 1, 20000, 'fluid density')
            _number(f.get('water_level_m'), -10000, 10000, 'water level')
            maximum = _number(f.get('max_water_level_m'), -10000, 10000, 'maximum water level')
            require(maximum >= f['water_level_m'], 'Maximum water level below initial level')
            _number(f.get('flow_m3_s', 0), 0, 100, 'flow')
            _number(f.get('basin_area_m2'), 1e-6, 1e6, 'basin area')
            _number(f.get('linear_drag_kg_s', 0), 0, 1e4, 'heave drag')
            axes = np.asarray(f.get('half_extents'), float)
            require(axes.shape == (3,) and np.isfinite(axes).all() and (axes > 1e-4).all() and (axes <= 100).all(), 'Invalid displacement hull axes')
            q = np.asarray(body.get('quaternion', [0, 0, 0, 1]), float)
            require(q.shape == (4,) and abs(q[0]) + abs(q[1]) < 1e-8, 'Upright heave requires vertical initial attitude')
            if 'surface' in f:
                surface = f['surface']
                require(isinstance(surface, dict), 'Invalid fluid surface')
                require(set(surface) <= {'id', 'bounds', 'rgba', 'thickness_m'}, 'Unsupported fluid surface fields')
                require(isinstance(surface.get('id'), str) and surface['id'], 'Fluid surface id required')
                bounds = np.asarray(surface.get('bounds'), float)
                require(bounds.shape == (4,) and np.isfinite(bounds).all() and np.abs(bounds).max() <= 10000
                        and bounds[2] > bounds[0] and bounds[3] > bounds[1], 'Invalid fluid surface bounds')
                rgba = np.asarray(surface.get('rgba'), float)
                require(rgba.shape == (4,) and np.isfinite(rgba).all() and ((rgba >= 0) & (rgba <= 1)).all()
                        and rgba[3] > 0, 'Invalid fluid surface rgba')
                _number(surface.get('thickness_m', .003), 1e-5, 1, 'fluid surface thickness')
    return all_bodies


def submerged_volume(depth, axes):
    """Exact horizontal cap volume of a vertical ellipsoid, bottom at depth zero."""
    a, b, c = axes
    d = min(max(depth, 0.), 2 * c)
    return math.pi * a * b * (d * d / c - d ** 3 / (3 * c * c))


def equilibrium_draft(mass, density, axes):
    require(0 < mass < density * submerged_volume(2 * axes[2], axes), 'Hull cannot support specified mass')
    lo, hi = 0., 2 * axes[2]
    for _ in range(60):
        mid = (lo + hi) / 2
        if density * submerged_volume(mid, axes) < mass:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sphere_bounce(body_id, position, *, radius, mass, restitution, friction, velocity=(0, 0, 0)):
    """Build parameters only; the solver must observe each impact and rebound."""
    _number(radius, 1e-4, 100, 'radius'); _number(mass, 1e-6, 1e6, 'mass')
    _number(restitution, 0, 1, 'restitution'); _number(friction, 0, 10, 'friction')
    return {'id': body_id, 'shape': 'sphere', 'position': list(position), 'size': [2 * radius] * 3,
            'mass': mass, 'restitution': restitution, 'friction': friction,
            'linear_velocity': list(velocity), 'expect': ['impact', 'rebound']}



def fluid_surfaces(bodies, hydrostatics):
    """Render only explicit bounds, using the solver's sampled free-surface level."""
    additions, tracks = [], {}
    for body in bodies:
        config = body.get('buoyancy', {}).get('surface')
        if config is None:
            continue
        lo_x, lo_y, hi_x, hi_y = config['bounds']
        thickness = config.get('thickness_m', .003)
        poses = [{'position': [(lo_x + hi_x) / 2, (lo_y + hi_y) / 2, sample['water_level_m'] - thickness / 2],
                  'quaternion': [0, 0, 0, 1], 'exists': True}
                 for sample in hydrostatics[body['id']]['samples']]
        entity = box(config['id'], poses[0]['position'], [hi_x - lo_x, hi_y - lo_y, thickness], config['rgba'], scope='declared_completion')
        entity['collision'] = False
        entity['fluid_surface_for'] = body['id']
        additions.append(entity); tracks[config['id']] = poses
    return additions, tracks

def event_dynamics(world, bodies, count, fps, substeps, gravity, *, time_compression, seed, entity_builder):
    import pybullet as p
    all_bodies = validate_recipes(bodies, {e['id'] for e in world['entities']}, time_compression)
    require(not any('buoyancy' in b or 'fluid'in b for b in bodies) or (abs(gravity[0]) + abs(gravity[1]) < 1e-9 and gravity[2] < 0), 'Buoyancy requires downward vertical gravity')
    dt = time_compression / fps / substeps
    require(dt <= .02, 'Physical timestep exceeds recipe limit; increase substeps')
    client = p.connect(p.DIRECT); kw = {'physicsClientId': client}
    rng = np.random.default_rng(seed)
    tracks = {b['id']: [] for b in all_bodies}; velocities = {b['id']: [] for b in all_bodies}
    events = []; checks = []; names = {}; active = {}; uid_by_name = {}; last = {}; hydro = {}; fractured = set(); fields={}; inertias={}; scheduled = {}
    staged = any('release_frame' in b for b in bodies)
    def check(name, ok, **detail):
        checks.append({'name': name, 'status': 'PASS' if ok else 'FAIL', **detail})
    def event(kind, name, step, **detail):
        events.append({'kind': kind, 'subject': name, 'time': step / fps / substeps,
                       'physical_time': step * dt, **detail})
    def spawn(body, position=None, quaternion=None, linear=None, angular=None):
        e = entity_builder(body); size = body['size']; kind = body['shape']
        args = {'sphere': {'radius': size[0] / 2}, 'box': {'halfExtents': [s / 2 for s in size]},
                'cylinder': {'radius': size[0] / 2, 'height': size[2]}, 'convex': {'vertices': e['vertices']}}[kind]
        shape = p.createCollisionShape({'sphere': p.GEOM_SPHERE, 'box': p.GEOM_BOX, 'cylinder': p.GEOM_CYLINDER, 'convex': p.GEOM_MESH}[kind], **args, **kw)
        mass = _number(body.get('mass', 1), 1e-6, 1e6, 'mass')
        restitution = _number(body.get('restitution', .5), 0, 1, 'restitution')
        friction = _number(body.get('friction', .5), 0, 10, 'friction')
        uid = p.createMultiBody(mass, shape, basePosition=e['position'] if position is None else position,
                                baseOrientation=e['quaternion'] if quaternion is None else quaternion, **kw)
        p.changeDynamics(uid, -1, restitution=restitution, lateralFriction=friction, **dynamics_options(body), **kw)
        p.resetBaseVelocity(uid, body.get('linear_velocity', [0, 0, 0]) if linear is None else linear,
                            body.get('angular_velocity', [0, 0, 0]) if angular is None else angular, **kw)
        names[uid] = body['id']; active[uid] = body; uid_by_name[body['id']] = uid
        inertias[uid]=p.getDynamicsInfo(uid,-1,**kw)[2]
        return uid
    try:
        p.setGravity(*gravity, **kw); p.setTimeStep(dt, **kw)
        p.setPhysicsEngineParameter(deterministicOverlappingPairs=1, numSolverIterations=80, **kw)
        for e in world['entities']:
            if not e.get('collision', True) or e.get('scope') == 'background' or e.get('motion') == 'asset':
                continue
            collision = {} if (e.get('collision_proxy') or {}).get('shape') == 'convex' else {
                'indices': e['indices'], 'flags': p.GEOM_FORCE_CONCAVE_TRIMESH}
            shape = p.createCollisionShape(p.GEOM_MESH, vertices=e['vertices'], **collision, **kw)
            uid = p.createMultiBody(0, shape, basePosition=e['position'], baseOrientation=e.get('quaternion', [0, 0, 0, 1]), **kw)
            p.changeDynamics(uid, -1, restitution=1, lateralFriction=1, **kw); names[uid] = e['id']
        for b in bodies:
            uid=spawn(b)
            release = b.get('release_frame', 0)
            if release:
                scheduled[uid] = release
                p.changeDynamics(uid, -1, mass=0, **kw)
                p.resetBaseVelocity(uid, [0, 0, 0], [0, 0, 0], **kw)
            if 'aerodynamics'in b or 'fluid'in b:
                fields[b['id']]={'models':[k for k in ('aerodynamics','fluid')if k in b],
                    'attitude_and_xy':'free_simulated','samples':[]}
            if 'fluid'in b:
                targets=set(b['fluid']['surface_entities'])
                for other,name in names.items():
                    if name in targets:p.setCollisionFilterPair(uid,other,-1,-1,0,**kw)
            if 'buoyancy' in b:
                f = b['buoyancy']; axes = f['half_extents']; density = f.get('fluid_density_kg_m3', 1000)
                draft = equilibrium_draft(b.get('mass', 1), density, axes)
                hydro[b['id']] = {'model': 'upright_heave_ellipsoid_archimedes', 'full_fluid_solver': False,
                                  'surface_rendered': 'surface' in f, 'surface_entity_id': f.get('surface', {}).get('id'),
                                  'attitude_and_xy': 'prescribed_initial', 'maximum_level_model': 'excess inflow exits at maximum level', 'equilibrium_draft_m': draft, 'samples': []}
        def capture(step):
            for b in all_bodies:
                name = b['id']; uid = uid_by_name.get(name)
                if uid is not None:
                    xyz, q = p.getBasePositionAndOrientation(uid, **kw); v, w = p.getBaseVelocity(uid, **kw)
                    row = {'position': list(xyz), 'quaternion': list(q), 'exists': True}; last[name] = row
                    velocities[name].append({'linear': list(v), 'angular': list(w)})
                    if name in fields:
                        _,sample=forcefields.evaluate(b,xyz,q,v,w,gravity,dt,inertia=inertias[uid])
                        fields[name]['samples'].append({'time':step/fps/substeps,'physical_time':step*dt,**sample})
                    if name in hydro:
                        f = b['buoyancy']; level = min(f['max_water_level_m'], f['water_level_m'] + f.get('flow_m3_s', 0) / f['basin_area_m2'] * step * dt)
                        volume = submerged_volume(level - xyz[2] + f['half_extents'][2], f['half_extents'])
                        hydro[name]['samples'].append({'time': step / fps / substeps, 'physical_time': step * dt, 'water_level_m': level,
                                                      'overflow_volume_m3': max(0., f.get('flow_m3_s', 0) * step * dt - (f['max_water_level_m'] - f['water_level_m']) * f['basin_area_m2']), 'submerged_volume_m3': volume, 'buoyancy_n': f.get('fluid_density_kg_m3', 1000) * -gravity[2] * volume})
                else:
                    row = {**last.get(name, {'position': b['position'], 'quaternion': b.get('quaternion', [0, 0, 0, 1])}), 'exists': False}
                    velocities[name].append({'linear': [0., 0., 0.], 'angular': [0., 0., 0.]})
                tracks[name].append(row)
        previous = set(); pending_rebound = {}; penetration = 0.; step = 0
        p.performCollisionDetection(**kw)
        penetration = max([0.] + [-c[8] for c in p.getContactPoints(**kw)])
        capture(0)
        for frame in range(1, count):
            for uid, release in list(scheduled.items()):
                if release == frame - 1:
                    b = active[uid]
                    p.changeDynamics(uid, -1, mass=b.get('mass', 1), localInertiaDiagonal=inertias[uid], **kw)
                    p.resetBaseVelocity(uid, b.get('linear_velocity', [0, 0, 0]),
                                        b.get('angular_velocity', [0, 0, 0]), **kw)
                    event('release', b['id'], release * substeps, frame=release, gravity=gravity.tolist(),
                          linear_velocity=b.get('linear_velocity', [0, 0, 0]),
                          angular_velocity=b.get('angular_velocity', [0, 0, 0]))
                    del scheduled[uid]
            for _ in range(substeps):
                before = {u: tuple(np.asarray(x) for x in p.getBaseVelocity(u, **kw)) for u in active}
                for u, b in active.items():
                    if u in scheduled:
                        continue
                    if 'aerodynamics'in b or 'fluid'in b:
                        pos,q=p.getBasePositionAndOrientation(u,**kw)
                        terms,_=forcefields.evaluate(b,pos,q,*before[u],gravity,dt,inertia=inertias[u])
                        for force,centre,torque in terms:
                            p.applyExternalForce(u,-1,force.tolist(),centre.tolist(),p.WORLD_FRAME,**kw)
                            p.applyExternalTorque(u,-1,torque.tolist(),p.WORLD_FRAME,**kw)
                    if 'buoyancy' not in b:
                        continue
                    f = b['buoyancy']; pos, q = p.getBasePositionAndOrientation(u, **kw); vel = before[u][0]
                    # This explicit vertical guide is the model's stated kinematic constraint.
                    pos = [b['position'][0], b['position'][1], pos[2]]
                    p.resetBasePositionAndOrientation(u, pos, b.get('quaternion', [0, 0, 0, 1]), **kw)
                    p.resetBaseVelocity(u, [0, 0, vel[2]], [0, 0, 0], **kw)
                    level = min(f['max_water_level_m'], f['water_level_m'] + f.get('flow_m3_s', 0) / f['basin_area_m2'] * step * dt)
                    volume = submerged_volume(level - pos[2] + f['half_extents'][2], f['half_extents'])
                    drag = f.get('linear_drag_kg_s', 0)
                    damping_force = -drag * vel[2] / (1 + drag * dt / b.get('mass', 1))
                    force = f.get('fluid_density_kg_m3', 1000) * -gravity[2] * volume + damping_force
                    p.applyExternalForce(u, -1, [0, 0, force], pos, p.WORLD_FRAME, **kw)
                p.stepSimulation(**kw); step += 1; current = set(); breaks = {}
                contacts = p.getContactPoints(**kw)
                for c in contacts:
                    penetration = max(penetration, -c[8])
                    for u, other, normal in ((c[1], c[2], np.asarray(c[7])), (c[2], c[1], -np.asarray(c[7]))):
                        if u not in active or u in scheduled:
                            continue
                        b = active[u]; name = b['id']; pair = (u, other)
                        if not staged or c[9] > 0: current.add(pair)
                        speed = max(0., -float(np.dot(before[u][0], normal)))
                        energy = .5 * b.get('mass', 1) * speed ** 2
                        if pair not in previous and (not staged or c[9] > 0):
                            detail = {} if not staged else {
                                'frame': frame, 'substep': step, 'distance_m': c[8],
                                'point_on_subject': list(c[5] if u == c[1] else c[6]),
                                'point_on_other': list(c[6] if u == c[1] else c[5]),
                                'normal_impulse_ns': c[9] * dt,
                                'normal_energy_j': energy,
                                'velocity_before': before[u][0].tolist(),
                                'angular_velocity_before': before[u][1].tolist(),
                                'velocity_after': list(p.getBaseVelocity(u, **kw)[0]),
                                'angular_velocity_after': list(p.getBaseVelocity(u, **kw)[1])}
                            event('contact', name, step, other=names[other], normal=normal.tolist(), normal_force=c[9], **detail)
                            if speed > .05:
                                event('impact', name, step, other=names[other], normal_speed_m_s=speed, normal_energy_j=energy)
                                pending_rebound[u] = normal
                        f = b.get('fracture')
                        # Scheduled releases use resolved impulse. A fast body can reach the
                        # surface after the pre-integration distance has been measured.
                        if f and (staged or c[8] <= 1e-6) and c[9] > 0 and names[other] in f['contact_entities'] and energy >= f['min_impact_energy_j']:
                            if u not in breaks or energy > breaks[u][0]:
                                breaks[u] = (energy, names[other], c[9] * dt, normal.tolist(), list(c[6] if u == c[1] else c[5]))
                for u, (energy, other, impulse, normal, contact_point) in breaks.items():
                    b = active.pop(u); name = b['id']; f = b['fracture']; xyz, q = p.getBasePositionAndOrientation(u, **kw)
                    # Use resolved parent momentum after collision; angular transport is v + w cross r.
                    linear, angular = (np.asarray(x) for x in p.getBaseVelocity(u, **kw))
                    fragments = f['fragments']; masses = np.asarray([x['mass'] for x in fragments])
                    offsets = rotate(q, [x['position'] for x in fragments])
                    base = linear + np.cross(angular, offsets)
                    random = offsets + rng.normal(0, max(b['size']) * .05, offsets.shape)
                    random -= np.average(random, axis=0, weights=masses)
                    # Make added dispersion orthogonal to inherited relative motion so its energy is bounded exactly.
                    relative = base - linear
                    denom = float(np.sum(masses[:, None] * relative * relative))
                    if denom > 1e-15:
                        random -= relative * float(np.sum(masses[:, None] * random * relative)) / denom
                    budget = energy * f.get('dispersion_energy_fraction', 0)
                    norm_energy = .5 * float(np.sum(masses[:, None] * random * random))
                    kick = random * math.sqrt(budget / norm_energy) if norm_energy > 1e-15 else random * 0
                    vv = base + kick
                    momentum_error = float(np.linalg.norm(np.sum(masses[:, None] * vv, axis=0) - b.get('mass', 1) * linear))
                    added_energy = .5 * float(np.sum(masses[:, None] * (vv * vv - base * base)))
                    check(name + ':fracture_mass_momentum', momentum_error < 1e-6, momentum_error_kg_m_s=momentum_error)
                    check(name + ':dispersion_energy_budget', added_energy <= budget + 1e-8, added_energy_j=added_energy, budget_j=budget)
                    last[name] = {'position': list(xyz), 'quaternion': list(q), 'exists': False}
                    del uid_by_name[name]; p.removeBody(u, **kw); pending_rebound.pop(u, None)
                    current = {pair for pair in current if u not in pair}
                    fractured.add(name)
                    initial_conditions = []
                    for piece, offset, velocity in zip(fragments, offsets, vv):
                        piece_position = (np.asarray(xyz) + offset).tolist()
                        piece_q = multiply(q, piece.get('quaternion', [0, 0, 0, 1]))
                        spawn(piece, piece_position, piece_q, velocity.tolist(), angular.tolist())
                        initial_conditions.append({'id': piece['id'], 'mass': piece['mass'], 'position': piece_position,
                                                   'quaternion': piece_q, 'linear_velocity': velocity.tolist(), 'angular_velocity': angular.tolist()})
                    detail = {} if not staged else {'frame': frame, 'substep': step, 'normal': normal,
                        'point_on_other': contact_point, 'parent_disappears_step': step,
                        'children_appear_step': step, 'mass_error_kg': float(masses.sum()-b.get('mass', 1)),
                        'momentum_error_kg_m_s': momentum_error, 'dispersion_budget_j': budget}
                    event('fracture', name, step, other=other, impact_energy_j=energy, normal_impulse_ns=impulse, **detail,
                          fragments=[x['id'] for x in fragments], dispersion_energy_j=added_energy,
                          model='precut_convex_rigid_fragments', momentum_basis='post_contact_parent',
                          parent_position=list(xyz), parent_quaternion=list(q), parent_linear_velocity=linear.tolist(),
                          parent_angular_velocity=angular.tolist(), fragment_initial_conditions=initial_conditions)
                for u, normal in list(pending_rebound.items()):
                    if u in active and np.dot(p.getBaseVelocity(u, **kw)[0], normal) > .05:
                        event('rebound', names[u], step); del pending_rebound[u]
                previous = current
            capture(step)
        check('rigid_body_penetration', penetration <= .03, max_depth_m=penetration)
        for b in bodies:
            name = b['id']; rows = tracks[name]
            if 'fluid'in b:
                samples=fields[name]['samples'];fluid=[s['fluid']for s in samples]
                check(name+':fluid_horizontal_domain',all(s['horizontal_model_supported']for s in fluid))
                supported=[i for i,s in enumerate(fluid)if s['buoyancy_n']>=.9*b.get('mass',1)*-gravity[2]
                    and abs(velocities[name][i]['linear'][2])<.1]
                steady=next((i for i in supported if all(i+j in supported for j in range(3))),None)
                if steady is not None:event('float',name,steady*substeps,model='free_attitude_ellipsoid_displacement')
            if name in hydro:
                samples = hydro[name]['samples']
                lifted = [i for i, sample in enumerate(samples) if sample['buoyancy_n'] >= .9 * b.get('mass', 1) * -gravity[2]
                          and rows[i]['position'][2] > rows[0]['position'][2] + .002]
                if lifted:
                    event('float', name, lifted[0] * substeps)
                check(name + ':hydrostatic_finite', all(math.isfinite(s['buoyancy_n']) for s in samples))
            for kind in b.get('expect', []):
                if kind == 'motion':
                    observed = any(r['exists'] and np.linalg.norm(np.asarray(r['position']) - rows[0]['position']) > 1e-4 for r in rows)
                elif kind == 'settle':
                    members = [f['id'] for f in b['fracture']['fragments']] if name in fractured else [name]
                    tail_count = max(2, int(fps * .25))
                    observed = len(rows) >= tail_count and all(
                        all(row['exists'] for row in tracks[member][-tail_count:])
                        and all(np.linalg.norm(v['linear']) < .03 and np.linalg.norm(v['angular']) < .03 for v in velocities[member][-tail_count:])
                        and any(e['kind'] == 'contact' and e['subject'] == member for e in events)
                        for member in members)
                    if observed:
                        event('settle', name, step)
                else:
                    observed = any(e['kind'] == kind and e['subject'] == name for e in events)
                check(name + ':' + kind, observed)
        check('finite_dynamics_velocities', all(np.isfinite(v['linear'] + v['angular']).all() for rows in velocities.values() for v in rows))
        events.sort(key=lambda e: e['time'])
        return tracks, events, checks, velocities, {'engine': 'pybullet', 'api_version': p.getAPIVersion(), 'dt': dt,
            'physical_dt': dt, 'video_dt': 1 / fps / substeps, 'time_compression': time_compression, 'steps': step,
            'physical_duration_seconds': (count - 1) / fps * time_compression, 'solver_iterations': 80,
            'hydrostatics': hydro, 'force_fields':fields,'limitations': ['precut convex fragment collisions', 'upright heave excludes fluid flow and free attitude']+ (forcefields.LIMITATIONS if fields else [])}
    finally:
        p.disconnect(client)
