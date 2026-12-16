"""Explicit actor intake before geometry construction; no inferred user approval."""
from ...core import Store, now, require, digest, read


def validate_request(value):
    require(isinstance(value,dict) and value.get('mode') in ('ask','none','dynamic'), 'NPC mode must be ask, none or dynamic')
    if value['mode']!='ask':
        require(value.get('actor') and value.get('evidence'), 'NPC choices need actual operator evidence')
    if value['mode']=='dynamic':
        actors = value.get("actors")
        if actors != "discover_existing":
            require(isinstance(actors, list) and actors, "Choose actors or use discover_existing")
            ids = [a.get("id") for a in actors if isinstance(a, dict)]
            require(len(ids) == len(actors) and all(isinstance(i, str) and i.strip() for i in ids)
                    and len(set(ids)) == len(ids), "Each selected actor needs a unique, nonempty id")
    return value


def effective(build):
    """Keep the operator's identity and decision record out of the builder workspace."""
    request = build.store.snapshot().get("npc_request") or build.config.get("npc_request") or {}
    return {k: v for k, v in request.items() if k not in ("actor", "evidence")}


def check_roster(request, actors):
    """Only the subjects selected for background motion may move on their own."""
    moving = {a["id"] for a in actors if a["dynamic"]}
    if request.get("mode") == "none":
        require(not moving, "Keep all background subjects stationary as requested")
    elif request.get("mode") == "dynamic":
        require(moving, "The requested background motion requires dynamic actors in npcs.json")
        selected = request["actors"]
        if isinstance(selected, list):
            require(moving == {a["id"] for a in selected}, "Moving subjects differ from the selected actors")


def configure(build, request):
    validate_request(request)
    require(request['mode']!='ask','Supply a resolved NPC choice')
    with build.store.transaction() as state:
        require(state['stage']=='NPC_SETUP','NPC setup is only editable before construction')
        state['npc_request']=request
        state['stage']='SOURCE'
        state['waiting']=None
        Store.event(state,'NPC_CONFIGURED',at=now(),request=request)
    return build.status()


def candidates(scene_id=None, seed=None):
    """Show confirmed roles only. A new photo has no inventory until reconstruction."""
    from pathlib import Path
    from ...core.paths import scenes_root
    seen = []
    sources = []
    if (seed or {}).get('accepted'):
        sources.append(Path(seed['root']) / 'revisions' / seed['accepted'] / 'scene')
    package = scenes_root() / str(scene_id) if scene_id else None
    if package is not None and package.is_dir():
        sources.append(package)
    for root in sources:
        semantics = root / 'semantics.json'
        inventory = read(semantics).get('inventory', []) if semantics.is_file() else []
        asset = root / 'npcs.json'
        dynamic = set()
        if asset.is_file():
            dynamic = {a.get('id') for a in read(asset).get('actors', []) if a.get('dynamic')}
        for row in inventory:
            entry = {'id': row.get('id'), 'label': row.get('label'), 'count': row.get('count', 1),
                     'dynamic': row.get('id') in dynamic}
            if entry['id'] and entry['id'] not in {e['id'] for e in seen}:
                seen.append(entry)
        if seen:
            break
    return seen


def questions(build=None, *, scene_id=None, seed=None):
    """What the user is asked before construction, with the roles this source already has."""
    if build is not None:
        config = build.config
        scene_id, seed = config.get('scene_id'), config.get('seed') or seed
    found = candidates(scene_id, seed)
    first = 'Should any background subjects move on their own?'
    if found:
        known = ', '.join(f"{e['id']} ×{e['count']}" + (' (already dynamic)' if e['dynamic'] else '')
                          for e in found)
        first += f" This source has: {known}."
    return [first,
            'Choose mode=none to keep the background still, or mode=dynamic to specify moving subjects.',
            'For selected subjects, describe where and how they should move.']


def environment_check(build, current, asset):
    """An explicitly scoped actor upgrade cannot replace unrelated scene geometry."""
    scope=build.store.snapshot().get('npc_only_scope')
    if not scope:return None
    from pathlib import Path
    seed=build.config.get('seed');require(seed and seed.get('accepted'),'NPC-only upgrade needs an accepted baseline')
    base=Path(seed['root'])/'revisions'/seed['accepted']/'scene'
    before=read(base/'world.json');spec=read(base/'scene.json')
    old_asset=read(base/spec['npcs']) if spec.get('npcs') else None
    graph=read(base/spec['exploration']) if spec.get('exploration') else {}
    old_owned={eid for a in (old_asset or {}).get('actors',graph.get('motion_targets',[])) for eid in a['entities']}
    if isinstance(scope,dict) and 'existing_actor_entities' in scope:
        members=scope['existing_actor_entities']
        require(isinstance(members,list) and members and all(isinstance(eid,str) and eid for eid in members),
                'NPC-only existing_actor_entities must be a nonempty list of entity IDs')
        require(len(set(members))==len(members),'NPC-only existing_actor_entities contains duplicate IDs')
        require(set(members)<={e['id'] for e in before['entities']},
                'NPC-only existing_actor_entities must exist in the accepted baseline')
        old_owned.update(members)
    new_owned={eid for a in asset['actors'] for eid in a['entities']}
    keys=('id','vertices','indices','position','quaternion','rgba','collision','motion','parent','scope')
    original={e['id']:digest({k:e.get(k) for k in keys}) for e in before['entities'] if e['id'] not in old_owned}
    actual={e['id']:digest({k:e.get(k) for k in keys}) for e in current['entities'] if e['id'] not in new_owned}
    missing=sorted(original.keys()-actual.keys());added=sorted(actual.keys()-original.keys())
    changed=sorted(k for k in original.keys()&actual.keys() if original[k]!=actual[k])
    return {'status':'FAIL' if missing or added or changed else 'PASS','baseline':str(base),'unchanged':len(original)-len(missing)-len(changed),
            'missing':missing,'added':added,'changed':changed,'scope':scope}
