"""Local preview streams the same deterministic actor compiler used by offline proxies."""
from collections import OrderedDict
import math
import re
import threading

from ...core import artifact, require
from ...proxy.npcs import compile_npcs
from ...scene import load


class LiveNPCs:
    def __init__(self, build):
        self.build=build;self.version=None;self.scene=None;self.clients=OrderedDict();self.lock=threading.Lock()

    def context(self):
        state=self.build.store.snapshot()
        require(state['stage']=='READY' and state.get('accepted'),'NPC preview needs a READY scene')
        return (state['accepted'], (state['accepted'], (state.get('visual_preview') or {}).get('version')),
                self.build.revision(state['accepted'])/'scene')

    def chunk(self, client, start):
        require(re.fullmatch(r'[A-Za-z0-9_-]{1,64}',client or '') is not None,'Invalid NPC session')
        require(math.isfinite(start) and start>=0 and start%2==0,'NPC chunks start at even whole seconds')
        with self.lock:
            revision,version,root=self.context()
            if version!=self.version:
                self.scene=load(root,with_module=False)
                require(self.scene.npcs,'This scene has no persistent NPC asset')
                self.world_binding=artifact(root/'world.json')['sha256']
                self.clients.clear();self.version=version
            previous=self.clients.get(client)
            if previous and previous['start_time_s']==start:return previous['response']
            if start==0:snapshot=None
            else:
                require(previous and abs(previous['end_snapshot']['tick']/120-start)<1e-8,'NPC stream must continue its recorded state; reset or request the next chunk')
                snapshot=previous['end_snapshot']
            request={'gt_start':start==0,'npc_start':{'policy':'gt' if start==0 else 'continue'}}
            result=compile_npcs(self.scene.world,self.scene.npcs,request,frames=49,fps=24,
                                seed=int(self.scene.npcs.get('seed',7)),snapshot=snapshot,world_binding=self.world_binding)
            frames=[{eid:track['poses'][i] for eid,track in result['entity_tracks'].items()} for i in range(49)]
            response={'revision':revision,'start_time_s':start,'fps':24,'frames':frames,'seed':int(self.scene.npcs.get('seed',7)),
                      'states':{name:row['frames'] for name,row in result['scene_subjects'].items()},
                      'binding':result['npc_simulation']['initial_snapshot']['binding'],
                      'scope':'Live deterministic simulation; not an independent visual acceptance of every future state.'}
            self.clients[client]={'start_time_s':start,'end_snapshot':result['npc_simulation']['end_snapshot'],'response':response}
            self.clients.move_to_end(client)
            while len(self.clients)>32:self.clients.popitem(last=False)
            return response


class SceneNPCs(LiveNPCs):
    """Read an explicitly published scene package; never edits build or production state."""
    def __init__(self, root, *, expected=None, revision=None):
        from pathlib import Path
        super().__init__(None)
        self.root = Path(root).resolve()
        self.revision = revision or self.root.name
        if expected:
            from ...core.provenance import scene_digest
            require(scene_digest(self.root) == expected, 'Published scene changed; publish its new preview before streaming')
        self.binding = artifact(self.root / 'world.json')['sha256']

    def context(self):
        return self.revision, (self.revision, self.binding), self.root
