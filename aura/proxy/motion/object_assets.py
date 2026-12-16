"""Frozen reference-derived object meshes, posed by actual body/control tracks."""
from copy import deepcopy
import re
import numpy as np

from ...core import digest,require,sealed
from ...world.geometry import rotate

SCHEMA='worldharness-object-asset-v1'


def _array(value, message):
    """Reject malformed/non-numeric JSON before NumPy coercion or broadcasting."""
    def numeric(item):
        return all(numeric(v) for v in item) if isinstance(item,list) else type(item) in (int,float)
    require(isinstance(value,list) and numeric(value),message)
    try:
        return np.asarray(value,float)
    except (ValueError,TypeError,OverflowError):
        require(False,message)


def validate_triangles(mesh):
    """Check local mesh coordinates before passing triangles to native renderers."""
    v = _array(mesh.get('vertices'), 'Invalid object vertices')
    indices = mesh.get('indices')
    require(v.ndim == 2 and v.shape[1] == 3 and len(v) >= 3 and np.isfinite(v).all()
            and np.abs(v).max() <= 100, 'Invalid object vertices')
    require(isinstance(indices, list) and len(indices) >= 3 and len(indices) % 3 == 0
            and all(type(i) is int and 0 <= i < len(v) for i in indices), 'Invalid object indices')
    require(len(v) <= 30000 and len(indices) <= 180000, 'Object geometry budget exceeded')
    a, b, c = v[np.asarray(indices).reshape(-1, 3)].transpose(1, 0, 2)
    require((np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-13).all(), 'Degenerate object triangles')


def validate(asset):
    require(isinstance(asset,dict)and asset.get('schema')==SCHEMA and asset.get('units')=='m','Object asset schema/units mismatch')
    if 'sha256' in asset:sealed(asset)
    require(asset.get('collision_geometry','root_mesh') in ('root_mesh','component_meshes'),
            'Object collision geometry must select root_mesh or component_meshes')
    meshes=asset.get('meshes');require(isinstance(meshes,list)and 1<=len(meshes)<=64,'Object mesh budget exceeded')
    reference=asset.get('reference',{})
    require(isinstance(reference,dict)and isinstance(reference.get('sha256'),str)and re.fullmatch('[0-9a-f]{64}',reference.get('sha256','')),'Object asset needs a fixed reference binding')
    names=set();total=0
    for mesh in meshes:
        require(isinstance(mesh,dict),'Invalid object mesh')
        name=mesh.get('id');require(isinstance(name,str)and re.fullmatch('[A-Za-z0-9_-]{1,80}',name)and name not in names,'Invalid object component id')
        names.add(name)
        validate_triangles(mesh)
        total += len(mesh['vertices'])
        color=_array(mesh.get('rgba'),'Invalid object color')
        require(color.shape==(4,)and np.isfinite(color).all()and((color>=0)&(color<=1)).all()and color[3]>0,'Invalid object color')
        offset=_array(mesh.get('offset',[0,0,0]),'Invalid object offset');q=_array(mesh.get('quaternion',[0,0,0,1]),'Invalid object quaternion')
        require(offset.shape==(3,)and np.isfinite(offset).all()and np.abs(offset).max()<=100,'Invalid object offset')
        require(q.shape==(4,)and np.isfinite(q).all()and abs(np.linalg.norm(q)-1)<1e-6,'Object quaternion must be normalized')
    require(total<=30000 and sum(len(m['indices'])for m in meshes)<=180000,'Object geometry budget exceeded')
    return meshes


def local_geometry(asset,scale=1.):
    meshes=validate(asset)
    require(type(scale)in(int,float)and np.isfinite(scale)and .001<=scale<=1000,'Invalid object scale')
    result=[]
    for mesh in meshes:
        vertices=(rotate(mesh.get('quaternion',[0,0,0,1]),mesh['vertices'])+mesh.get('offset',[0,0,0]))*scale
        result.append({**deepcopy(mesh),'vertices':vertices.tolist(),'offset':[0,0,0],'quaternion':[0,0,0,1]})
    return result


def bounds(asset,scale=1.):
    vertices=np.concatenate([np.asarray(m['vertices'])for m in local_geometry(asset,scale)])
    return {'min':vertices.min(0).tolist(),'max':vertices.max(0).tolist(),'extent':np.ptp(vertices,axis=0).tolist()}


def expand(asset,root_id,poses,*,scale=1.,group=None,identity=None):
    """One body-local frame for every component, including rotating details.

    The first component carries the root id. Collision surfaces follow the asset's
    explicit geometry policy; absent a declaration, only the root collides.
    Solver material and body dynamics remain separate inputs.
    """
    meshes=local_geometry(asset,scale)
    require(isinstance(poses,list)and poses,'Object asset requires actual root poses')
    require(isinstance(root_id,str) and bool(root_id),'Invalid object root id')
    require(group is None or isinstance(group,str),'Invalid object group')
    for pose in poses:
        require(isinstance(pose,dict),'Invalid object pose')
        p=_array(pose.get('position'),'Invalid object position');q=_array(pose.get('quaternion'),'Invalid object quaternion')
        require(p.shape==(3,)and q.shape==(4,)and np.isfinite(p).all()and np.isfinite(q).all()and abs(np.linalg.norm(q)-1)<1e-6,'Invalid object pose')
    additions=[];tracks={}
    for index,mesh in enumerate(meshes):
        name=root_id if index==0 else root_id+':'+mesh['id']
        require(name not in tracks,'Object component id collision')
        entity={'id':name,'vertices':mesh['vertices'],'indices':list(mesh['indices']),'rgba':list(mesh['rgba']),
            'position':list(poses[0]['position']),'quaternion':list(poses[0]['quaternion']),
            'scope':'declared_completion','motion':'fixed',
            'collision':index==0 or asset.get('collision_geometry')=='component_meshes','parent':group or root_id,
            'motion_subject':root_id,'object_part':mesh['id'],'object_asset_sha256':digest(asset),
            'subject_identity':deepcopy(identity),'reference_binding':deepcopy(asset['reference'])}
        additions.append(entity);tracks[name]=deepcopy(poses)
    return additions,tracks
