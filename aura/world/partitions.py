"""Exact convex components and deterministic horizontal pre-cuts of source meshes."""
from collections import Counter
import numpy as np
from scipy.spatial import ConvexHull
from ..core import require


def volume_centroid(vertices):
    """Uniform-density convex volume and centroid from an interior tetrahedral fan."""
    points = np.asarray(vertices, float)
    hull = ConvexHull(points); origin = points[hull.vertices].mean(axis=0)
    triangles = points[hull.simplices]
    weights = np.abs(np.einsum('ij,ij->i', triangles[:, 0]-origin,
        np.cross(triangles[:, 1]-origin, triangles[:, 2]-origin))) / 6
    return float(weights.sum()), np.average((triangles.sum(axis=1)+origin)/4, axis=0, weights=weights)


def partition_cells(vertices, indices, planes):
    """Successive declared planes in the original local frame, without gaps."""
    points = np.asarray(vertices)
    # Match the convex solid used by the rigid-body solver, including source
    # meshes whose rounded coplanar surface triangulation has tiny deviations.
    cells = [(points, ConvexHull(points).simplices.flatten().tolist())]
    for plane in planes:
        normal = np.asarray(plane['normal'])
        extent = points @ normal
        cuts = [float(extent.min()+f*np.ptp(extent)) for f in plane['fractions']]
        following = []
        for v, ix in cells:
            limits = v @ normal
            crossing = [cut for cut in cuts if limits.min()+1e-8 < cut < limits.max()-1e-8]
            following.extend(split(v, ix, crossing, normal, precision=14))
        cells = following
    require(2 <= len(cells) <= 32, 'Secondary partition budget exceeded')
    return cells


def component(source, triangle_ids):
    triangles = np.asarray(source['indices']).reshape(-1, 3)
    require(triangle_ids and len(triangle_ids) == len(set(triangle_ids)) and
            all(type(i) is int and 0 <= i < len(triangles) for i in triangle_ids),
            'Invalid source triangle selection')
    vertices, inverse = np.unique(np.asarray(source['vertices'])[triangles[triangle_ids]].reshape(-1, 3),
                                  axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    edges = Counter(tuple(sorted((int(a), int(b)))) for f in faces
                    for a, b in zip(f, np.roll(f, -1)))
    require(all(n == 2 for n in edges.values()), 'Selected source component is not closed')
    hull = ConvexHull(vertices)
    area = sum(np.linalg.norm(np.cross(vertices[b]-vertices[a], vertices[c]-vertices[a]))/2
               for a, b, c in faces)
    require(abs(hull.area-area) < max(.001, hull.area*.001),
            'Selected source component must be convex without overlapping surfaces')
    return vertices, faces.flatten().tolist(), float(hull.volume)


def split(vertices, indices, cuts, normal=None, *, precision=10):
    # Convex intersections are reconstructed only at the declared horizontal planes.
    # The input surface and all uncut positions remain exact.
    basis = None
    if normal is not None:
        normal=np.asarray(normal,float)
        require(normal.shape==(3,) and np.isfinite(normal).all() and abs(np.linalg.norm(normal)-1)<1e-6,
                'Cut normal must be a finite unit vector')
        tangent=np.cross(normal,[1,0,0] if abs(normal[0])<.9 else [0,1,0]);tangent/=np.linalg.norm(tangent)
        basis=np.column_stack([tangent,np.cross(normal,tangent),normal])
        vertices=np.asarray(vertices)@basis
    remaining, faces = np.asarray(vertices), np.asarray(indices).reshape(-1, 3).tolist()
    result = []
    for z in cuts:
        below, bi = clip(remaining, faces, z, above=False, precision=precision)
        remaining, ri = clip(remaining, faces, z, above=True, precision=precision)
        require(len(below) >= 4 and len(remaining) >= 4, 'Cut must cross a source component')
        result.append((below, bi)); faces = np.asarray(ri).reshape(-1, 3).tolist()
    result.append((remaining, [i for f in faces for i in f]))
    return [(p@basis.T,i) for p,i in result] if basis is not None else result


def clip(vertices, faces, height, *, above, precision=10):
    polygons, cuts = [], []
    for face in faces:
        polygon = [np.asarray(vertices[i], float) for i in face]; clipped = []
        for a, b in zip(polygon, polygon[1:]+polygon[:1]):
            da, db = a[2]-height, b[2]-height
            ina, inb = (da >= -1e-9, db >= -1e-9) if above else (da <= 1e-9, db <= 1e-9)
            if ina: clipped.append(a)
            if ina != inb:
                point = a+da/(da-db)*(b-a); clipped.append(point); cuts.append(point)
        if len(clipped) >= 3: polygons.append(clipped)
    if cuts:
        unique = np.unique(np.round(cuts, precision), axis=0)
        if len(unique) >= 3:
            centre = unique.mean(0)
            order = np.argsort(np.arctan2(unique[:,1]-centre[1], unique[:,0]-centre[0]))
            polygons.append(list(unique[order]))
    points, indices = [], []
    for polygon in polygons:
        start = len(points); points.extend(p.tolist() for p in polygon)
        for i in range(1, len(polygon)-1):
            if np.linalg.norm(np.cross(polygon[i]-polygon[0], polygon[i+1]-polygon[0])) > 1e-10:
                indices.extend([start, start+i, start+i+1])
    return np.asarray(points), indices


def closed_volume(source, triangle_ids=None):
    """Volume of disconnected closed convex source cells; no bounding-volume substitute."""
    triangles=np.asarray(source['indices']).reshape(-1,3)
    chosen=list(range(len(triangles))) if triangle_ids is None else list(triangle_ids)
    if not chosen:return 0.
    vertices=np.asarray(source['vertices'])
    parents=list(range(len(chosen))); owners={}
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    for n,index in enumerate(chosen):
        for vertex in triangles[index]:
            point=tuple(vertices[vertex])
            if point in owners:parents[root(n)]=root(owners[point])
            else:owners[point]=n
    groups={}
    for n,index in enumerate(chosen):groups.setdefault(root(n),[]).append(index)
    return sum(component(source,ids)[2] for ids in groups.values())
