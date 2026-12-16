"""Compute drag and buoyancy in SI units.

Drag uses projected area and relative wind or current. Buoyancy acts at the
centroid of the submerged cap of an oriented ellipsoid in uniform water.
"""
import math
import numpy as np

from ...core import require
from ...world.geometry import rotate


def bounded_number(value, low, high, name):
    require(type(value)in(int,float)and math.isfinite(value)and low<=value<=high,'Invalid '+name)
    return float(value)


def _vec(value,name):
    v=np.asarray(value,float)
    require(v.shape==(3,)and np.isfinite(v).all(),'Invalid '+name)
    return v


def validate(body, source_ids):
    if 'aerodynamics' in body:
        f=body['aerodynamics']
        require(isinstance(f,dict)and set(f)<={'air_density_kg_m3','wind_m_s','area_m2','drag_coefficient',
            'local_normal','local_force_centre_m','angular_drag_kg_m2_s'},'Unknown aerodynamic fields')
        bounded_number(f.get('air_density_kg_m3',1.225),.01,100,'air density')
        bounded_number(f.get('area_m2'),1e-9,1e4,'drag area')
        bounded_number(f.get('drag_coefficient',1),0,10,'drag coefficient')
        _vec(f.get('wind_m_s',[0,0,0]),'wind')
        if 'local_normal'in f:
            normal=_vec(f['local_normal'],'surface normal')
            require(abs(np.linalg.norm(normal)-1)<1e-6,'Aerodynamic normal must be unit length')
        offset=_vec(f.get('local_force_centre_m',[0,0,0]),'force centre')
        require(np.linalg.norm(offset)<=max(body['size']),'Force centre outside body envelope')
        bounded_number(f.get('angular_drag_kg_m2_s',0),0,1e4,'angular drag')
    if 'fluid'in body:
        require('buoyancy'not in body and 'fracture'not in body,'Free fluid response cannot combine with heave constraint or fracture')
        f=body['fluid']
        require(isinstance(f,dict)and set(f)<={'density_kg_m3','level_m','bounds','half_extents_m','current_m_s',
            'linear_drag_kg_s','angular_drag_kg_m2_s','surface_entities'},'Unknown fluid fields')
        bounded_number(f.get('density_kg_m3',1000),1,20000,'fluid density')
        bounded_number(f.get('level_m'),-10000,10000,'fluid level')
        bounds=np.asarray(f.get('bounds'),float)
        require(bounds.shape==(4,)and np.isfinite(bounds).all()and bounds[0]<bounds[2]and bounds[1]<bounds[3],'Invalid fluid XY bounds')
        axes=_vec(f.get('half_extents_m'),'displacement hull axes')
        require((axes>1e-5).all()and(axes<100).all(),'Invalid displacement hull size')
        _vec(f.get('current_m_s',[0,0,0]),'fluid current')
        bounded_number(f.get('linear_drag_kg_s'),0,1e4,'fluid linear drag')
        bounded_number(f.get('angular_drag_kg_m2_s',0),0,1e4,'fluid angular drag')
        surfaces=f.get('surface_entities',[])
        require(isinstance(surfaces,list)and surfaces and set(surfaces)<=source_ids,
                'Fluid must name the actual visible source-water entities excluded from this body contact')


def submerged_ellipsoid(position,quaternion,axes,level):
    """Exact cap volume/centroid for an ellipsoid cut by a horizontal plane.

    Mapping a unit sphere through R*diag(axes) makes world Z a linear functional
    on the sphere. Its cap integral gives volume and first moment directly.
    """
    position,axes=np.asarray(position,float),np.asarray(axes,float)
    rotation=rotate(quaternion,np.eye(3)).T
    covariance=rotation@np.diag(axes*axes)@rotation.T
    radius=math.sqrt(float(covariance[2,2]))
    cut=min(1.,max(-1.,(level-position[2])/radius))
    denominator=cut-cut**3/3+2/3
    volume=math.pi*float(np.prod(axes))*denominator
    if volume<=1e-20:
        return 0.,position.copy(),radius
    mean=-(1-cut*cut)**2/(4*denominator)
    centroid=position+covariance[:,2]/radius*mean
    return volume,centroid,radius


def evaluate(body,position,quaternion,linear,angular,gravity,dt,*,inertia=None):
    """Return force/point/torque terms and measured diagnostics for one solver step."""
    position=np.asarray(position,float);linear=np.asarray(linear,float);angular=np.asarray(angular,float)
    terms=[];diagnostics={};mass=float(body.get('mass',1))
    minimum_inertia=max(1e-15,float(min(inertia))) if inertia is not None else max(1e-15,mass*min(body['size'])**2/60)
    def angular_drag(coefficient):
        return -coefficient*angular/(1+coefficient*dt/minimum_inertia)
    if 'aerodynamics'in body:
        f=body['aerodynamics'];wind=np.asarray(f.get('wind_m_s',[0,0,0]),float)
        relative=wind-linear;speed=float(np.linalg.norm(relative));area=f['area_m2']
        if 'local_normal'in f:
            normal=rotate(quaternion,[f['local_normal']])[0]
            area*=abs(float(np.dot(normal,relative)))/max(speed,1e-12)
        drag=.5*f.get('air_density_kg_m3',1.225)*f.get('drag_coefficient',1)*area*speed
        # Semi-implicit drag cannot reverse relative velocity in a single step.
        force=relative*drag/(1+drag*dt/mass)
        centre=position+rotate(quaternion,[f.get('local_force_centre_m',[0,0,0])])[0]
        damping=f.get('angular_drag_kg_m2_s',0)
        terms.append((force,centre,angular_drag(damping)))
        diagnostics['air']={'relative_speed_m_s':speed,'projected_area_m2':area,'force_n':force.tolist()}
    if 'fluid'in body:
        f=body['fluid'];bounds=f['bounds'];axes=np.asarray(f['half_extents_m'],float)
        rotation=rotate(quaternion,np.eye(3)).T
        extent=np.sqrt(np.sum(rotation*rotation*(axes*axes)[None,:],axis=1))
        # The model supports a body fully inside the declared horizontal region.
        # Partial side entry has no invented fractional-volume approximation.
        inside=(bounds[0]<=position[0]-extent[0]and position[0]+extent[0]<=bounds[2]
            and bounds[1]<=position[1]-extent[1]and position[1]+extent[1]<=bounds[3])
        overlaps=(position[0]+extent[0]>bounds[0]and position[0]-extent[0]<bounds[2]
            and position[1]+extent[1]>bounds[1]and position[1]-extent[1]<bounds[3])
        volume,centre,radius=submerged_ellipsoid(position,quaternion,axes,f['level_m'])
        if not inside:volume=0.
        fraction=volume/(4/3*math.pi*float(np.prod(axes)))
        buoyancy=-float(gravity[2])*f.get('density_kg_m3',1000)*volume
        drag=f['linear_drag_kg_s']*fraction
        relative=np.asarray(f.get('current_m_s',[0,0,0]),float)-linear
        drag_force=relative*drag/(1+drag*dt/mass)
        terms.append((np.array([0.,0.,buoyancy]),centre,np.zeros(3)))
        terms.append((drag_force,position,angular_drag(f.get('angular_drag_kg_m2_s',0)*fraction)))
        diagnostics['fluid']={'fully_inside_horizontal_region':bool(inside),'submerged_volume_m3':volume,
            'horizontal_model_supported':bool(inside or not overlaps or position[2]-extent[2]>=f['level_m']),
            'buoyancy_n':buoyancy,'centre_of_buoyancy':centre.tolist(),'surface_radius_m':radius,
            'level_m':f['level_m'],'drag_force_n':drag_force.tolist()}
    return terms,diagnostics


LIMITATIONS=['Lumped projected-area drag is not an aeroelastic/cloth solver',
    'Uniform bounded free surface/current, not CFD or wave simulation',
    'Displacement hull is an ellipsoid approximation of the reference-derived subject',
    'Free-fluid response requires full horizontal hull containment; partial lateral entry is unsupported']
