"""Data-only rotational compliance: a force pulse, gravity, stiffness and damping.

The original pose is a gravity-balanced equilibrium. No target angle, animation
curve, clamping or prescribed final pose is accepted by this model.
"""
import math

import numpy as np

from ..core import require


FIELDS={'mass_kg','inertia_kg_m2','center_of_mass_relative_m','stiffness_Nm_per_rad',
        'damping_Nm_s_per_rad','gravity_m_s2','force_world_N','force_point_relative_m',
        'force_interval_s','integration_hz'}


def validate(spec):
    require(isinstance(spec,dict) and set(spec)==FIELDS,'Invalid rotational response fields')
    for name,lo,hi in [('mass_kg',1e-6,1e5),('inertia_kg_m2',1e-10,1e8),
                       ('stiffness_Nm_per_rad',1e-9,1e8),('damping_Nm_s_per_rad',0,1e8),
                       ('gravity_m_s2',0,20)]:
        value=spec[name]
        require(isinstance(value,(int,float)) and not isinstance(value,bool) and
                math.isfinite(value) and lo<=value<=hi,'Invalid response parameter: '+name)
    for name in ('center_of_mass_relative_m','force_world_N','force_point_relative_m'):
        value=np.asarray(spec[name],float)
        require(value.shape==(3,) and np.isfinite(value).all() and
                np.linalg.norm(value)<=(1e8 if name=='force_world_N' else 100),
                'Invalid response vector: '+name)
    clock=spec['force_interval_s']
    require(isinstance(clock,list) and len(clock)==2 and all(isinstance(x,(int,float)) and
            not isinstance(x,bool) and math.isfinite(x) for x in clock) and 0<=clock[0]<clock[1]<=600,
            'Invalid response force interval')
    require(type(spec['integration_hz']) is int and 240<=spec['integration_hz']<=3840,
            'Response integration_hz must be 240..3840')


def solve(spec,axis,*,frames,fps):
    """Integrate the physical model from rest and check resolution convergence."""
    validate(spec)
    axis=np.asarray(axis,float)
    require(axis.shape==(3,) and np.isfinite(axis).all() and abs(np.linalg.norm(axis)-1)<1e-6,
            'Response axis must be normalized')
    require(type(frames) is int and 2<=frames<=18000 and isinstance(fps,(int,float)) and
            not isinstance(fps,bool) and math.isfinite(fps) and fps>0 and
            spec['integration_hz']%fps==0,'Response sampling must divide its integration clock')
    require(spec['force_interval_s'][1]<frames/fps,'Response needs samples after force removal')
    mass,inertia=spec['mass_kg'],spec['inertia_kg_m2']
    stiffness,damping=spec['stiffness_Nm_per_rad'],spec['damping_Nm_s_per_rad']
    com=np.asarray(spec['center_of_mass_relative_m'],float)
    gravity=np.array([0.,0.,-spec['gravity_m_s2']])*mass

    def components(vector):
        parallel=axis*np.dot(axis,vector)
        return vector-parallel,np.cross(axis,vector),parallel

    def torque_coefficients(point,force):
        return [float(np.dot(axis,np.cross(v,force))) for v in components(point)]

    ga,gb,_=torque_coefficients(com,gravity)
    fa,fb,fc=torque_coefficients(np.asarray(spec['force_point_relative_m']),np.asarray(spec['force_world_N']))
    on,off=spec['force_interval_s']

    def acceleration(time,angle,speed):
        cs,sn=math.cos(angle),math.sin(angle)
        torque=ga*(cs-1)+gb*sn-stiffness*angle-damping*speed
        if on<=time<off:torque+=fa*cs+fb*sn+fc
        return torque/inertia

    def integrate(hz):
        angle=speed=0.;rows=[(angle,speed)];steps=int(hz/fps);h=1/hz
        for frame in range(1,frames):
            for sub in range(steps):
                t=((frame-1)*steps+sub)*h
                a1=speed;b1=acceleration(t,angle,speed)
                a2=speed+h*b1/2;b2=acceleration(t+h/2,angle+h*a1/2,a2)
                a3=speed+h*b2/2;b3=acceleration(t+h/2,angle+h*a2/2,a3)
                a4=speed+h*b3;b4=acceleration(t+h,angle+h*a3,a4)
                angle+=h*(a1+2*a2+2*a3+a4)/6
                speed+=h*(b1+2*b2+2*b3+b4)/6
                require(math.isfinite(angle) and math.isfinite(speed) and abs(angle)<100 and abs(speed)<1e5,
                        'Rotational response diverged; revise physical parameters or integration resolution')
            rows.append((angle,speed))
        return np.asarray(rows)

    values=integrate(spec['integration_hz']);fine=integrate(spec['integration_hz']*2)
    convergence=np.max(np.abs(values-fine),axis=0)
    require(convergence[0]<=1e-3 and convergence[1]<=1e-2,
            'Rotational response has not converged; revise integration resolution')
    perpendicular,cross,parallel=components(com)
    angle,speed=values.T
    z=perpendicular[2]*np.cos(angle)+cross[2]*np.sin(angle)+parallel[2]
    energy=.5*inertia*speed**2+.5*stiffness*angle**2+mass*spec['gravity_m_s2']*(z-com[2])+ga*angle
    after=np.arange(frames)/fps>off
    require(np.count_nonzero(after)>=2,'Response needs at least two sampled states after force removal')
    increase=float(np.diff(energy[after]).max(initial=0))
    require(increase<=max(1e-8,float(np.abs(energy).max())*1e-5),
            'Unforced rotational response gains energy')
    return {'angles_rad':angle.tolist(),'angular_velocity_rad_s':speed.tolist(),
            'energy_J':energy.tolist(),'integration_hz':spec['integration_hz'],
            'convergence_angle_rad':float(convergence[0]),'convergence_speed_rad_s':float(convergence[1]),
            'unforced_energy_max_increase_J':increase,'initial_state':[0.,0.],
            'force_interval_s':list(spec['force_interval_s'])}
