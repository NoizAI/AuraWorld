"""Generate kinematic gait from distance travelled along a controlled root path.

Stance anchors stay fixed in world space. Foot swing, arm counter-swing and
weight transfer follow travelled distance through starts and stops.
"""
import math
import numpy as np

from ...core import require


def smooth(value):
    value=float(np.clip(value,0,1))
    return value*value*(3-2*value)


class NaturalGait:
    def __init__(self,person,terrain,duration):
        self.person,self.terrain,self.height=person,np.asarray(terrain),person['height']
        self.gait=person['gait'];g=self.gait
        self.posture_profile=g.get('posture_profile')
        require(self.posture_profile in (None,'support-fit-v1'),'Unknown natural gait posture profile')
        self.stance_knee_flexion_deg=float(g.get('stance_knee_flexion_deg',20))
        require(math.isfinite(self.stance_knee_flexion_deg) and 5<=self.stance_knee_flexion_deg<=45,
                'Invalid stance knee flexion')
        self.start=float(g.get('start',.25));self.end=float(g.get('end',duration-.6))
        self.anticipation=float(g.get('anticipation',min(.2,self.start)));self.settle=float(g.get('settle',.5))
        self.stride=float(g['cycle_stride_m']);self.lift=float(g.get('lift',self.height*.035))
        self.duty=float(g.get('stance_fraction',.6))
        values=[self.start,self.end,self.anticipation,self.settle,self.stride,self.lift,self.duty]
        require(np.isfinite(values).all()and 0<=self.start<self.end<=duration and 0<=self.anticipation<=self.start
            and 0<=self.settle<=duration-self.end+1e-8 and 0<self.stride<=4*self.height
            and 0<=self.lift<=self.height*.3 and .5<self.duty<.8,'Invalid natural gait interval or dimensions')
        self.controls=person['controls']
        times=sorted({self.start,self.end,*[c['time']for c in self.controls if self.start<c['time']<self.end]})
        self.points=np.asarray([self.root(t)[0]for t in times]);self.times=np.asarray(times)
        self.yaws=np.asarray([self.root(t)[1]for t in times])
        self.distances=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.points[:,:2],axis=0),axis=1))]
        self.length=float(self.distances[-1]);self.anchors={}
        for c in self.controls:
            if c['time'] < self.start or c['time'] > self.end:
                boundary=self.start if c['time'] < self.start else self.end
                p,yaw=self.root(c['time']);q,end_yaw=self.root(boundary)
                require(np.allclose(p,q,atol=1e-8,rtol=0) and abs(yaw-end_yaw)<1e-8,
                        'Natural gait root must hold outside its active interval')
        require(self.settle>0 or self.length<1e-7,
                'Moving natural gait requires a settling interval')
        for key,default in [('weight_shift_m',self.height*.008),('body_bob_m',self.height*.004),('arm_swing_m',self.height*.06)]:
            value=float(g.get(key,default))
            require(math.isfinite(value) and 0<=value<=self.height*.3,'Invalid natural gait body amplitude')

    def root(self,t):
        a,b=next(((a,b)for a,b in zip(self.controls,self.controls[1:])if a['time']<=t<=b['time']),
                 (self.controls[-2],self.controls[-1]))
        u=float(np.clip((t-a['time'])/(b['time']-a['time']),0,1))
        position=np.asarray(a.get('position',self.person['position']))*(1-u)+np.asarray(b.get('position',self.person['position']))*u
        return position,float(a.get('yaw',0))*(1-u)+float(b.get('yaw',0))*u

    def ground(self,point):
        require(len(self.terrain)>0,'Natural gait needs actual source support triangles')
        a=self.terrain[:,0];b=self.terrain[:,1]-a;c=self.terrain[:,2]-a
        determinant=b[:,0]*c[:,1]-b[:,1]*c[:,0];valid=np.abs(determinant)>1e-12
        delta=point[:2]-a[:,:2];div=np.where(valid,determinant,1)
        u=(delta[:,0]*c[:,1]-delta[:,1]*c[:,0])/div;v=(b[:,0]*delta[:,1]-b[:,1]*delta[:,0])/div
        hits=(a[:,2]+u*b[:,2]+v*c[:,2])[valid&(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)]
        require(len(hits)>0,'Natural foot anchor has no actual source support surface')
        result=np.asarray(point,dtype=float).copy();result[2]=hits[np.argmin(np.abs(hits-point[2]))]
        return result

    def anchor(self,distance,sign):
        key=(float(distance),sign)
        if key not in self.anchors:
            distance=float(np.clip(distance,0,self.length))
            i=min(len(self.distances)-2,max(0,np.searchsorted(self.distances,distance,side='right')-1))
            u=(distance-self.distances[i])/max(1e-12,self.distances[i+1]-self.distances[i])
            point=self.points[i]*(1-u)+self.points[i+1]*u;yaw=math.radians(self.yaws[i]*(1-u)+self.yaws[i+1]*u)
            lateral=np.array([math.cos(yaw),math.sin(yaw),0.])
            self.anchors[key]=self.ground(point+lateral*self.height*.09*sign)
        return self.anchors[key].copy()

    def walking(self,distance):
        result={};phase=distance/self.stride+self.duty-.5
        for side,sign,offset in [('left',-1,0.),('right',1,.5)]:
            local=phase+offset;cycle=math.floor(local);fraction=local-cycle
            # Place each landing halfway through its upcoming stance. The initial
            # stance starts with both feet at home, without a preparatory slide.
            def landing(c):
                return 0. if c <= 0 else (c+.5-self.duty/2-offset)*self.stride
            a=self.anchor(landing(cycle),sign)
            b=self.anchor(landing(cycle+1),sign)
            support=fraction<=self.duty
            u=0. if support else(fraction-self.duty)/(1-self.duty)
            target=a*(1-smooth(u))+b*smooth(u)
            if not support:target[2]+=self.lift*math.sin(math.pi*u)**2
            result[side]={'target':target,'support':support}
        return result,phase

    def frame(self,t):
        home={side:self.anchor(0,sign)for side,sign in(('left',-1),('right',1))}
        if self.length<1e-7 or t<self.start-self.anticipation:
            return {'feet':{side:{'target':p,'support':True}for side,p in home.items()},'body_offset':[0,0,0],'arm_swing_m':0.}
        if t<self.start:
            feet,phase=self.walking(0);envelope=smooth((t-self.start+self.anticipation)/max(self.anticipation,1e-12))
            for side in feet:
                feet[side]['target']=home[side]*(1-envelope)+feet[side]['target']*envelope
                feet[side]['support']=bool(np.linalg.norm(feet[side]['target']-home[side])<1e-9)
        elif t<=self.end or not self.settle:
            d=float(np.interp(min(t,self.end),self.times,self.distances));feet,phase=self.walking(d);envelope=1. if self.anticipation else smooth(d/(self.stride*.15))
        else:
            feet,phase=self.walking(self.length);u=float(np.clip((t-self.end)/self.settle,0,1));envelope=1-smooth(u)
            order=sorted(feet,key=lambda side:feet[side]['support'])
            for index,side in enumerate(order):
                initial=feet[side];target=self.anchor(self.length,-1 if side=='left'else 1)
                local=float(np.clip(u*2-index,0,1));s=smooth(local)
                posed=initial['target']*(1-s)+target*s
                if initial['support']and np.linalg.norm(target-initial['target'])>1e-7:
                    posed[2]+=self.lift*math.sin(math.pi*local)**2
                feet[side]={'target':posed,'support':bool(local>=1 or(local==0 and initial['support'])or np.linalg.norm(target-initial['target'])<1e-9)}
        yaw=math.radians(self.root(t)[1]);lateral=np.array([math.cos(yaw),math.sin(yaw),0])
        shift=float(self.gait.get('weight_shift_m',self.height*.008))*-math.sin(2*math.pi*phase)*envelope
        bob=float(self.gait.get('body_bob_m',self.height*.004))*(math.cos(4*math.pi*phase)-1)*envelope
        offset=lateral*shift+[0,0,bob]
        arm_phase=phase+.5-self.duty/2 if self.posture_profile=='support-fit-v1' else phase
        swing=float(self.gait.get('arm_swing_m',self.height*.06))*math.sin(2*math.pi*arm_phase)*envelope
        return {'feet':feet,'body_offset':offset,'arm_swing_m':swing}
