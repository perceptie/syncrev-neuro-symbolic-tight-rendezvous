"""Blender 5.2 studio illustration. Run blender -b -t 6 -P figures/scene.py.
No external assets. Screen-space anchors let the editable route overlay follow the scene.
"""
from pathlib import Path
from mathutils import Vector, Euler
from bpy_extras.object_utils import world_to_camera_view
import bpy as b
import math, json, sys

b.ops.wm.read_factory_settings(use_empty=True)
sc=b.context.scene
out=Path(__file__).resolve().parent
draft='draft' in sys.argv
sc.render.engine='CYCLES'
sc.cycles.samples=8 if draft else 40
sc.cycles.max_bounces=5
sc.cycles.use_denoising=True
sc.cycles.seed=22
sc.render.resolution_x,sc.render.resolution_y=2350,1600
sc.render.resolution_percentage=35 if draft else 100
sc.render.image_settings.file_format='PNG'
sc.render.film_transparent=True
sc.view_settings.view_transform='AgX'
sc.view_settings.look='AgX - Medium High Contrast'
sc.world=b.data.worlds.new('Studio')
sc.world.color=(.59,.66,.75)
def paint(name,hx,metallic=0,roughness=.34):
    m=b.data.materials.new(name)
    if not m.node_tree:
        m.use_nodes=True
    p=m.node_tree.nodes.get('Principled BSDF')
    srgb=[int(hx[i:i+2],16)/255 for i in (0,2,4)]
    p.inputs['Base Color'].default_value=tuple(v**2.1 for v in srgb)+(1.,)
    p.inputs['Metallic'].default_value=metallic
    p.inputs['Roughness'].default_value=roughness
    return m
rubber=paint('Graphite rubber','0D1626',0,.6)
ink=paint('Graphite alloy','203950',.30)
steel=paint('Bearings','7A94A9',.53)
white=paint('Ceramic shell','F7FBFF')
stone=paint('Cast concrete','BDCCDA',0,.8)
tile=paint('Cool floor','D7E2EF',0,.65)
blue=paint('Clamp','115CCA',.07)
teal=paint('Fork','009B88',.07)
orange=paint('Interruption','F55D13')
amber=paint('Beacon','FFAE23')
slate=paint('Cladding','587590',.23)
def obj(name,pos,dims,m,kind='box',rot=(0,0,0),radius=.05):
    if kind=='box':
        b.ops.mesh.primitive_cube_add(size=1,location=pos)
    else:
        b.ops.mesh.primitive_cylinder_add(vertices=40,radius=.5,depth=1,location=pos)
    q=b.context.object
    q.name=name
    q.dimensions=dims
    b.ops.object.transform_apply(location=False,rotation=False,scale=True)
    q.rotation_euler=rot
    q.data.materials.append(m)
    if radius:
        mod=q.modifiers.new('Rounded edges','BEVEL')
        mod.width=min(radius,min(dims)*.32)
        mod.segments=3
        mod.harden_normals=True
        q.modifiers.new('Normals','WEIGHTED_NORMAL')
    return q
def assembly(x,y,a):
    base=Vector((x,y,0))
    mat=Euler((0,0,a)).to_matrix()
    def part(name,l,w,h,px,py,pz,m,kind='box',pitch=0,bevel=.05):
        p=base+mat@Vector((px,py,pz))
        rot=mat@Euler((math.pi/2 if kind=='axle' else 0,pitch,0)).to_matrix()
        return obj(name,p,(l,w,h),m,kind,rot.to_euler(),bevel)
    return part
obj('Edge',(0,0,-.205),(12.56,8.16,.31),slate,radius=.14)
obj('Lip',(0,0,-.074),(12.5,8.10,.145),stone)
for i in range(10):
    for j in range(6):
        obj('Tile',(-5.625+1.25*i,-3.375+j*1.35,-.019),(1.236,1.336,.051),tile,radius=.006)
def vehicle(x,y,a,c):
    q=assembly(x,y,a)
    q('Bumper',1.70,1.26,.30,0,0,.29,ink,bevel=.12)
    q('Shell',1.64,1.24,.45,0,0,.535,c,bevel=.14)
    q('Deck',1.50,1.12,.14,0,0,.77,white)
    q('Sensor bank',.065,.73,.16,.818,0,.51,rubber)
    for s in [-1,1]:
        q('Lamp',.075,.19,.09,.82,s*.44,.585,white)
        q('Side panel',.57,.03,.14,0,s*.62,.53,white)
        for ax in [-.55,.55]:
            for r,t,w,m in [(.50,.64,.18,rubber),(.31,.739,.045,steel),(.17,.765,.04,ink)]:
                q('Drive',r,r,w,ax,t*s,.265,m,'axle')
    q('Lidar base',.29,.29,.14,-.55,0,.895,ink,'disk')
    q('Lidar',.245,.245,.055,-.55,0,.98,amber,'disk')
    if c==teal:
        for s in [-1,1]:
            q('Mast',.14,.13,1.25,.57,s*.345,1.27,ink)
            q('Rail',.055,.083,1.12,.665,s*.345,1.30,steel)
            q('Fork tine',1.04,.156,.085,1.275,s*.35,.68,ink,pitch=.05)
            q('Upright',.12,.156,.66,.797,s*.35,.975,steel)
        q('Crosshead',.19,.91,.2,.57,0,1.85,teal)
        q('Carriage',.145,1.04,.22,.738,0,1.15,teal)
    else:
        q('Swivel',.68,.68,.17,0,0,.895,ink,'disk')
        q('Shoulder',.53,.53,.26,0,0,1.07,c,'disk')
        pivots=[(0,1.16),(-.30,1.92),(.58,1.68)]
        for (u,v),(r,s) in zip(pivots,pivots[1:]):
            q('Link',math.hypot(u-r,v-s),.31,.285,(u+r)/2,0,(v+s)/2,white,pitch=math.atan2(v-s,r-u))
        for u,v in pivots:
            q('Elbow',.425,.425,.40,u,0,v,c,'axle')
            for sign in (-1,1):q('Bearing',.230,.230,.057,u,.20*sign,v,ink,'axle')
        q('Wrist',.26,.29,.29,.792,0,1.67,ink)
        q('Palm',.16,.70,.27,.95,0,1.67,steel)
        for sign in (-1,1):
            q('Finger',.43,.118,.19,1.20,sign*.30,1.67,ink)
            q('Pad',.112,.20,.19,1.37,sign*.24,1.67,rubber)
def fixture(x,y):
    q=assembly(x,y,0)
    q('Footprint',2.36,1.90,.055,0,0,.04,white)
    q('Table base',1.94,1.50,.15,0,0,.155,ink)
    for s in [-1,1]:
        for t in [-1,1]:
            q('Standoff',.17,.17,.46,.78*s,.55*t,.387,steel)
    q('Bed',2.14,1.74,.125,0,0,.66,slate)
    for d in (-.66,0,.66):
        q('Spacer',1.69,.16,.22,0,d,.77,steel)
    q('Payload',1.58,1.34,.60,0,0,1.15,white)
    q('Cover',1.64,1.4,.12,0,0,1.48,steel)
    for k in [-.54,.54]:
        q('Retention',.14,1.44,.736,k,0,1.195,ink)
    q('Grip rail',.89,.23,.18,0,0,1.63,steel)
    for d in (-.48,.48):q('Socket',.20,.26,.22,d,0,1.63,ink)
def obstruction(x,y):
    q=assembly(x,y,0)
    for s in (-1,1):
        q('Stabiliser',.71,.27,.16,0,s*.89,.11,ink)
        q('Post',.145,.145,1.17,0,s*.89,.70,orange)
        q('Reflector',.213,.213,.19,0,s*.89,1.355,amber,'disk')
    for z in (.52,1.015):
        q('Stop rail',.128,2.05,.29,0,0,z,orange)
        for i in range(-2,3):
            q('Reflective band',.139,.17,.299,0,.385*i,z,white)
A=(-2.10,-2.23)
B=(-4.86,1.88)
C=(5.12,-.07)
S1=(2.37,1.91)
S2=(3.25,-2.38)
vehicle(*A,.32,teal)
vehicle(*B,0,blue)
vehicle(*C,-2.12,blue)
obstruction(-1.94,1.84)
fixture(*S1)
fixture(*S2)
def light(pos,power,size):
    b.ops.object.light_add(type='AREA',location=pos)
    sun=b.context.object
    sun.data.energy=power
    sun.data.shape='DISK'
    sun.data.size=size
    sun.rotation_euler=(-Vector(pos)).to_track_quat('-Z','Y').to_euler()
light((-5,-7,14),1480,7)
light((6,4,11),950,6.5)
b.ops.object.camera_add(location=(7,-19,18))
cam=sc.camera=b.context.object
cam.data.type='ORTHO'
cam.data.ortho_scale=15.35
cam.rotation_euler=(Vector((0,0,.18))-cam.location).to_track_quat('-Z','Y').to_euler()
b.context.view_layer.update()
def uv(pt):
    x,y,_=world_to_camera_view(sc,cam,Vector(pt))
    return [round(x,7),round(1-y,7)]
anchors={'A':(*A,1.9),'B':(*B,2.3),'C':(*C,2.3),'1':(*S1,1.8),'2':(*S2,1.8),
         'fork':(-.60,-1.72,.12),'branch':(.19,-1.46,.12),'turn':(.19,1.88,.12),
         's1':(1.24,1.88,.12),'down':(1.07,-2.38,.12),'s2':(2.01,-2.38,.12),
         'b0':(-3.99,1.86,.12),'b1':(-2.25,1.86,.12),'b2':(-1.66,1.86,.12)}
(out/'anchors.json').write_text(json.dumps({k:uv(v) for k,v in anchors.items()},indent=2)+'\n')
sc.render.filepath=str(out/'station.png')
b.ops.render.render(write_still=True)
