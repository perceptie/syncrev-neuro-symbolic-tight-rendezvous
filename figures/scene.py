"""An illustrative two-skill station. Run with blender -b -t 6 -P scene.py."""
import bpy as b, math
from mathutils import Vector
from pathlib import Path
from bpy_extras.object_utils import world_to_camera_view
import json
b.ops.wm.read_factory_settings(use_empty=True)
sc=b.context.scene
out=Path(__file__).resolve().parent
sc.render.engine='CYCLES'
sc.cycles.samples=28
sc.cycles.max_bounces=4
sc.cycles.use_denoising=True
sc.render.resolution_x,sc.render.resolution_y=2000,1350
sc.render.resolution_percentage=100
sc.render.film_transparent=True
sc.view_settings.view_transform='AgX'
sc.world=b.data.worlds.new('Studio')
sc.world.color=(.66,.71,.8)
def mat(name,rgb):
    m=b.data.materials.new(name)
    m.diffuse_color=tuple(int(rgb[i:i+2],16)/255 for i in (0,2,4))+(1,)
    m.use_nodes=True
    m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=tuple((int(rgb[i:i+2],16)/255)**1.55 for i in (0,2,4))+(1,)
    return m
slate=mat('Ink','091422');rub=mat('Tyre','060A0E');ivory=mat('Enamel','EFF5F9')
base=mat('Concrete','BACEDF');steel=mat('Chrome','607A8E')
teal=mat('Lift','007C74');blue=mat('Grip','123D8E');gold=mat('Barrier','FC5109')
def shape(x,y,z,sx,sy,sz,m,kind='box',angle=0):
    if kind=='box':b.ops.mesh.primitive_cube_add(size=1,location=(x,y,z))
    else:b.ops.mesh.primitive_cylinder_add(vertices=48,radius=.5,depth=1,location=(x,y,z))
    ob=b.context.object
    ob.dimensions=(sx,sy,sz)
    b.ops.object.transform_apply(location=False,rotation=False,scale=True)
    if kind=='wheel':ob.rotation_euler[0]=math.pi/2
    ob.rotation_euler[2]=angle
    ob.data.materials.append(m)
    mod=ob.modifiers.new('Soft edge','BEVEL')
    mod.width=min(.055,min(sx,sy,sz)*.22);mod.segments=3
    return ob
def bar(a,c,w,h,m):
    x,y,z=a;u,v,_=c
    shape((u+x)/2,(y+v)/2,z,math.hypot(u-x,v-y),w,h,m,angle=math.atan2(v-y,u-x))
shape(0,0,-.2,11.6,7.7,.38,steel);shape(0,0,-.065,11.5,7.6,.13,base)
for i in range(-5,6):shape(i,0,.004,.018,7.55,.009,ivory)
for i in range(-3,4):shape(0,i,.005,11.48,.018,.009,ivory)
for y in (-2.5,2.5):
    shape(.15,y,.65,.28,2.5,1.3,ivory);shape(.15,y,1.32,.31,2.5,.06,steel)
    shape(.15,y,.16,.34,2.5,.3,slate)
shape(0,3.72,.53,11.5,.15,1.06,ivory)
for i in range(3):
    for k in range(2):
        shape(-4.5+i*1.12,2.92,.39+k*.74,1.,1.,.71,steel if (i+k)%2 else base)
        shape(-4.5+i*1.12,2.404,.42+k*.74,.46,.02,.18,ivory)
for y in (-1.16,1.16):
    shape(.15,y,.64,.28,.28,1.28,slate)
    shape(.15,y,1.36,.24,.24,.23,gold,'cyl')
for i in range(12):shape(.15,-1.045+i*.19,.78,.15,.195,.28,gold if i%2 else ivory)
for x in (-4,-3.35,-2.7,-2.05,-1.4,-.75,.85,1.5,2.15,2.8):
    shape(x,0,.017,.39,.10,.025,blue)
shape(3.65,.04,.048,2.6,2.55,.09,teal)
shape(3.65,.04,.093,2.36,2.31,.05,ivory)
for y in (-.56,.56):shape(3.65,y,.34,1.2,.15,.46,slate)
shape(3.65,0,.61,1.43,1.39,.2,steel)
shape(3.65,0,.82,.87,.77,.26,gold)
def bot(x,y,col,arm):
    shape(x,y,.35,1.85,1.24,.54,slate)
    shape(x,y,.74,1.9,1.31,.39,col)
    shape(x,y,.95,1.77,1.17,.09,ivory)
    for dx in (-.57,.57):
        for dy in (-.64,.64):
            shape(x+dx,y+dy,.31,.61,.61,.22,rub,'wheel')
            shape(x+dx,y+dy*1.19,.31,.33,.33,.05,steel,'wheel')
    for dy in (-.41,.41):shape(x+.954,y+dy,.77,.05,.24,.12,ivory)
    if arm:
        shape(x-.2,y,1.13,.78,.78,.28,slate,'cyl')
        for i in range(2):
            shape(x-.23+i*.54,y,1.52+i*.39,.39,.36,.77,col).rotation_euler[1]=(-.42 if i==0 else 1.85)
        shape(x-.37,y,1.87,.52,.52,.52,steel,'wheel')
        shape(x+.83,y,1.74,.3,.41,.28,slate)
        for dy in (-.2,.2):shape(x+1.06,y+dy,1.68,.48,.09,.13,slate)
    else:
        for dx in (-.38,.38):
            shape(x+dx,y,1.16,.12,.85,.35,steel)
            shape(x+dx,y+.77,1.38,.16,1.75,.12,col)
        shape(x,y,1.4,1.6,1.06,.12,teal)
bot(-2.8,.02,blue,True);bot(3.45,-2.14,teal,False)
def aim(obj):obj.rotation_euler=(Vector((0,0,.3))-obj.location).to_track_quat('-Z','Y').to_euler()
for loc,energy in [((-5,-5,11),1150),((6,4,7),480)]:
    b.ops.object.light_add(type='AREA',location=loc);light=b.context.object
    light.data.energy=energy;light.data.shape='DISK';light.data.size=7;aim(light)
b.ops.object.camera_add(location=(6,-18,16))
cam=b.context.object;aim(cam);sc.camera=cam;cam.data.type='ORTHO';cam.data.ortho_scale=14.2
b.context.view_layer.update()
sc.render.filepath=str(out/'station.png')
b.ops.render.render(write_still=True)
points={}
for k,xy in dict(lift=(3.45,-2.14,1.45),grip=(-2.8,0,1.9),gate=(.15,.95,1.45),site=(3.65,.04,1.)).items():
    u,v,_=world_to_camera_view(sc,cam,Vector(xy))
    points[k]=[u,1-v]
(out/'anchors.json').write_text(json.dumps(points,indent=2)+'\n')
