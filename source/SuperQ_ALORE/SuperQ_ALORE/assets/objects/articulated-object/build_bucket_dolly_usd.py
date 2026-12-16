#!/usr/bin/env python3
"""Self-contained approximated Lamper XL + Performax 18x12 dolly articulation USD.
Based on user-provided photos and their movi_nester.usda schema/reference.
This outputs an ASCII USD file accepted as .usd/.usda; no external meshes.
"""
from pathlib import Path
import json, shutil, re, math, textwrap

HERE=Path('/mnt/data')
OUT=HERE/'LamperXL_PerformaxDolly_Articulated.usd'
SOURCE=HERE/'Lamper_XL_IsaacLab_RigidBody.usd'
ROOT='/BucketDolly'

def block(source, token):
    i=source.index(token)
    j=source.index('{',i)
    depth=0
    for k in range(j,len(source)):
        if source[k]=='{':depth+=1
        elif source[k]=='}':
            depth-=1
            if depth==0:return source[i:k+1]
    raise ValueError('Could not parse block '+token)

def f(x): return ('%.9g'%float(x))

def v3(vals):return '('+', '.join(map(f,vals))+')'

def cub(name, pos, dims, color, collision=False, material=None):
    apis=' (prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"])' if collision else ''
    txt=[f'def Cube "{name}"{apis} {{', '    double size = 1',
          f'    double3 xformOp:translate = {v3(pos)}',
          f'    float3 xformOp:scale = {v3(dims)}',
          '    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]']
    if collision:
        txt+=['    uniform token purpose = "guide"', '    token visibility = "invisible"',
              '    bool physics:collisionEnabled = true',f'    rel material:binding:physics = <{ROOT}/Materials/{material}>']
    else:txt +=[f'    color3f[] primvars:displayColor = [{v3(color)}]']
    txt+=['}']
    return '\n'.join(txt)

def cyl(name, pos, radius, height, color, collision=False, material=None, orient=None):
    apis=' (prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"])' if collision else ''
    txt=[f'def Cylinder "{name}"{apis} {{',f'    double radius = {f(radius)}',f'    double height = {f(height)}',
         f'    double3 xformOp:translate = {v3(pos)}']
    orders=['"xformOp:translate"']
    if orient is not None:
        txt+=[f'    quatf xformOp:orient = {v3([orient[0]])[:0]}({", ".join(map(f,orient))})']
        orders += ['"xformOp:orient"']
    txt += [f'    uniform token[] xformOpOrder = [{", ".join(orders)}]']
    if collision:
        txt+=['    uniform token purpose = "guide"', '    token visibility = "invisible"',
              '    bool physics:collisionEnabled = true', f'    rel material:binding:physics = <{ROOT}/Materials/{material}>']
    else: txt += [f'    color3f[] primvars:displayColor = [{v3(color)}]']
    txt+=['}'];return '\n'.join(txt)

def scope(kind,name, children,extra=''):
    txt=f'def {kind} "{name}" {{\n'
    if extra:txt+=textwrap.indent(extra,'    ')+'\n'
    for child in children:txt+=textwrap.indent(child,'    ')+'\n'
    return txt+'}'

def rev_joint(name,b0,b1,axis,p0,p1,fric):
    return f'''def PhysicsRevoluteJoint "{name}" (prepend apiSchemas = ["PhysxJointAPI"]) {{
    rel physics:body0 = <{ROOT}/{b0}>
    rel physics:body1 = <{ROOT}/{b1}>
    uniform token physics:axis = "{axis}"
    point3f physics:localPos0 = {v3(p0)}
    point3f physics:localPos1 = {v3(p1)}
    quatf physics:localRot0 = (1, 0, 0, 0)
    quatf physics:localRot1 = (1, 0, 0, 0)
    bool physics:jointEnabled = true
    bool physics:collisionEnabled = false
    float physxJoint:jointFriction = {f(fric)}
}}'''

base=SOURCE.read_text()
vis=block(base,'def Xform "Visuals"')
coll=block(base,'def Xform "Collisions"')
# Strip bogus/orphan material paths if any, then use body-level material for plastic collisions.
coll=coll.replace('/LamperXL/Materials/BasketFloorPhysics', '/BucketDolly/Materials/BasketPlastic')
# Built-in mesh geometries from previous basket asset are local to the basket's bottom.
# Place all of them inside an offset Xform under the dolly chassis; no new rigid body.
basket=scope('Xform','BasketFixedOnDolly',[vis,coll],
    'double3 xformOp:translate = (0, 0, 0.125)\n'
    'uniform token[] xformOpOrder = ["xformOp:translate"]')

# Measurements: dolly ~18 x12 x4.92 in; exact caster/wheel geometries estimated from photos.
# Four longitudinal wooden rails (two actual boards) plus two carpet pads across the short axis.
rail_pos=[(0,y,.088) for y in (-.100,.100)]
rails_vis=[cub(f'wood_plank_{i}',p,(.430,.072,.024),(.73,.55,.32)) for i,p in enumerate(rail_pos)]
rails_col=[cub(f'wood_plank_{i}',p,(.430,.072,.024),None,True,'DollyFrame') for i,p in enumerate(rail_pos)]
# Carpet-covered end blocks, 0.127m top pad height.
pad_pos=[(x,0,.116) for x in (-.187,.187)]
pads_vis=[cub(f'carpet_pad_{i}',p,(.083,.305,.018),(.33,.34,.34)) for i,p in enumerate(pad_pos)]
pads_col=[cub(f'carpet_pad_{i}',p,(.083,.305,.018),None,True,'DollyFrame') for i,p in enumerate(pad_pos)]
# Dollies of this type sometimes have bare wood under the outer pad faces, but this is cosmetic.
# Visible screw heads under the basket bottom omitted (they are fixed to chassis).
chassis_vis=scope('Xform','DollyVisual',[*rails_vis,*pads_vis]); chassis_coll=scope('Xform','DollyCollision',[*rails_col,*pads_col]);

# Caster geometry: fork rotates about vertical at the mounting point; wheel rolls around Y.
# z=0 is ground plane at wheel contact; wheel radius .028m, wheel center z=.029.
PIVOT_X=.183; PIVOT_Y=.116; PIVOT_Z=.085
OFF_X=-.016; OFF_Z=-.056; R=.028; WH=.020
joint_models=[]; body_models=[]; coords=[]
for i,(sx,sy) in enumerate([(1,1),(1,-1),(-1,1),(-1,-1)]):
    px=sx*PIVOT_X; py=sy*PIVOT_Y; pz=PIVOT_Z
    coords.append([px,py,pz])
    # Caster visuals are local to their Xform positioned at pivot.
    vparts=[
      cub('swivel_mount_plate',(0,0,-.004),(.047,.047,.006),(.22,.23,.25)),
      cyl('swivel_kingpin',(0,0,-.019),.010,.025,(.28,.29,.31)),
      cub('fork_top',(-.007,0,-.024),(.038,.037,.009),(.15,.16,.18)),
      cub('fork_left',(-.014,-.016,-.041),(.023,.005,.037),(.14,.15,.17)),
      cub('fork_right',(-.014,.016,-.041),(.023,.005,.037),(.14,.15,.17)),
    ]
    # Only the mounting plate and the main fork contain simplified colliders.
    cparts=[
      cub('mount_plate',(0,0,-.004),(.045,.045,.006),None,True,'Metal'),
      cub('fork_crossbar',(-.008,0,-.025),(.033,.031,.012),None,True,'Metal'),
    ]
    body_models.append(scope('Xform',f'caster_{i}',[
          scope('Xform','Visual',vparts),scope('Xform','Collision',cparts)
          ],extra=f'''double3 xformOp:translate = {v3((px,py,pz))}
uniform token[] xformOpOrder = ["xformOp:translate"]
bool physics:rigidBodyEnabled = true
bool physics:kinematicEnabled = false
float physics:mass = 0.10
point3f physics:centerOfMass = (-0.010, 0, -0.022)
float3 physics:diagonalInertia = (0.000035, 0.00004, 0.000042)
quatf physics:principalAxes = (1, 0, 0, 0)
float physxRigidBody:linearDamping = 0.02
float physxRigidBody:angularDamping = 0.01''').replace(
        f'def Xform "caster_{i}" {{', f'def Xform "caster_{i}" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"]) {{',1))
    wpos=(px+OFF_X,py,pz+OFF_Z)
    wheelbody=scope('Xform',f'wheel_{i}',[
        scope('Xform','Visual',[cyl('black_tire',(0,0,0),R,WH,(.095,.095,.100),orient=(.707106781,.707106781,0,0)),
                                  cyl('axle_hub',(0,-.011,0),.009,.003,(.34,.35,.37),orient=(.707106781,.707106781,0,0)),
                                  cyl('axle_hub_other',(0,.011,0),.009,.003,(.34,.35,.37),orient=(.707106781,.707106781,0,0))]),
        scope('Xform','Collision',[cyl('tire',(0,0,0),R,WH,None,True,'WheelCarpet',orient=(.707106781,.707106781,0,0))])
        ],extra=f'''double3 xformOp:translate = {v3(wpos)}
uniform token[] xformOpOrder = ["xformOp:translate"]
bool physics:rigidBodyEnabled = true
bool physics:kinematicEnabled = false
float physics:mass = 0.08
point3f physics:centerOfMass = (0, 0, 0)
float3 physics:diagonalInertia = (0.000019, 0.000032, 0.000019)
quatf physics:principalAxes = (1, 0, 0, 0)
float physxRigidBody:linearDamping = 0.01
float physxRigidBody:angularDamping = 0.01''').replace(
        f'def Xform "wheel_{i}" {{',f'def Xform "wheel_{i}" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"]) {{',1)
    body_models.append(wheelbody)
    joint_models += [rev_joint(f'caster_swivel_{i}','chassis',f'caster_{i}','Z',(px,py,pz),(0,0,0),.012),
                     rev_joint(f'caster_roll_{i}',f'caster_{i}',f'wheel_{i}','Y',(OFF_X,0,OFF_Z),(0,0,0),.002)]

# Nominal mass estimate: basket 1.3kg + dolly ~2.44kg (wood/chassis 1.72kg, caster forks .4kg, wheels .32kg).
# Chassis COM and moment of inertia approximated by component weighted model, not measured.
chassis=scope('Xform','chassis',[chassis_vis,chassis_coll,basket],extra='''double3 xformOp:translate = (0, 0, 0)
uniform token[] xformOpOrder = ["xformOp:translate"]
bool physics:rigidBodyEnabled = true
bool physics:kinematicEnabled = false
float physics:mass = 3.02
point3f physics:centerOfMass = (0, 0, 0.237)
float3 physics:diagonalInertia = (0.14, 0.17, 0.09)
quatf physics:principalAxes = (1, 0, 0, 0)
float physxRigidBody:linearDamping = 0.005
float physxRigidBody:angularDamping = 0.005
float physxRigidBody:maxDepenetrationVelocity = 1
bool physxArticulation:enabledSelfCollisions = false
int physxArticulation:solverPositionIterationCount = 64
int physxArticulation:solverVelocityIterationCount = 4''').replace(
    'def Xform "chassis" {', 'def Xform "chassis" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI", "PhysicsArticulationRootAPI", "PhysxArticulationAPI"]) {',1)

material_defs=[]
for name,sf,df,rest in [('WheelCarpet',0.80,0.60,0.02),('DollyFrame',0.55,0.40,0.02),('BasketPlastic',0.55,0.40,0.04),('Metal',0.55,0.40,0.02)]:
    material_defs.append(f'''def Material "{name}" (prepend apiSchemas = ["PhysicsMaterialAPI"]) {{
    float physics:staticFriction = {f(sf)}
    float physics:dynamicFriction = {f(df)}
    float physics:restitution = {f(rest)}
}}''')
materials=scope('Scope','Materials',material_defs)
joints=scope('Xform','Joints',joint_models)
root=scope('Xform','BucketDolly',[materials,chassis,*body_models,joints])
source_info='''# This is an initial geometry-and-physics approximation.\n# Original 88 L Home Logic Lamper XL basket visual & collision meshes embedded.\n# Dolly dimensions from Menards Performax 18x12 SKU 2641712 and photos.\n# Four single-wheel passive casters; each has a free swivel and free wheel roll joint.\n# Basket and dolly fixed together (one chassis link); PhysX articulated root = chassis.\n# Ground contact z=0; normal gravity should settle wheels by ~1 mm.\n# Calibrate caster radius, swivel offset, masses, joint friction, and carpet contacts.\n'''
header='#usda 1.0\n(\n    defaultPrim = "BucketDolly"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
full=header+source_info+root+'\n'
OUT.write_text(full)
Path(str(OUT).replace('.usd','.usda')).write_text(full)

m_total=3.02+4*.10+4*.08
com_z=(3.02*.237 +4*.10*(.085-.022) +4*.08*(.085-.056))/m_total
com_x=(4*.10*(-.010)+4*.08*(-.016))/m_total
meta={
'asset':'Lamper XL basket fastened to Performax 18 x 12 wooden dolly',
'source_example':'movi_nester.usda',
'dolly':{'manufacturer':'Performax','menards_sku':'2641712','length_m':.460,'width_m':.305,'overall_dolly_height_m':.125,'height_assumed_at_basket_base_m':.125,'nominal_mass_kg':2.44,'suggested_mass_range_kg':[2.0,3.2]},
'basket':{'name':'Home Logic Lamper XL','mass_kg':1.30,'nominal_mass_range_kg':[1.0,1.5],'base_height_above_floor_m':.125,'height_m':.5588,'visuals':'embedded from prior generated basket asset'},
'combined':{'nominal_mass_kg':m_total,'estimated_mass_range_kg':[3.,4.7], 'estimated_com_m_in_dolly_base_frame':[com_x,0,com_z], 'bbox_geometric_center_approx_m':[0,0,(.125+.5588)/2], 'approx_com_offset_from_bbox_center_m':[com_x,0,com_z-(.125+.5588)/2], 'frame':'origin at center of dolly, floor plane z=0'},
'chassis':{'mass_kg':3.02,'com_m':[0,0,.237], 'diagonal_inertia_kg_m2':[.14,.17,.09]},
'caster':{'count':4,'swivel_pivot_height_m':.085,'swivel_pivot_xy_m':coords,'wheel_radius_m':.028,'wheel_diameter_m':.056,'wheel_mass_kg':.08,'fork_mass_kg':.10,'caster_trailing_offset_m':.016,'caster_swivel_joint_friction_nominal':.012,'wheel_roll_joint_friction_nominal':.002,'wheel_static_friction_nominal':.8,'wheel_dynamic_friction_nominal':.6},
'assumptions':['Dolly mass and wheel sizes not available as specifications; estimated.','Casters simplified as single black wheels, independent passive revolute swivel and roll joints.','Basket and dolly physically attached; no independent basket motion.','No Isaac Sim runtime validation has been performed.','Physical friction depends on ground contact material and combine mode.']
}
(HERE/'LamperXL_PerformaxDolly_Physics.json').write_text(json.dumps(meta,indent=2))
print('Generated',OUT,'bytes',OUT.stat().st_size, 'COM',meta['combined']['estimated_com_m_in_dolly_base_frame'])
