"""Generate the R4 MuJoCo model from the authenticated training-frame asset."""

import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np


ROOT = Path(__file__).resolve().parent
ASSET = ROOT / "source/assets/r4_gimbal"
MODEL = ROOT / "r4.xml"
CONFIG = ROOT / "source/configs/translation_baseline.json"
DT = FEEDBACK_DT = 0.001
STEP_HEIGHT = .020
STEP_LENGTH = 1.75
STEP_WIDTH = 1.25
STEP_APPROACH = .77
STEP_PARKED = (0., 0., -10.)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numbers(values):
    return ' '.join(format(float(v), '.16g') for v in values)


def pose(transform):
    transform = np.asarray(transform)
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, np.ascontiguousarray(transform[:3, :3]).ravel())
    return dict(pos=numbers(transform[:3, 3]), quat=numbers(quat))


def urdf_origin(element):
    origin = element.find('origin')
    transform = np.eye(4)
    if origin is None:
        return transform
    transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
    roll, pitch, yaw = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    transform[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    return transform


def render_mesh(source):
    """Return an importable mesh without decimating oversized binary STL assets."""
    if source.suffix.lower() != '.stl':
        return source
    with source.open('rb') as stream:
        stream.seek(80)
        faces = int.from_bytes(stream.read(4), 'little')
        if faces <= 200_000:
            return source
        triangle_dtype = np.dtype([('normal', '<f4', 3), ('xyz', '<f4', (3, 3)), ('tag', '<u2')])
        triangles = np.fromfile(stream, dtype=triangle_dtype)
    if len(triangles) != faces:
        raise ValueError(f'Truncated STL mesh {source}')
    points, vertex = np.unique(triangles['xyz'].reshape(-1, 3), axis=0, return_inverse=True)
    target = ROOT / 'visual_meshes' / (source.stem + '.obj')
    target.parent.mkdir(exist_ok=True)
    with target.open('w') as stream:
        np.savetxt(stream, points, fmt='v %.9g %.9g %.9g')
        np.savetxt(stream, vertex.reshape(-1, 3) + 1, fmt='f %d %d %d')
    return target


def build():
    config = read(CONFIG)
    spec = read(ASSET / "model_spec.json")
    manifest = read(ASSET / "manifest.json")
    if (digest(ASSET / "manifest.json") != config["asset_manifest_sha256"]
            or digest(ROOT / "control_candidate.json") != config["control_math_sha256"]):
        raise ValueError("The R4 manifest or control candidate differs from the frozen configuration")
    urdf = ET.parse(ASSET / 'robot_training_frame.urdf').getroot()
    links = {link.attrib['name']: link for link in urdf.findall('link')}
    joints = {joint.attrib['name']: joint for joint in urdf.findall('joint')}
    meshes = {mesh.attrib['filename'] for mesh in urdf.findall('link/visual/geometry/mesh')}
    if (set(links) != set(spec['rigid_body_names']) or set(joints) != set(spec['tree_joint_names'])
            or any(joint.attrib['type'] not in ('continuous', 'prismatic') for joint in joints.values())):
        raise ValueError('The URDF link and joint tree must match the R4 asset')
    selected = {"robot_training_frame.urdf", "model_spec.json", "external_constraints.json",
                "fit_10mpa.json"}
    selected.update(collision["file"] for b in spec["bodies"] for collision in b["collisions"]
                    if collision["type"] == "mesh")
    for filename in sorted(selected | meshes):
        if digest(ASSET / filename) != manifest["files_sha256"][filename]:
            raise ValueError(f"Unexpected asset digest for {filename}")
    gains = read(ROOT / "gain_schedules.json")
    if gains["csl_dt_s"] != FEEDBACK_DT or any(
            manifest["files_sha256"][name] != value for name, value in gains["csl_assets"].items()):
        raise ValueError("Gain schedule does not match the R4 asset and feedback period")

    root = ET.Element('mujoco', model='CSL R4 Gimbal')
    ET.SubElement(root, 'compiler', angle='radian', autolimits='true', inertiafromgeom='false')
    ET.SubElement(root, 'option', timestep=str(DT), integrator='implicitfast', solver='Newton',
                  iterations='35', tolerance='1e-10', jacobian='dense', cone='elliptic',
                  impratio='4')
    defaults = ET.SubElement(root, 'default')
    ET.SubElement(defaults, 'joint', damping='.002')
    # Environment collision only. PhysX suppresses internal robot collisions for this play case.
    ET.SubElement(defaults, 'geom', contype='2', conaffinity='1', condim='3',
                  friction='1 .005 .0001', solref='.012 1', solimp='.9 .98 .001')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'headlight', ambient='.38 .38 .38', diffuse='.65 .65 .65',
                  specular='.18 .18 .18')
    assets = ET.SubElement(root, 'asset')
    ET.SubElement(assets, 'texture', name='grid', type='2d', builtin='checker', width='256',
                  height='256', rgb1='.19 .22 .27', rgb2='.25 .28 .34', mark='edge',
                  markrgb='.36 .40 .47')
    ET.SubElement(assets, 'material', name='ground', texture='grid', texrepeat='2 2',
                  texuniform='true', reflectance='.08')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='0 0 .1',
                  material='ground', contype='1', conaffinity='2')
    ET.SubElement(world, 'light', pos='0 0 2', dir='0 0 -1', directional='true')
    bodies = {body['name']: body for body in spec['bodies']}
    children = {name: [] for name in bodies}
    for name in spec['tree_joint_names']:
        joint = joints[name]
        children[joint.find('parent').attrib['link']].append(joint)

    mounts = {name: [] for name in bodies}
    for edge in spec['constraints']:
        for index in range(2):
            mounts[edge[f'body{index}']].append(
                (f"{edge['name']}_{index}", edge[f'local_pos{index}_m']))
    for side in ('L', 'R'):
        lower = next(j for j in spec['joints'] if j['name'] == side * 3 + '_joint2')
        mounts[lower['parent']].append((side + '_pressure_lower', np.asarray(lower['origin'])[:3, 3]))

    response = config['actuator_response']
    active_index = {name: i for i, name in enumerate(response['joint_names'])}

    def add_body(parent, name, joint=None):
        link = links[name]
        base_pose = dict(pos=f"0 0 {spec['nominal_base_height_m']}")
        body = ET.SubElement(parent, 'body', name=name, **(pose(urdf_origin(joint)) if joint is not None else base_pose))
        inertial = link.find('inertial')
        inertial_frame = urdf_origin(inertial)
        coeff = {name: float(value) for name, value in inertial.find('inertia').attrib.items()}
        tensor = np.array([[coeff['ixx'], coeff['ixy'], coeff['ixz']],
                           [coeff['ixy'], coeff['iyy'], coeff['iyz']],
                           [coeff['ixz'], coeff['iyz'], coeff['izz']]])
        rotation = inertial_frame[:3, :3]
        tensor = rotation @ tensor @ rotation.T
        ET.SubElement(body, 'inertial', pos=numbers(inertial_frame[:3, 3]),
                      mass=inertial.find('mass').attrib['value'],
                      fullinertia=numbers(tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))
        if joint is None:
            ET.SubElement(body, 'freejoint', name='root')
        else:
            name_j = joint.attrib['name']
            slide = joint.attrib['type'] == 'prismatic'
            options = {}
            if slide:
                limit = joint.find('limit').attrib
                options['range'] = f"{limit['lower']} {limit['upper']}"
            if name_j in active_index:
                index = active_index[name_j]
                options.update({key: str(response[key][index]) for key in ('damping', 'armature', 'frictionloss')})
            ET.SubElement(body, 'joint', name=name_j, type='slide' if slide else 'hinge',
                          axis=joint.find('axis').attrib['xyz'], **options)

        for index, item in enumerate(link.findall('visual')):
            geometry = f'{name}_visual_{index}'
            mesh = item.find('geometry/mesh')
            file = render_mesh(ASSET / mesh.attrib['filename']).relative_to(ROOT).as_posix()
            ET.SubElement(assets, 'mesh', name=geometry, file=file,
                          scale=mesh.get('scale', '1 1 1'))
            color = item.find('material/color')
            rgba = color.attrib['rgba'] if color is not None else '0.65 0.68 0.72 1'
            ET.SubElement(body, 'geom', name=geometry, type='mesh', mesh=geometry, rgba=rgba,
                          group='2', contype='0', conaffinity='0', **pose(urdf_origin(item)))

        for index, shape in enumerate(bodies[name]['collisions']):
            geometry = f'{name}_collision_{index}'
            fields = pose(shape['origin'])
            if shape['type'] == 'mesh':
                file = (ASSET / shape['file']).relative_to(ROOT).as_posix()
                ET.SubElement(assets, 'mesh', name=geometry, file=file)
                fields.update(mesh=geometry)
            elif shape['type'] == 'cylinder':
                fields.update(size=numbers([shape['radius'], shape['length'] / 2]))
                ET.SubElement(body, 'site', name=f'{name}_center', pos=fields['pos'],
                              size='.001', rgba='0 0 0 0')
            else:
                raise ValueError(f"Unsupported R4 collision shape {shape['type']}")
            ET.SubElement(body, 'geom', name=geometry, type=shape['type'], group='3', **fields)
        for site, point in mounts[name]:
            ET.SubElement(body, 'site', name=site, pos=numbers(point), size='.001', rgba='0 0 0 0')
        for child in children[name]:
            add_body(body, child.find('child').attrib['link'], child)

    add_body(world, 'base_link')
    step = ET.SubElement(world, 'body', name='step_platform', mocap='true', pos=numbers(STEP_PARKED))
    ET.SubElement(step, 'geom', name='step', type='box',
                  size=numbers((STEP_LENGTH / 2, STEP_WIDTH / 2, STEP_HEIGHT / 2)),
                  rgba='.58 .46 .29 1', contype='1', conaffinity='2')
    equality = ET.SubElement(root, 'equality')
    for edge in spec['constraints']:
        ET.SubElement(equality, 'connect', name=edge['name'], site1=edge['name'] + '_0',
                      site2=edge['name'] + '_1', solref='.005 1', solimp='.97 .999 .002')
    actuator = ET.SubElement(root, 'actuator')
    for name in [*spec['control_joint_names'], 'M_joint1', 'M_joint2']:
        ET.SubElement(actuator, 'motor', name=name, joint=name)
    ET.indent(root)
    MODEL.write_text(ET.tostring(root, encoding='unicode') + '\n')
    model = mj.MjModel.from_xml_path(str(MODEL))
    assert model.nbody == 23 and model.neq == 6 and model.nu == 8
    assert np.isclose(model.body_mass.sum(), spec['total_mass_kg'], atol=3e-5)
    print(f'{MODEL}  {model.nbody - 2} bodies, {model.neq} closures, {model.body_mass.sum():.5f} kg')


if __name__ == '__main__':
    build()
