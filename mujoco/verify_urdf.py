"""Read back the compiled model and verify its URDF link and mesh bindings."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from build_model import ASSET, DT, MODEL, digest, read, urdf_origin


def rotation(quaternion):
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def main(previous):
    model = mj.MjModel.from_xml_path(str(MODEL))
    old = mj.MjModel.from_xml_path(str(previous))
    spec = read(ASSET / 'model_spec.json')
    urdf_file = ASSET / 'robot_training_frame.urdf'
    urdf = ET.parse(urdf_file).getroot()
    joints = {j.find('child').get('link'): j for j in urdf.findall('joint')}
    assert old.nbody == len(urdf.findall('link')) + 1
    assert model.nbody == old.nbody + 1
    assert model.body('step_platform').mocapid[0] >= 0
    assert model.njnt == old.njnt == len(joints) + 1
    assert model.neq == old.neq == len(spec['constraints'])
    assert model.opt.timestep == DT
    assert model.nu == old.nu
    for body in spec['bodies']:
        name = body['name']
        current, reference = model.body(name), old.body(name)
        assert current.id == reference.id
        np.testing.assert_allclose(current.mass, body['mass'], atol=1e-12, rtol=0)
        np.testing.assert_allclose(current.ipos, body['com'], atol=1e-12, rtol=0)
        inertia_frame = rotation(current.iquat)
        inertia = (inertia_frame * current.inertia) @ inertia_frame.T
        np.testing.assert_allclose(inertia, body['inertia'], atol=1e-12, rtol=0)
        if name in joints:
            joint = joints[name]
            current_joint, old_joint = model.joint(joint.get('name')), old.joint(joint.get('name'))
            assert current_joint.id == old_joint.id
            assert current_joint.bodyid[0] == current.id
            assert current.parentid[0] == model.body(joint.find('parent').get('link')).id
            origin = urdf_origin(joint)
            np.testing.assert_allclose(current.pos, origin[:3, 3], atol=1e-12, rtol=0)
            np.testing.assert_allclose(rotation(current.quat), origin[:3, :3], atol=1e-12, rtol=0)
            for attr in ('axis', 'type', 'range', 'limited'):
                np.testing.assert_allclose(getattr(current_joint, attr), getattr(old_joint, attr),
                                           atol=1e-12, rtol=0)
        for i, _ in enumerate(body['collisions']):
            name_geom = f'{name}_collision_{i}'
            current_geom, old_geom = model.geom(name_geom), old.geom(name_geom)
            for attr in ('bodyid', 'type', 'pos', 'quat', 'size', 'contype', 'conaffinity', 'friction',
                         'solref', 'solimp', 'condim'):
                np.testing.assert_allclose(getattr(current_geom, attr), getattr(old_geom, attr),
                                           atol=1e-12, rtol=0)
    for field in ('dof_damping', 'dof_frictionloss', 'dof_armature', 'eq_data', 'eq_solref',
                  'eq_solimp', 'eq_obj1id', 'eq_obj2id', 'actuator_trnid', 'actuator_gear'):
        np.testing.assert_allclose(getattr(model, field), getattr(old, field), atol=1e-12, rtol=0)

    meshes = []
    for link in urdf.findall('link'):
        for i, visual in enumerate(link.findall('visual')):
            body = model.body(link.get('name'))
            geometry = model.geom(f"{link.get('name')}_visual_{i}")
            assert geometry.group[0] == 2 and geometry.bodyid[0] == body.id
            assert geometry.contype[0] == geometry.conaffinity[0] == 0
            mesh_id = geometry.dataid[0]
            asset = model.mesh(mesh_id)
            expected = urdf_origin(visual)
            geom_rotation = rotation(geometry.quat)
            true_rotation = geom_rotation @ rotation(model.mesh_quat[mesh_id]).T
            true_position = geometry.pos - true_rotation @ model.mesh_pos[mesh_id]
            np.testing.assert_allclose(true_position, expected[:3, 3], atol=1e-10, rtol=0)
            np.testing.assert_allclose(true_rotation, expected[:3, :3], atol=1e-10, rtol=0)
            source = ASSET / visual.find('geometry/mesh').get('filename')
            with source.open('rb') as stream:
                stream.seek(80)
                original_faces = int.from_bytes(stream.read(4), 'little')
            assert asset.facenum[0] == original_faces
            meshes.append(dict(link=link.get('name'), source=str(source.relative_to(ASSET)),
                               faces=original_faces, sha256=digest(source)))
    assert len({x['link'] for x in meshes}) == len(spec['bodies']) == 21
    return dict(link_count=len(spec['bodies']), native_dt_s=model.opt.timestep, joint_count=model.njnt - 1,
                closed_chain_constraints=model.neq, physic_collision_matches_previous=True,
                mass_kg=float(model.body_mass.sum()), urdf_sha256=digest(urdf_file),
                mjcf_sha256=digest(MODEL), visual_meshes=meshes)


if __name__ == '__main__':
    import sys

    print(json.dumps(main(Path(sys.argv[1])), indent=2))
