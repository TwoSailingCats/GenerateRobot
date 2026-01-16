import os
os.environ["PYOPENGL_PLATFORM"] = "glx"  # ensures OpenGL works in WSLg

from dm_control import mjcf, mujoco, viewer
import numpy as np
from dm_env import specs  # for action_spec


class SimpleEnv:
    def __init__(self, physics):
        self.physics = physics
        # Action spec based on number of actuators
        self._action_spec = specs.BoundedArray(
            shape=(self.physics.model.nu,),
            dtype=np.float32,
            minimum=-1.0,
            maximum=1.0,
            name='action'
        )

    def action_spec(self):
        return self._action_spec

    def reset(self):
        self.physics.reset()
        return self.physics.data.qpos

    def step(self, action):
        action = np.clip(action, self._action_spec.minimum, self._action_spec.maximum)
        self.physics.data.ctrl[:] = action
        self.physics.step()
        return self.physics.data.qpos


def add_rail(world, name, pos, zaxis, length, radius):
    b = world.add('body', name=f"{name}_rail", pos=pos)
    b.add('geom', type='cylinder', size=[radius, length], zaxis=zaxis, pos=[0,0,0],
          contype=1, conaffinity=1)
    return b

def maketendon(tendons, name, point1, point2):
    t = tendons.add('spatial', name=f"{name}_tendon", limited=True, range=[0.1,30], width=0.1)
    t.add('site', site=point1)
    t.add('site', site=point2)
    return t

def add_slider(world, actuators, name, pos, zaxis, distance):
    body = world.add('body', name=f"{name}_slider", pos=pos)
    joint_name = f"{name}_slide"
    body.add('joint', name=joint_name, type='slide', axis=zaxis, range=[-distance,distance], damping=6)
    body.add('geom', type='cylinder', size=[0.2,1], zaxis=zaxis, pos=[0,0,0],
             contype=0, conaffinity=0, rgba=[0,1,0,1])
    body.add('site', name=f"{name}_cablepoint", pos=[0,0,0])
    actuators.add('motor', name=f"{name}_motor", joint=joint_name, ctrlrange=[-20,20], gear=[40])
    return body


def SymModel():
    model = mjcf.RootElement(model="Robot Support")
    xdist, ydist, zdist = 20, 10, 15
    rail = 0.1

    # Plane and visual assets
    texture = model.asset.add('texture', name='grid', type='2d', builtin='checker', width=415, height=512,
                              rgb1=[0.1,0.2,0.3], rgb2=[0.9,0.3,0.4])
    material = model.asset.add('material', name='grid', texture='grid', texrepeat=[1,1], texuniform=True, reflectance=0.2)
    model.worldbody.add('geom', type='plane', size=[xdist, ydist, 0.05], material='grid')

    # Rails
    add_rail(model.worldbody, "yp", [0, ydist/2, zdist], [1,0,0], xdist/2, rail)
    add_rail(model.worldbody, "yn", [0, -ydist/2, zdist], [1,0,0], xdist/2, rail)
    add_rail(model.worldbody, "xp", [xdist/2, 0, zdist], [0,1,0], ydist/2, rail)
    add_rail(model.worldbody, "xn", [-xdist/2,0,zdist], [0,1,0], ydist/2, rail)

    # Sliders
    add_slider(model.worldbody, model.actuator, "yp", [0, ydist/2, zdist], [1,0,0], xdist/2)
    add_slider(model.worldbody, model.actuator, "yn", [0, -ydist/2, zdist], [1,0,0], xdist/2)
    add_slider(model.worldbody, model.actuator, "xp", [xdist/2, 0, zdist], [0,1,0], ydist/2)
    add_slider(model.worldbody, model.actuator, "xn", [-xdist/2, 0, zdist], [0,1,0], ydist/2)

    # Hips body
    hips = model.worldbody.add('body', name="hips", pos=[0,0,2])
    hips.add('geom', type='box', size=[0.5,0.5,0.5], pos=[0,0,-0.5])
    hipsconnect = hips.add('site', name = 'hips', pos = [0, 0, 0])
    hips.add('joint', type='free')

    # Tendons
    maketendon(model.tendon, "yp", "hips", "yp_cablepoint")
    maketendon(model.tendon, "yn", "hips", "yn_cablepoint")
    maketendon(model.tendon, "xp", "hips", "xp_cablepoint")
    maketendon(model.tendon, "xn", "hips", "xn_cablepoint")

    # Actuators
    for axis in ["yp", "yn", "xp", "xn"]:
        t = f"{axis}_tendon"
        model.actuator.add('general', name=f"{axis}_musc", tendon=t, dyntype='none',
                           gainprm=[5000,0,0], biasprm=[50,-20,0],
                           ctrllimited=True, ctrlrange=[-1,1])
    return model


def writeModel(model, xmlName):
    with open(f"{xmlName}.xml","w") as f:
        f.write(model.to_xml_string())
    print("Saved Model")

#####################################
model = SymModel()
writeModel(model, "RobotSupport")

# Physics object from XML string
physics = mujoco.Physics.from_xml_string(model.to_xml_string())

# Wrap in SimpleEnv
env = SimpleEnv(physics)

# Random policy
def random_policy(time_step):
    return np.random.uniform(low=-1, high=1, size=env.action_spec().shape)

# Launch viewer
viewer.launch(env, policy=random_policy)