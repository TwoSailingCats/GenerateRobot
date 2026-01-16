import os
os.environ["PYOPENGL_PLATFORM"] = "glx"  # ensures OpenGL works in WSLg

from dm_control import mjcf, mujoco, viewer
import numpy as np
from dm_env import specs, TimeStep, StepType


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
    
    def observation_spec(self):
        # Return observation spec for qpos
        return specs.Array(
            shape=(self.physics.model.nq,),
            dtype=np.float64,
            name='observation'
        )

    def reset(self):
        self.physics.reset()
        observation = self.physics.data.qpos.copy()
        return TimeStep(
            step_type=StepType.FIRST,
            reward=0.0,
            discount=1.0,
            observation=observation
        )

    def step(self, action):
        action = np.clip(action, self._action_spec.minimum, self._action_spec.maximum)
        self.physics.data.ctrl[:] = action
        # Take multiple physics steps per control step for better performance
        for _ in range(5):
            self.physics.step()
        observation = self.physics.data.qpos.copy()
        
        return TimeStep(
            step_type=StepType.MID,
            reward=0.0,
            discount=1.0,
            observation=observation
        )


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
    model.option.timestep = 0.002  # Increase timestep for faster simulation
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

# Interactive policy
class InteractivePolicy:
    # THIS ONLY CONTROLS TENDONS RIGHT NOW
    def __init__(self):
        # Control values for tendons only
        self.controls = np.zeros(8)
        self.step_count = 0
        self.dt = 0.002 * 5
        self.poslast = [0, 0, 0]
        self.kp = 1.5
        self.kd = 0.1
        self.posdes = [2, 2, 4]
        
        
        
    def __call__(self, time_step):
        t = self.step_count*self.dt
        #Sinusoidal fluctuation of position
        self.posdes[2] = 4 + 2*np.sin(0.4*t)
        self.posdes[0] = 2 + 4*np.sin(0.2*t)
        self.posdes[1] = 2 + 3*np.cos(0.2*t)
        qpos = time_step.observation
        currpos = qpos[4:7]
        
        # Vel
        vel = (currpos - self.poslast) / self.dt
        self.poslast = currpos.copy()
        
        # PD
        error = np.array(self.posdes) - currpos
        error_x = error[0]
        error_y = error[1]
        error_z = error[2]
        
        vel_x = vel[0]
        vel_y = vel[1]
        vel_z = vel[2]
        
        # Individual efforst
        control_x = -self.kp * error_x + self.kd * vel_x
        control_y = -self.kp * error_y + self.kd * vel_y
        control_z = -self.kp * error_z + self.kd * vel_z
        
        # Map it
        self.controls[4] = control_z + control_y   # yp_musc (pull for +z, +y)
        self.controls[5] = control_z - control_y   # yn_musc (pull for +z, -y)
        self.controls[6] = control_z + control_x   # xp_musc (pull for +z, +x)
        self.controls[7] = control_z - control_x   # xn_musc (pull for +z, -x)
        
        # Clip to actuator limits
        self.controls[4:8] = np.clip(self.controls[4:8], -1, 1)
        
        if self.step_count % 50 == 0:
            print(f"pos={currpos}, error={error}, ctrl={self.controls[4:8]}")
        
        self.step_count += 1
        return self.controls

policy = InteractivePolicy()

# Launch viewer with performance settings
viewer.launch(env, policy=policy, title="Robot Support")

