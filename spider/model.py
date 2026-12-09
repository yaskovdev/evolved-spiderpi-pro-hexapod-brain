"""
An approximate MuJoCo model of the Hiwonder SpiderPi Pro hexapod.

Known: the mass (about 3.1 kg), the leg servos (LX-224HV: 62 g, about 20 kg*cm, that is 1.96 N*m, at 11.1 V, about
0.18 s per 60 degrees), 3 joints per leg, and where the feet stand in the default pose of the Hiwonder SDK (in mm, x
forward, y left: the corner legs at (+-199.53, +-177.73), the middle ones at (0, +-211.27), 100 mm below the hips).
The geometry is checked against the CAD assembly (STEP) from Hiwonder: the hips at (+-119, +-58.5) for the corner legs
and (0, +-91.5) for the middle ones (as in github.com/chenpeiting/spider), at the height of the body centre (halfway
between the body plates), the coxa and the femur 44.5 and 75.2 mm long (44.6 and 75 in the inverse kinematics of
github.com/IanSMoyes/SpiderPi), the tibia 137.7 mm from the knee axis to the tip of the foot (126.5 there), the body
plates about 228 x 150 mm, 44 mm apart.
Guessed: the masses of the parts. The servos (stiffness, strength, speed, lag, dead time) are fitted to the real robot
(see SERVO_KP to SERVO_DELAY).
The 5-DOF arm is not modelled yet: its mass is part of the body.

Frames: x forward, y left, z up. Joint angles are 0 with the leg stretched out horizontally, away from the body; the
femur and the tibia angles are positive upwards.
"""
import math

COXA = 0.0446
FEMUR = 0.075
TIBIA = 0.1377

# Leg name, hip position on the body, foot position in the default stand (both in metres, relative to the body centre).
LEGS = [
    ("lf", (0.119, 0.0585), (0.19953, 0.17773)),
    ("lm", (0.000, 0.0915), (0.00000, 0.21127)),
    ("lb", (-0.119, 0.0585), (-0.19953, 0.17773)),
    ("rb", (-0.119, -0.0585), (-0.19953, -0.17773)),
    ("rm", (0.000, -0.0915), (0.00000, -0.21127)),
    ("rf", (0.119, -0.0585), (0.19953, -0.17773)),
]
HIP_Z = 0.0
STAND_HEIGHT = 0.100

BODY_MASS = 1.75
COXA_MASS = 0.070
FEMUR_MASS = 0.090
TIBIA_MASS = 0.070

# The strength under load: the femurs of the real robot lift its body by 10 degrees as slowly as the model's do with
# 0.8 N*m (63 % in about 0.29 s), not with the 1.96 of the data sheet (0.12 s); robot/captures/side-20261209.
SERVO_TORQUE = 0.8
# Stiffness (N*m/rad) fitted to the real robot: its femurs sag about twice as far in the stand as with 20, and with 10
# the gait of the SDK walks 33 cm in 10 cycles in the model, 31.5 on the real robot (39 with 20).
SERVO_KP = 10.0
# A step of the real servos (robot/servo_step.py, robot/captures/side-20261209): after a dead time they turn at about
# 180 degrees a second, then settle with a first-order lag of this time constant (s). 20 degrees in the air: 90 % in
# about 0.14 s. With these the model walks omni3 as far forward and turns it as fast as the real robot.
SERVO_SPEED = math.radians(60) / 0.33
SERVO_TAU = 0.03
SERVO_DELAY = 0.035

JOINT_RANGES = {
    "coxa": (-60, 60),
    "femur": (-90, 90),
    "tibia": (-160, 20),
}


def leg_yaw(hip, foot):
    """The direction from the hip to its foot in the default stand: where the coxa points at angle 0."""
    return math.atan2(foot[1] - hip[1], foot[0] - hip[0])


def leg_ik(r, z):
    """Femur and tibia angles that put the foot r metres out from the femur joint and z metres above it, knee up."""
    d = math.hypot(r, z)
    if not abs(FEMUR - TIBIA) <= d <= FEMUR + TIBIA:
        raise ValueError(f"Out of reach: {d:.4f} m")
    femur = math.atan2(z, r) + math.acos((FEMUR ** 2 + d ** 2 - TIBIA ** 2) / (2 * FEMUR * d))
    knee = math.acos((FEMUR ** 2 + TIBIA ** 2 - d ** 2) / (2 * FEMUR * TIBIA))
    return femur, -(math.pi - knee)


def stand_pose(height=STAND_HEIGHT):
    """The joint angles of the default stand, leg by leg: (coxa, femur, tibia)."""
    pose = []
    for _, hip, foot in LEGS:
        r = math.hypot(foot[0] - hip[0], foot[1] - hip[1]) - COXA
        pose.append((0.0, *leg_ik(r, -height)))
    return pose


# Rough ground: a height field 6 x 3 m with 2 cm cells, its heights set for every episode (walker.Walker.terrain).
TERRAIN_SIZE = (3.0, 1.5)
TERRAIN_CELLS = (301, 151)
TERRAIN_MAX = 0.06


def build_xml(rough=False, tiles=(1, 1), world=""):
    """
    The MJCF of the robot on flat ground or, rough, on a height field. With tiles (columns, rows), the height field is
    that many fields of TERRAIN_CELLS side by side, with the same spacing: the ground of many episodes at once. world
    is more MJCF for the world body, such as walls.
    """
    legs = []
    for name, hip, foot in LEGS:
        yaw = math.degrees(leg_yaw(hip, foot))
        legs.append(f"""
      <body name="{name}_coxa" pos="{hip[0]} {hip[1]} {HIP_Z}" euler="0 0 {yaw:.4f}">
        <joint name="{name}_coxa" class="coxa"/>
        <geom type="capsule" fromto="0 0 0 {COXA} 0 0" size="0.012" mass="{COXA_MASS}"/>
        <body name="{name}_femur" pos="{COXA} 0 0">
          <joint name="{name}_femur" class="femur"/>
          <geom type="capsule" fromto="0 0 0 {FEMUR} 0 0" size="0.011" mass="{FEMUR_MASS}"/>
          <body name="{name}_tibia" pos="{FEMUR} 0 0">
            <joint name="{name}_tibia" class="tibia"/>
            <geom name="{name}_tibia" type="capsule" fromto="0 0 0 {TIBIA - 0.012} 0 0" size="0.008" mass="{TIBIA_MASS}"/>
            <geom name="{name}_foot" class="foot" pos="{TIBIA - 0.012} 0 0"/>
            <site name="{name}_foot" pos="{TIBIA - 0.012} 0 0" size="0.013" type="sphere" rgba="0 0 0 0"/>
          </body>
        </body>
      </body>""")
    actuators = "\n".join(
        f'    <position name="{name}_{part}" joint="{name}_{part}" class="servo"/>'
        for name, _, _ in LEGS for part in ("coxa", "femur", "tibia")
    )
    # Everything collides with the ground, and the lower legs and feet with those of the next leg on the same side: the
    # only legs that can reach each other. Fewer pairs to check keeps the simulation fast on the GPU (spider/mjx_walker.py).
    names = [name for name, _, _ in LEGS]
    neighbours = [(a, b) for side in (names[:3], names[3:]) for a, b in zip(side, side[1:])]
    pairs = "\n".join(f'    <pair geom1="{a}_{p}" geom2="{b}_{q}"/>' for a, b in neighbours
                      for p in ("tibia", "foot") for q in ("tibia", "foot"))
    touch = "\n".join(f'    <touch name="{name}_touch" site="{name}_foot"/>' for name, _, _ in LEGS)
    # The contacts with the ground, for the GPU, where the list of contacts is shared by all episodes.
    ground = "\n".join(f'    <contact name="{name}_ground" geom1="{name}_foot" geom2="floor" num="1" data="found pos"/>'
                        for name, _, _ in LEGS)
    ground += '\n    <contact name="ground" subtree1="body" geom2="floor" data="found"/>'
    ranges = {part: f"{lo} {hi}" for part, (lo, hi) in JOINT_RANGES.items()}
    cells = [n * k for n, k in zip(TERRAIN_CELLS, tiles)]
    size = [half / (n - 1) * (m - 1) for half, n, m in zip(TERRAIN_SIZE, TERRAIN_CELLS, cells)]
    hfield = (f'\n    <hfield name="terrain" nrow="{cells[1]}" ncol="{cells[0]}" '
              f'size="{size[0]} {size[1]} {TERRAIN_MAX} 0.05"/>')
    floor = ('<geom name="floor" type="hfield" hfield="terrain" contype="1" conaffinity="2" material="grid"/>' if rough
             else '<geom name="floor" type="plane" size="5 5 0.1" contype="1" conaffinity="2" material="grid"/>')
    return f"""<mujoco model="spiderpi_pro">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="720"/><headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/></visual>
  <default>
    <joint damping="0.15" armature="0.005" limited="true"/>
    <geom contype="2" conaffinity="1" rgba="0.15 0.15 0.18 1" friction="1.0 0.02 0.001"/>
    <default class="coxa"><joint axis="0 0 1" range="{ranges['coxa']}"/></default>
    <default class="femur"><joint axis="0 -1 0" range="{ranges['femur']}"/></default>
    <default class="tibia"><joint axis="0 -1 0" range="{ranges['tibia']}"/></default>
    <default class="foot"><geom type="sphere" size="0.012" mass="0.005" rgba="0.8 0.3 0.1 1"/></default>
    <default class="servo"><position kp="{SERVO_KP}" forcerange="-{SERVO_TORQUE} {SERVO_TORQUE}" ctrlrange="-3.14 3.14"/></default>
  </default>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.55 0.7 0.9" rgb2="0.95 0.95 1" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.85 0.85 0.82" rgb2="0.6 0.6 0.58" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="10 10" texuniform="true"/>{hfield if rough else ""}
  </asset>
  <worldbody>
    <light pos="1 -1 3" dir="-0.3 0.3 -1" directional="true" diffuse="0.6 0.6 0.6"/>
    {floor}{world}
    <body name="body" pos="0 0 0.2">
      <freejoint name="root"/>
      <site name="imu" pos="0 0 0"/>
      <geom name="body" type="box" size="0.114 0.075 0.022" mass="{BODY_MASS}" rgba="0.2 0.45 0.8 1"/>
      <geom name="arm" type="box" pos="0.02 0 0.07" size="0.02 0.02 0.045" mass="0" rgba="0.2 0.2 0.2 1"/>
      <site name="sonar" pos="0.115 0 0.01" zaxis="1 0 0" size="0.006"/>{"".join(legs)}
    </body>
  </worldbody>
  <contact>
{pairs}
  </contact>
  <actuator>
{actuators}
  </actuator>
  <sensor>
    <accelerometer name="accelerometer" site="imu"/>
    <gyro name="gyro" site="imu"/>
    <framequat name="orientation" objtype="site" objname="imu"/>
    <rangefinder name="sonar" site="sonar" cutoff="4"/>
{touch}
{ground}
  </sensor>
</mujoco>
"""
