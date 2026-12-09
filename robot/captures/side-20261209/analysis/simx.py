"""sim_robot.py with servo params from env: KP, TQ (N·m), TAU, S60 (s per 60°), DELAY (s, command dead time), MU, DAMP, W0 (°/s, motor curve)."""
import os, sys, time, math, importlib.util
R=os.path.abspath(os.path.join(os.path.dirname(__file__),"../../../.."))
sys.path.insert(0,R); sys.path.insert(0,R+"/robot")
import spider.model as model
if "KP" in os.environ: model.SERVO_KP=float(os.environ["KP"])
if "TQ" in os.environ: model.SERVO_TORQUE=float(os.environ["TQ"])
spec=importlib.util.spec_from_file_location("sim_robot",R+"/robot/sim_robot.py"); sr=importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)
if "TAU" in os.environ: sr.SERVO_TAU=float(os.environ["TAU"])
if "S60" in os.environ: sr.SERVO_SPEED=math.radians(60)/float(os.environ["S60"])
DELAY=float(os.environ.get("DELAY","0"))
if DELAY>0:
    pending=[]
    orig_set=sr.FakeBoard.bus_servo_set_position
    def set_pos(self, seconds, positions):
        self.sim.sync(); pending.append((time.time(), positions))
    orig_sync=sr.Sim.sync
    def sync(self):
        now=time.time()
        while pending and pending[0][0]+DELAY<=now:
            _,positions=pending.pop(0)
            for servo,pulse in positions:
                i=sr.SERVOS.index(servo); self.command[i]=(pulse-sr.B[i])/sr.K[i]
        orig_sync(self)
    sr.FakeBoard.bus_servo_set_position=set_pos; sr.Sim.sync=sync
if "DAMP" in os.environ:
    _oi=sr.Sim.__init__
    def _init(self,*a,**k):
        _oi(self,*a,**k); self.m.dof_damping[6:]+=float(os.environ["DAMP"])
    sr.Sim.__init__=_init
if "MU" in os.environ:
    orig_init=sr.Sim.__init__
    def init(self,*a,**k):
        orig_init(self,*a,**k); self.m.geom_friction[:,0]=float(os.environ["MU"])
    sr.Sim.__init__=init
if "W0" in os.environ:
    import numpy as _np
    W0=math.radians(float(os.environ["W0"])); TS=model.SERVO_TORQUE
    _os=sr.Sim.sync
    def _sync(self):
        v=_np.abs(self.d.actuator_velocity); lim=TS*_np.clip(1-v/W0,0.05,1)
        self.m.actuator_forcerange[:,0]=-lim; self.m.actuator_forcerange[:,1]=lim
        _os(self)
    sr.Sim.sync=_sync
sys.argv=[R+"/robot/sim_robot.py"]+sys.argv[1:]
sr.main()
